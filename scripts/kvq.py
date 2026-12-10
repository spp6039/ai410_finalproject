import math, time
import torch

# ---------- quantizer ----------
def fake_quant(x, bits, axis, group=32):
    """Asymmetric min-max quantize-then-dequantize (simulated quantization).
    x: [batch, heads, tokens, head_dim]
    axis='channel': each group = `group` consecutive TOKENS within one channel
    axis='token'  : each group = `group` consecutive CHANNELS within one token
    """
    orig_dtype = x.dtype
    x = x.float()
    B, H, T, D = x.shape
    if axis == "channel":
        assert T % group == 0
        g = x.reshape(B, H, T // group, group, D); red = 3
    elif axis == "token":
        assert D % group == 0
        g = x.reshape(B, H, T, D // group, group); red = 4
    else:
        raise ValueError(axis)
    levels = 2 ** bits - 1
    mn = g.amin(dim=red, keepdim=True)
    mx = g.amax(dim=red, keepdim=True)
    scale = (mx - mn) / levels
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)  # constant groups
    q = torch.round((g - mn) / scale).clamp(0, levels)
    return (q * scale + mn).reshape(B, H, T, D).to(orig_dtype)


# ---------- cache access (works across transformers versions) ----------
def cache_layers(cache):
    if hasattr(cache, "layers"):                      # transformers >= 4.56
        return [(l, "keys", "values") for l in cache.layers]
    return [(cache, i) for i in range(len(cache.key_cache))]

def get_kv(entry):
    if len(entry) == 3:
        l, k, v = entry
        return getattr(l, k), getattr(l, v)
    c, i = entry
    return c.key_cache[i], c.value_cache[i]


class KVQuantizer:
    """Quantize the oldest full block of G tokens whenever the FP16 part of the
    cache is longer than R tokens. Incomplete blocks stay in FP16."""
    def __init__(self, k_axis, v_axis, bits, group=32, residual=32):
        self.k_axis, self.v_axis, self.bits = k_axis, v_axis, bits
        self.G, self.R = group, residual
        self.qlen = 0

    @torch.no_grad()
    def update(self, cache):
        entries = cache_layers(cache)
        T = get_kv(entries[0])[0].shape[2]
        while T - self.qlen > self.R and T - self.qlen >= self.G:
            s, e = self.qlen, self.qlen + self.G
            for ent in entries:
                K, V = get_kv(ent)
                K[:, :, s:e] = fake_quant(K[:, :, s:e], self.bits, self.k_axis, self.G)
                V[:, :, s:e] = fake_quant(V[:, :, s:e], self.bits, self.v_axis, self.G)
            self.qlen = e


# ---------- evaluation ----------
@torch.no_grad()
def score_chunk(model, ids, prefill, cont, cfg=None, return_logits=False):
    """Prefill the first prefill-1 tokens, compress the cache, then feed one true
    token at a time (teacher forcing) and score the next `cont` tokens.
    Returns the chunk's MEAN NLL (natural log). Perplexity = exp(mean NLL)."""
    dev = next(model.parameters()).device
    ids = ids.to(dev).unsqueeze(0)
    out = model(ids[:, : prefill - 1], use_cache=True)
    cache = out.past_key_values
    q = KVQuantizer(**cfg) if cfg else None
    if q: q.update(cache)
    nll, logits_all = 0.0, []
    for i in range(cont):
        pos = prefill - 1 + i
        out = model(ids[:, pos : pos + 1], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[0, -1].float()
        nll += -torch.log_softmax(logits, -1)[ids[0, pos + 1]].item()
        if return_logits: logits_all.append(logits)
        if q: q.update(cache)
    mean_nll = nll / cont
    return (mean_nll, torch.stack(logits_all)) if return_logits else mean_nll
