"""Make the final tables and figures for the KIVI project from saved results.
Usage: python make_figures.py <results_dir> <out_dir>
Needs only the JSON/CSV files written by the Step 1 and Step 2-3 notebooks (no GPU)."""
import json, math, sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

# ---- style: categorical slots 1-4 of the validated palette; per-token keys dashed ----
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CFG = {  # name: (label, color, linestyle, keys, values)
    "KIVI":         ("KIVI (K channel, V token)",   "#257de0", "-",  "channel", "token"),
    "both_channel": ("Both per channel",            "#f47230", "-",  "channel", "channel"),
    "flipped":      ("Flipped (K token, V channel)", "#00b894", "--", "token",   "channel"),
    "both_token":   ("Both per token",              "#f2a600", "--", "token",   "token"),
}
plt.rcParams.update({"font.size": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 15, "figure.dpi": 100})

def nll(name): return np.array(json.load(open(f"{RES}/{name}.json"))["nll"])
base = nll("baseline")
N = len(base)
ci = lambda d: 1.96 * d.std(ddof=1) / math.sqrt(len(d))

# ================= Table 1: main sweep =================
rows = [{"configuration": "FP16 baseline", "keys": "-", "values": "-", "bits": 16,
         "mean_NLL": base.mean(), "perplexity": math.exp(base.mean()),
         "dNLL_mean": 0.0, "dNLL_sd": 0.0, "dNLL_95CI": 0.0}]
for bits in [2, 4, 8]:
    for k in CFG:
        n = nll(f"{k}_{bits}bit"); d = n - base
        rows.append({"configuration": CFG[k][0], "keys": CFG[k][3], "values": CFG[k][4], "bits": bits,
                     "mean_NLL": n.mean(), "perplexity": math.exp(n.mean()),
                     "dNLL_mean": d.mean(), "dNLL_sd": d.std(ddof=1), "dNLL_95CI": ci(d)})
t1 = pd.DataFrame(rows).round(4)
t1.to_csv(f"{OUT}/table1_main_sweep.csv", index=False)

# ================= Figure 1: dNLL vs bits =================
fig, ax = plt.subplots(figsize=(9, 5.6))
FLOOR = 1e-4
for k, (lab, col, ls, *_ ) in CFG.items():
    m, lo, hi = [], [], []
    for bits in [2, 4, 8]:
        d = nll(f"{k}_{bits}bit") - base
        mu, c = d.mean(), ci(d)
        m.append(max(mu, FLOOR)); lo.append(max(mu, FLOOR) - max(mu - c, FLOOR)); hi.append(c)
    ax.errorbar([2, 4, 8], m, yerr=[lo, hi], color=col, ls=ls, lw=2, marker="o", ms=8,
                capsize=4, mec="white", mew=1.5, label=lab)
    if k in ("KIVI", "both_channel"):
        ax.annotate(lab.split(" (")[0], (2, m[0]), xytext=(-12, -4 if k == "KIVI" else 5),
                    textcoords="offset points", ha="right", va="center", color=INK, fontsize=12)
ax.annotate("Per-token keys\n(Flipped, Both per token)", (2, 2.55), xytext=(-12, 0),
            textcoords="offset points", ha="right", va="center", color=INK, fontsize=12)
ax.set_yscale("log"); ax.set_ylim(FLOOR * 0.8, 6)
ax.set_xticks([2, 4, 8]); ax.set_xticklabels(["2-bit", "4-bit", "8-bit"]); ax.set_xlim(-0.2, 8.6)
ax.set_xlabel("KV-cache bit width")
ax.set_ylabel("ΔNLL vs. FP16 cache (nats/token, log)")
ax.set_title("Per-token keys break the model at 2 bits; the value axis barely matters", loc="left")
ax.grid(axis="y", color=GRID, which="major"); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=11, loc="upper right")
fig.text(0.01, 0.01, f"Qwen2.5-0.5B, WikiText-2, {N} chunks × 128 scored tokens, G = R = 32. "
         "Error bars: 95% CI of the mean paired difference.", fontsize=10, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(f"{OUT}/fig1_dnll_vs_bits.png", dpi=200); plt.close()

# ================= Table/Figure 2: residual window =================
ELEMS = 24 * 2 * 2 * 64                     # Qwen2.5-0.5B: layers x (K,V) x KV heads x head_dim
PREFILL, CONT, G = 1024, 128, 32
def est_cache_mb(bits, R):
    sizes, q = [], 0
    for T in range(PREFILL - 1, PREFILL - 1 + CONT + 1):
        while T - q > R and T - q >= G: q += G
        if T >= PREFILL:
            sizes.append(q * ELEMS * (bits + 32 / G) / 8 + (T - q) * ELEMS * 2)
    return np.mean(sizes) / 1e6
fp16_mb = np.mean([T * ELEMS * 2 for T in range(PREFILL, PREFILL + CONT)]) / 1e6

rows = []
for R in [32, 128, 512]:
    for k in CFG:
        d = nll(f"{k}_2bit" + ("" if R == 32 else f"_R{R}")) - base
        rows.append({"configuration": CFG[k][0], "R": R, "est_cache_MB": est_cache_mb(2, R),
                     "compression_vs_fp16": fp16_mb / est_cache_mb(2, R),
                     "dNLL_mean": d.mean(), "dNLL_sd": d.std(ddof=1), "dNLL_95CI": ci(d)})
t2 = pd.DataFrame(rows).round(4)
t2.to_csv(f"{OUT}/table2_residual_window.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5.6))
for k, (lab, col, ls, *_ ) in CFG.items():
    s = t2[t2.configuration == lab].sort_values("R")
    ax.errorbar(s.est_cache_MB, s.dNLL_mean, yerr=s.dNLL_95CI, color=col, ls=ls, lw=2, marker="o",
                ms=8, capsize=4, mec="white", mew=1.5, label=lab)
    last = s.iloc[-1]
    if k in ("KIVI", "both_channel"):
        ax.annotate(lab.split(" (")[0], (last.est_cache_MB, last.dNLL_mean), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=12)
ax.annotate("Per-token keys\n(Flipped, Both per token)", (7.46, 1.5), xytext=(10, 0),
            textcoords="offset points", va="center", fontsize=12)
for R, x in zip([32, 128, 512], [est_cache_mb(2, r) for r in [32, 128, 512]]):
    ax.axvline(x, color=GRID, lw=1, zorder=0)
    ax.text(x, 4.0, f"R = {R}", ha="center", fontsize=11, color=INK2)
ax.set_yscale("log"); ax.set_ylim(0.08, 5)
ax.set_xlim(2.2, 9.6)
ax.set_xlabel(f"Estimated 2-bit cache size (MB per sequence; FP16 = {fp16_mb:.1f} MB)")
ax.set_ylabel("ΔNLL vs. FP16 cache (nats/token, log)")
ax.set_title("A bigger full-precision window doesn't close the value gap", loc="left")
ax.grid(axis="y", color=GRID, which="major"); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=11, loc="center", bbox_to_anchor=(0.5, 0.56))
fig.text(0.01, 0.01, f"2-bit, G = 32, {N} chunks. R = recent tokens kept in FP16. "
         "Cache sizes are estimates (simulation does not pack bits).", fontsize=10, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(f"{OUT}/fig2_residual_window.png", dpi=200); plt.close()

# ================= Figure 3: reconstruction error per layer =================
err = pd.read_csv(f"{RES}/recon_error_by_layer.csv")
AX = {"channel": ("#257de0", "-", "Per channel"), "token": ("#f2a600", "--", "Per token")}
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for a, tensor in zip(axes, ["key", "value"]):
    for axis, (col, ls, lab) in AX.items():
        s = err[(err.tensor == tensor) & (err.axis == axis) & (err.bits == 2)].groupby("layer").rel_err.mean()
        a.plot(s.index, s.values, color=col, ls=ls, lw=2, marker="o", ms=5, label=lab)
        dy = 0 if tensor == "key" else (8 if axis == "channel" else -8)
        a.annotate(lab, (s.index[-1], s.values[-1]), xytext=(6, dy), textcoords="offset points",
                   va="center", fontsize=11)
    a.set_title(f"{tensor.capitalize()}s", loc="left"); a.set_xlabel("Layer")
    a.set_xlim(-0.5, 27.5); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
axes[0].set_ylabel("Relative error ‖X − X̂‖ / ‖X‖")
axes[0].set_ylim(0, 0.9)
for L in [1, 8]:
    v = err[(err.tensor == "key") & (err.axis == "token") & (err.bits == 2) & (err.layer == L)].rel_err.mean()
for x0, x1 in [(-0.5, 2.5), (7.5, 8.5)]:
    axes[0].axvspan(x0, x1, color="#f2f2f2", zorder=0)
fig.suptitle("2-bit reconstruction error: grouping keys per channel cuts key error 2.8×",
             x=0.01, ha="left", fontweight="bold", fontsize=15)
fig.text(0.01, 0.01, "Mean over 10 chunks; first 992 cached tokens (31 full blocks) per layer, G = 32. "
         "Shaded: layers 0–2 and 8, which have the largest key outlier channels (max/median 24–138).",
         fontsize=10, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 0.95)); plt.savefig(f"{OUT}/fig3_recon_error_by_layer.png", dpi=200); plt.close()

t3 = err.groupby(["tensor", "axis", "bits"]).rel_err.mean().unstack("bits").round(4)
t3.to_csv(f"{OUT}/table3_recon_error.csv")

# ================= Table 4: memory, estimated vs measured =================
rows = [{"setting": "FP16 baseline", "est_cache_MB": fp16_mb, "compression": 1.0}]
for b in [8, 4, 2]:
    rows.append({"setting": f"{b}-bit, R = 32", "est_cache_MB": est_cache_mb(b, 32),
                 "compression": fp16_mb / est_cache_mb(b, 32)})
t4 = pd.DataFrame(rows)
core = pd.read_csv(f"{RES}/summary_core_sweep.csv")
t4["measured_peak_GPU_GB"] = core.peak_mem_GB.max()
t4 = t4.round(2); t4.to_csv(f"{OUT}/table4_memory.csv", index=False)

# ================= Table 5: compute used =================
recs = [json.load(open(f"{RES}/{f}")) for f in sorted(os.listdir(RES))
        if f.endswith(".json") and f != "environment.json"]
secs = np.concatenate([r["sec"] for r in recs])
t5 = pd.DataFrame([{"runs": len(recs), "chunk_runs": len(secs),
                    "total_GPU_hours": secs.sum() / 3600,
                    "median_sec_per_chunk": np.median(secs),
                    "IQR_sec": np.subtract(*np.percentile(secs, [75, 25]))}]).round(3)
t5.to_csv(f"{OUT}/table5_compute.csv", index=False)

for name, t in [("Table 1", t1), ("Table 2", t2), ("Table 3", t3), ("Table 4", t4), ("Table 5", t5)]:
    print(f"\n{name}\n", t.to_string())
