# Does KIVI's key/value asymmetry hold in a small model?

AI 410 final project (Fall 2026), Sharvari Purighalla.

This project tests the grouping rule from KIVI (keys quantized per channel, values per token) in Qwen2.5-0.5B. It compares all four key/value grouping combinations at 2, 4 and 8 bits against an FP16 KV cache. It also tests whether the size of the full-precision window explains the results, and measures reconstruction error per layer.

Quantization is **simulated**: cache values are quantized and immediately dequantized, so the damage to model quality is real but no memory is saved. Cache sizes in the results are **estimates**. GPU memory and runtimes are **measured**.

## Contents

| Path | What it is |
|---|---|
| `notebooks/00_pilot.ipynb` | Pilot: correctness checks, key/value channel magnitudes, baseline + four 2-bit configurations on 5 chunks, timing |
| `notebooks/01_core_sweep.ipynb` | Main comparison: FP16 baseline + 4 groupings × 3 bit widths = 13 runs, 50 chunks each |
| `notebooks/02_window_and_recon_error.ipynb` | Full-precision window R = 128 and 512 (four groupings, 2-bit; R = 32 comes from notebook 01), and reconstruction error per layer |
| `scripts/kvq.py` | The quantizer, cache update rule and teacher-forced evaluation (the same code is embedded in the notebooks) |
| `scripts/make_figures.py` | Builds every figure and table from `results/` (no GPU needed) |
| `results/` | Saved per-chunk results: one JSON per run (`nll` = mean NLL per chunk, `sec` = seconds per chunk, `peak_mem_gb`), summary CSVs, reconstruction-error CSVs, `environment.json` |
| `results/pilot/` | Pilot results (5 chunks) |
| `figures/` | Final figures and tables used in the report and presentation |

## Environment

Measured on Google Colab with an NVIDIA Tesla T4 (16 GB). Versions are from `results/environment.json`:

- Python 3.13.16
- PyTorch 2.14.1+cu130
- Transformers 5.22.1
- Datasets 4.8.5
- pandas, matplotlib, numpy (figures)

## Model and data

Both download automatically from Hugging Face the first time a notebook runs. No access request is needed.

- Model: [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B), loaded in FP16
- Data: [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext), config `wikitext-2-raw-v1`, test split. It is concatenated, tokenized (299,078 tokens), and split into non-overlapping chunks of 1,152 tokens. The first 50 chunks are used.

## How to rerun

1. Open `notebooks/01_core_sweep.ipynb` in Google Colab, set **Runtime → Change runtime type → T4 GPU**, and choose **Run all**. Results are saved to `My Drive/kivi_project/results/` after every chunk. If Colab disconnects, run it again: finished work is skipped.
2. Then run `notebooks/02_window_and_recon_error.ipynb` the same way. It reads notebook 01's results from the same folder.
3. Make the figures and tables (any machine, no GPU):

   ```
   python scripts/make_figures.py results figures
   ```

## Settings

| Setting | Value |
|---|---|
| Protocol | Prefill 1,023 tokens, quantize the cache, then score 128 tokens one at a time with teacher forcing |
| Quantization | Asymmetric min-max, one FP16 scale and zero point per group |
| Group size G | 32 |
| Full-precision window R | 32 (main sweep); 128 and 512 (window investigation) |
| Grouping axes | Keys and values each per channel or per token |
| Bit widths | 2, 4, 8 |
| Metric | Mean NLL per chunk; ΔNLL = run − baseline on the same chunk; perplexity = exp(mean NLL) |
| Repetitions | Runs are deterministic; the 50 chunks serve as paired repetitions |

## Runtime and memory

- 21 runs (1,050 chunk-runs): **1.24 GPU-hours measured** on a T4, median 4.1 s per chunk
  - Notebook 01: about 47 minutes
  - Notebook 02: about 30 minutes
- Peak GPU memory: **1.49 GB measured** for every configuration (simulation does not shrink storage)
- Estimated compressed-cache size per 1,151-token sequence: 13.4 MB (FP16), 7.6 MB (8-bit), 4.3 MB (4-bit), 2.7 MB (2-bit)

## Correctness checks (in the notebooks)

- With quantization off, the step-by-step cache path gives the same top-1 prediction as one full forward pass at every position (max logit difference 0.047, from FP16 rounding).
- The quantizer reproduces a hand-worked 3 × 3 example exactly.
- Every value stays within half a quantization step; constant groups are handled.
- All 8-bit runs are within 0.002 of the FP16 baseline.

## Attribution

- KIVI: Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," ICML 2024 ([arXiv:2402.02750](https://arxiv.org/abs/2402.02750)). The official repository ([jy-yuan/KIVI](https://github.com/jy-yuan/KIVI)) was used as a reference for its grouping and residual-cache logic. No code was copied from it.
- Qwen2.5 (Qwen Team, Alibaba), via Hugging Face.
- WikiText-2 (Merity et al., 2016), via Hugging Face.
- PyTorch, Hugging Face Transformers and Datasets, pandas, matplotlib.
- AI assistance: the quantizer, evaluation and figure code was written by me with some help from Claude (Anthropic), and AI was used to help clean up and organize the code and repository. I designed the experiment and the window investigation, ran all experiments, validated the code with the checks above, and interpreted the results.
