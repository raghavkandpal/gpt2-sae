# Teardown: TopK SAE on GPT-2 small, on a laptop

A small-scale reproduction of Gao et al. 2024, *Scaling and Evaluating Sparse Autoencoders* (arXiv:2406.04093), on an Apple M1 with 16 GB: one SAE with 12,288 latents and k=32 on GPT-2 small's layer-6 residual stream, trained on 20M tokens (about 1 hour). Details: [RESULTS.md](RESULTS.md) (metrics), [FEATURES.md](FEATURES.md) (named features and steering), [PAPER_NOTES.md](PAPER_NOTES.md) (the recipe as verified against the paper and its code).

## Our numbers next to the paper's

| Metric | Ours | Paper | Comparable? |
|---|---|---|---|
| Variance explained (1 - NMSE) | **0.865** | ~0.83 at n=12288, converged, layer 8 | Loosely: different layer and context, ~500x fewer tokens |
| Dead latents | **0.016%** (2 of 12,288) | ~0.01% | Yes in spirit; our window is 1M tokens vs their 10M |
| CE increase when spliced in | **0.120** nats | ~0.073 at n=131,072 | No: their dictionary is 10x larger |
| CE increase as a share of zero-ablation | **1.4%** | not reported | n/a |
| L0 | 32 | 32 | Yes |

Paper numbers are read off log-scale figures and are good to about 10%.

## What matched

- **TopK keeps latents alive.** With AuxK and tied init, only 2 of 12,288 latents were dead at the end, in line with the paper's claim that TopK plus AuxK nearly eliminates dead latents.
- **No sparsity coefficient to tune.** k sets L0 exactly (32.0), so the only real hyperparameter search was the learning rate.
- **Reconstruction quality is in the paper's range.** 86.5% variance explained clears the 80% target. The paper's ~83% is for layer 8; mid-depth layers reconstruct more easily (the paper's layer ablation shows NMSE rising with depth), so ours is probably not better like for like.
- **Features are interpretable and steerable.** Five clear features from a sample of 300 (a city, mobile devices, sufficiency, harm, a Wikipedia formatting marker), and adding the Seattle feature at about its natural activation turns "a city called New York City" into "a city called Seattle".

## What didn't, and why

- **CE increase is higher than the paper's headline (0.120 vs ~0.073).** Expected: their figure is for a dictionary 10x larger. Loss recovered grows with n.
- **Training wasn't converged.** NMSE was still falling at the end (0.140 → 0.135 over the last ~1,500 steps). The paper trains about 500x more tokens. On this laptop, more tokens means a bigger cache (15.4 GB per 10M) or more epochs over the same data.
- **The learning rate check misled.** A 400-step sweep favoured 8e-4 strongly (NMSE 0.191 vs 0.231 at 4e-4). At full length the two ended almost level (0.867 vs 0.865 variance explained), with 8e-4 leaving 12x more dead latents. Short sweeps overstate gains from higher learning rates.
- **Some features split by token rather than by concept.** The Seattle feature also fires at about half strength on every "Washington", including The Washington Post; the harm feature prefers the word "hurt". This is the token-level absorption and splitting that later work (Matryoshka SAEs, below) targets.

## Deviations from the paper

1. **Layer 6** (`hidden_states[6]`) instead of layer 8.
2. **Context 128** instead of 64, with position 0 dropped (its norm is about 3000 vs about 79 elsewhere).
3. **20M tokens** (10M cached × 2 epochs) instead of about 1e10, roughly 500x less.
4. **Batch 4,096** instead of 131,072; learning rate 4e-4 picked from a short sweep.
5. **Dead-latent window of 1M tokens** instead of 10M (10M would be the whole dataset), so AuxK turns on early.
6. **Normalization:** one dataset-level mean and scalar scale instead of per-token normalization, so high-norm tokens get more weight. We report both raw and paper-style NMSE (0.865 vs 0.867).
7. **No weight EMA**, fp32 on MPS, no encoder-magnitude init.
8. **Dataset:** OpenWebText; the paper's dataset is not stated.

## Matryoshka SAE (milestone 7)

*Pending: same data and settings, with the loss summed over nested prefixes of the dictionary (Bussmann et al. 2025, arXiv:2503.17547). Comparison with the flat SAE goes here.*

## Engineering notes

- **Activation cache:** 10M tokens of layer-6 activations as an fp16 memmap (15.4 GB), cached in about 14 minutes by running only GPT-2's first 6 blocks.
- **A hang at exit:** abandoning the Hugging Face parquet stream mid-file left a pyarrow thread blocking process exit for 20+ minutes (apache/arrow#45214). Every script now exits through `os._exit` after flushing, and still returns a nonzero code with a traceback on failure.
- **Throughput:** 1.42 steps/s at batch 4,096 once AuxK was active (2.19 steps/s before). The full run peaked at about 0.5 GB of swap.
