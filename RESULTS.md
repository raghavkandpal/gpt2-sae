# Milestone 2 results: TopK SAE, GPT-2 small layer 6

Full-scale run on an Apple M1 (16 GB, MPS, fp32). Checkpoint: `checkpoints/full.pt` (gitignored).

## Quality (held-out data; `train.py --eval-only`)

| Metric | Ours | Paper (approx., from Figs.) | Target |
|---|---|---|---|
| Variance explained, raw (1 - NMSE vs mean predictor) | **0.865** | ~0.83 at n=12288 (interpolated, converged, layer 8) | > 0.80 |
| Variance explained, paper-style NMSE | **0.867** | same | > 0.80 |
| Dead latents (no fire in last 1M train tokens) | **0.016%** (2 of 12288) | ~1e-4 (n=2^17, L0=32) | < 10% |
| Never fired on 8,001 held-out tokens | 7.2% | not reported | n/a |
| L0 | 32.0 | 32 | = k |
| CE clean / spliced / zero-ablated | 3.456 / 3.576 / 11.858 | n/a | n/a |
| CE increase, spliced vs clean | **0.120** | ~0.073 (n=131072, layer 8) | small |
| CE increase relative to zero-ablation (0.120 vs 8.402) | 1.4% | not comparable (paper avoids this metric) | small |

All targets met. NMSE 0.135 beats the paper's converged ~0.17 (interpolated for n=12288): the paper's number is at layer 8 on 64-token contexts, so not like for like (layer 6 is probably easier to reconstruct, see deviations). CE increase is higher than the paper's n=131072 figure, which is expected at a 10x smaller dictionary.

## LR 8e-4 retrain (checkpoints/full_8e-4.pt)

Same settings, lr 8e-4 (train 3540 s, 3604 s with eval). The 400-step check had suggested a large gain; at full length the two LRs end up nearly equal.

| Metric | lr 4e-4 | lr 8e-4 |
|---|---|---|
| Variance explained, raw | 0.865 | 0.867 |
| Variance explained, paper-style | 0.867 | 0.868 |
| Dead (1M window) | 0.016% | 0.195% |
| Never fired on held-out | 7.2% | 11.1% |
| CE spliced / increase | 3.576 / 0.120 | 3.573 / 0.117 |

8e-4 is marginally better on NMSE and CE but has about 12x more dead latents (still far under 10%). Not a meaningful difference; the tables above remain the 4e-4 run.

## Settings

d_sae 12288, k 32, batch 4096, 2 epochs (4878 steps, 19.98M tokens), Adam lr 4e-4 constant, AuxK k_aux=512 alpha 1/32, dead window 1M tokens, seed default. 10M cached tokens from OpenWebText, ctx 128. CE eval on 256 held-out contexts.

LR check (400 steps each, same settings): 1e-4 NMSE 0.384, 2e-4 0.298, 4e-4 0.231. 8e-4 was checked later (400 steps: NMSE 0.191) and then run in full, see above.

## Wall-clock

| Step | Time |
|---|---|
| Caching 10M tokens (15.4 GB) | ~14 min (12:35 to 12:49) |
| LR check, 3 runs of 400 steps + eval | ~17 min (about 345 s each) |
| Full training | 3443 s train (57 min), 3504 s with eval |
| `--eval-only` | 53 s |

Training ran at 1.42 steps/s, slower than the 2.19 steps/s measured earlier, with AuxK active from about step 250. Swap stayed at about 0.5 of 2 GB throughout.

## Deviations from the paper

1. **Layer 6** (`hidden_states[6]`) vs layer 8. Not directly comparable.
2. **Normalization:** dataset-level mean and one scalar (buffers in the SAE, mse_scale 768) instead of per-token mean-subtract and unit norm. High-norm tokens get more weight. Position 0 (norm ~3000 vs ~79) is dropped.
3. **Context 128** vs 64.
4. **Tokens:** 20M trained (10M x 2 epochs) vs ~1e10 to convergence, roughly 500x less.
5. **Batch 4096** vs 131072; LR 4e-4 picked from a 400-step sweep, not tuned to convergence.
6. **Dead window 1M tokens** vs 10M (10M would equal the whole dataset). AuxK therefore starts early.
7. No EMA of weights, fp32 on MPS, no encoder-magnitude init. Dataset OpenWebText (paper's dataset is unknown).
8. Paper numbers are read off log-scale figures, good to about 10%.

## Caveats

- NMSE was still falling slowly at the end (0.140 at step 3350, 0.135 at the end); more tokens would help.
- The AuxK term in the training log oscillates between 0 and ~1; it is normalized, so this reflects whether any latent was dead in that batch, not instability.

# Milestone 7: Matryoshka TopK SAE (checkpoints/matryoshka.pt)

Same data and settings as the 4e-4 flat run (d_sae 12288, k 32, batch 4096, 4878 steps, lr 4e-4), plus `--groups 384,1152,2688,5760,12288`: the loss is the mean of the reconstruction MSEs using only the first 384, 1152, 2688, 5760 and 12288 latents. Training took 4661 s (78 min) at 1.04 steps/s, 36% slower than flat. Log: `logs/matryoshka.log`, `checkpoints/matryoshka.jsonl`.

| Metric (held-out) | Flat TopK | Matryoshka TopK |
|---|---|---|
| Variance explained, raw (full dictionary) | **0.865** | 0.840 |
| Variance explained, paper-style | **0.867** | 0.843 |
| Raw NMSE using only the first 384 latents | 1.025 | **0.430** |
| … first 1152 | 0.940 | **0.294** |
| … first 2688 | 0.797 | **0.228** |
| … first 5760 | 0.494 | **0.187** |
| … all 12288 | **0.135** | 0.160 |
| Dead (1M-token window) | 0.016% | 0.024% |
| Never fired on 8,001 held-out tokens | **7.2%** | 29.5% |
| CE spliced / increase | **3.576 / 0.120** | 3.610 / 0.154 |
| CE increase as a share of zero-ablation | **1.4%** | 1.8% |

- **The nesting works.** The first 384 Matryoshka latents alone explain 57% of the variance; the first 384 flat latents explain nothing (NMSE above 1, worse than predicting the mean), because a flat SAE's latent order is arbitrary.
- **The cost at full size is small but real:** 2.5 points of variance explained and 0.034 nats of CE, in line with the paper's report of slightly worse reconstruction (70% vs 72% on Gemma-2-2B).
- **More latents are rare.** 29.5% never fired on the held-out sample vs 7.2% for flat, while the 1M-token dead fraction stays tiny (0.024%). The large later groups seem to hold rarer, more specific features, which 8,001 tokens don't reach.
- Deviations from Bussmann et al. 2025: per-token TopK instead of BatchTopK, the mean over prefixes instead of the sum (as the official trainer does), and fixed prefixes. Absorption was not measured (the metric isn't validated below 1B parameters).

# Feature comparison across SAEs (`compare.py`)

## Matching decoder directions

For each latent, the highest cosine similarity between its decoder direction and any decoder direction of the other SAE. Random unit vectors give a median of 0.139 here.

| Pair | Median best cosine | > 0.9 | > 0.7 | > 0.5 |
|---|---|---|---|---|
| Flat 4e-4 vs flat 8e-4 | 0.713 | 13.7% | 52.5% | 85.1% |
| Flat vs Matryoshka | 0.493 | 1.5% | 12.9% | 48.4% |

Matryoshka latents matched against the flat SAE, by group:

| Matryoshka latents | Median best cosine | > 0.7 |
|---|---|---|
| 0–384 | 0.678 | 45.8% |
| 384–1152 | 0.634 | 36.7% |
| 1152–2688 | 0.578 | 23.8% |
| 2688–5760 | 0.499 | 12.6% |
| 5760–12288 | 0.370 | 5.6% |

- All runs use seed 0, so they start from the same weights. For the two flat runs, 50.2% of best matches are the same latent index, so much of their similarity is shared initialization, not convergence. For flat vs Matryoshka only 12.9% are, and same-index pairs have median cosine 0.098: the Matryoshka loss moved latents far from where they started.
- Matryoshka's early groups resemble flat features; its late groups mostly hold directions the flat SAE doesn't have.

## Seattle vs "Washington"

Mean activation on each word over 4,000 fresh contexts (`compare.py words`; 58 "Washington", 9 "Seattle", 5 "Portland"). Latents were paired by decoder cosine.

| Latent | Seattle | Portland | Washington (any) |
|---|---|---|---|
| Flat 8669, "Pacific Northwest cities" | 0.40 | 0.45 | 0.22 |
| Matryoshka 369 (group 1), cosine 0.91 to flat 8669 | 0.57 | 0.62 | 0.47 |
| Flat 4382, "Seattle" | 0.39 | 0.15 | **0.20, on 100% of occurrences** |
| Matryoshka 8578 (group 5), cosine 0.64 to flat 4382 | 0.35 | 0.11 | **0.00, on 3%** |

The flat Seattle feature fires on every "Washington", Washington Post included. Matryoshka puts a broad Pacific Northwest feature in its first group and a Seattle feature in its last, and the Seattle feature no longer fires on "Washington". The broad parent takes "Washington" instead, so the ambiguity moved up the hierarchy rather than disappearing. One example on small counts, not an absorption metric. **Corrected by the seed-1 run below:** a flat SAE from a different seed also has a Seattle latent that ignores "Washington", so the overlap in flat 4382 was one run's accident, not something only Matryoshka fixes.

# Scaling with dictionary size (checkpoints/scale_*.pt)

Same data, k=32, 2 epochs (20M tokens), batch 4096. Learning rate scaled as 1/sqrt(n) from 4e-4 at 12,288, following the paper's LR rule: 8e-4 at 3,072 and 5.66e-4 at 6,144.

| Latents | Variance explained (raw / paper-style) | Raw NMSE | CE increase | Never fired on held-out | Dead (1M) | Train time |
|---|---|---|---|---|---|---|
| 3,072 | 0.816 / 0.820 | 0.184 | 0.190 (2.3%) | 0.07% | 0% | 37 min |
| 6,144 | 0.845 / 0.848 | 0.155 | 0.142 (1.7%) | 1.0% | 0.016% | 49 min |
| 12,288 | 0.865 / 0.867 | 0.135 | 0.120 (1.4%) | 7.2% | 0.016% | 57 min |

Power-law fits over the three points (max fit error in brackets):
- **NMSE ∝ n^-0.22** (1.1%): each doubling multiplies the error by 0.86. Paper-style NMSE gives -0.218. The paper reports -0.24 averaged over k, and about -0.26 on GPT-2 small, at convergence.
- **CE increase ∝ n^-0.33** (4.2%).
- The slope flattens between pairs: -0.25 from 3,072 to 6,144, -0.20 from 6,144 to 12,288. A fixed 20M-token budget undertrains larger dictionaries more, and the paper's exponent is measured at convergence, so the true L(N) slope here is probably steeper than -0.22.
- The share of latents that never fire on 8,001 held-out tokens grows fast with n (0.07% → 1.0% → 7.2%): bigger dictionaries spend more latents on rare features.
- Training time grows much less than the encoder FLOPs (4x the latents, 1.5x the time), so the step time isn't dominated by the matmuls.

# Where a training step's time goes (`profile_step.py`)

Batch 4096, MPS, synchronized after each phase, median of 22 steps, AuxK active.

| Phase | 12,288 latents | 3,072 latents |
|---|---|---|
| Load batch: 4096 random rows from the 15.4 GB memmap (as train.py) | ~380 ms (mostly uncached) | not measured cold* |
| Load batch: one contiguous block of 4096 rows | 18 ms | 5 ms |
| Encode + top-k + decode + MSE | 216 ms | 61 ms |
| AuxK (top-512 + decode) | 139 ms | 38 ms |
| Backward | 329 ms | 85 ms |
| Projection + Adam + decoder normalization | 38 ms | 12 ms |
| GPU total | ~730 ms | ~200 ms |
| Real step in train.py | 704 ms | 453 ms |

\* The second run read the same rows, so they came from the OS page cache (15 ms).

Single operations at 12,288 latents:

| Op | ms |
|---|---|
| Encoder matmul (77 GFLOP, about 1.5 TFLOPS, ~58% of the M1's fp32 peak) | 51.5 |
| `topk` k=32 over 12,288 | 63.9 |
| `topk` k=512 (AuxK) | 63.9 |
| Dense decode `z @ W_dec.T` | 57.1 |
| Zeros + scatter to build dense z | 10.4 |
| Naive sparse decode in PyTorch (gather 32 columns per token) | 131.4 |

- **At 12,288 latents the GPU is the bottleneck.** Its ~730 ms matches the 704 ms real step. Loading the next batch (~380 ms) runs on the CPU while the GPU is still busy, so it's hidden. This corrects the earlier guess, made from the scaling runs' timings, that the matmuls weren't the bottleneck.
- **At 3,072 latents loading is the bottleneck.** The GPU needs ~200 ms but the step takes 453 ms, about the cost of 4096 random reads from a file larger than free RAM. So small dictionaries barely train faster than big ones.
- **`topk` costs more than the encoder matmul** and runs twice per step (k=32 and AuxK's k=512): about 128 ms, 18% of the step.
- **About 8 dense matmuls of ~55 ms each** (encoder and decoder forward, AuxK decode, and the backward ones) make up roughly 60% of the step. Most of them multiply by a z that is 99.7% zeros.
- **Sparse decoding needs a real kernel.** Doing it with PyTorch gathers (131 ms) is slower than the dense matmul (57 ms), because it materializes a 400 MB gathered tensor.

**What this means for v2:** a fast top-k (or the fused encoder + top-k) and sparse decode/backward kernels could plausibly halve the GPU time, from ~730 to ~350 ms. That is closer to 2x than the 5x first estimated, because the encoder matmul, top-k and elementwise work remain. Once the GPU is faster, random-row loading (~380 ms) becomes the bottleneck, so the data loader also needs a shuffle buffer: read large contiguous chunks into RAM and shuffle within them.

**Chunked loader (after this profile).** `train.py` now reads the cache in contiguous 2^20-row chunks (1.6 GB), in random chunk order, shuffling within each chunk. Speed at step 300, against the earlier runs at the same point:

| Latents | Random rows | Chunked | Speedup |
|---|---|---|---|
| 3,072 | 1.93 steps/s | 6.17 steps/s | 3.2x |
| 12,288 | 1.56 steps/s | 2.06 steps/s | 1.3x |

The 12,288 run's training-batch NMSE at step 300 is unchanged (0.266 vs 0.263, same lr). The headline runs above used the old random-row loader.

# Seed stability (checkpoints/seed1.pt)

The flat 12,288-latent SAE retrained with seed 1 (different init and data order) and the new chunked loader. Training took 51 min vs 57.

| Metric (held-out) | Seed 0, random-row loader | Seed 1, chunked loader |
|---|---|---|
| Variance explained, raw / paper-style | 0.865 / 0.867 | 0.862 / 0.864 |
| CE spliced / increase | 3.576 / 0.120 | 3.576 / 0.120 |
| Dead (1M window) | 0.016% | 0% |
| Never fired on held-out | 7.2% | 7.1% |

Seed and loader changed together, so the 0.003 difference in variance explained can't be pinned on either; CE is identical. The loader doesn't hurt quality in any way that matters.

**Feature matching across seeds:**

| Pair | Median best cosine | > 0.9 | > 0.7 | > 0.5 |
|---|---|---|---|---|
| Seed 0 vs seed 1 | 0.593 | 6.4% | 29.0% | 69.8% |
| (for reference) flat vs Matryoshka | 0.493 | 1.5% | 12.9% | 48.4% |

- None of the best matches share a latent index, so the earlier same-seed comparison's 0.71 median was mostly shared initialization; 0.59 is the real figure. 64% of latents are mutual nearest neighbours.
- About 29% of features are reproduced closely (above 0.7) by an independent run; most of the dictionary is run-specific at this training budget.
- Named features vary: the Wikipedia heading feature (7352) has a twin at 0.97 and the Pacific Northwest feature (8669) at 0.90, but "enough" (0.65), "hurt" (0.61), Seattle (0.55) and mobile devices (0.50) only have rough counterparts.
- **Seattle in seed 1:** the closest latent (7664) fires on Seattle (0.25) and not on "Washington" (0.00, on 3%), and Seattle is spread over several latents (4500 "Pacific Northwest" 0.30, 12211 0.27, 7664 0.25). So the flat seed-0 SAE's Seattle/"Washington" overlap was specific to that run, and the Matryoshka comparison above (one seed each) can't attribute the clean Seattle latent to Matryoshka.
