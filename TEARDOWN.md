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
- **Error scales as a power law in dictionary size.** NMSE ∝ n^-0.22 over 3,072 to 12,288 latents, close to the paper's -0.24 to -0.26 (section below).
- **Reconstruction quality is in the paper's range.** 86.5% variance explained clears the 80% target. The paper's ~83% is for layer 8; mid-depth layers reconstruct more easily (the paper's layer ablation shows NMSE rising with depth), so ours is probably not better like for like.
- **Features are interpretable and steerable.** Five clear features from a sample of 300 (a city, mobile devices, sufficiency, harm, a Wikipedia formatting marker), and adding the Seattle feature at about its natural activation turns "a city called New York City" into "a city called Seattle".

## What didn't, and why

- **CE increase is higher than the paper's headline (0.120 vs ~0.073).** Expected: their figure is for a dictionary 10x larger. Loss recovered grows with n.
- **Training wasn't converged.** NMSE was still falling at the end (0.140 → 0.135 over the last ~1,500 steps). The paper trains about 500x more tokens. On this laptop, more tokens means a bigger cache (15.4 GB per 10M) or more epochs over the same data.
- **The learning rate check misled.** A 400-step sweep favoured 8e-4 strongly (NMSE 0.191 vs 0.231 at 4e-4). At full length the two ended almost level (0.867 vs 0.865 variance explained), with 8e-4 leaving 12x more dead latents. Short sweeps overstate gains from higher learning rates.
- **Some features split by token rather than by concept.** The Seattle feature also fires at about half strength on every "Washington", including The Washington Post; the harm feature prefers the word "hurt". This is the token-level absorption and splitting that later work targets. A second seed's Seattle latent doesn't have the overlap, so it is partly an accident of one run (below).

## Scaling with dictionary size

The paper's headline is that SAE error falls as a power law in the number of latents. We trained 3,072 and 6,144 latents alongside the main 12,288, all on the same 20M tokens at k=32, with the learning rate scaled as 1/sqrt(n) as the paper prescribes.

| Latents | Variance explained | CE increase |
|---|---|---|
| 3,072 | 0.816 | 0.190 |
| 6,144 | 0.845 | 0.142 |
| 12,288 | 0.865 | 0.120 |

NMSE fits n^-0.22 within 1.1%, against the paper's -0.24 (averaged over k) to -0.26 (GPT-2 small). That is close for three points, 500x fewer tokens and a different layer. The slope flattens from -0.25 to -0.20 at the larger end, which fits undertraining: a fixed token budget hurts bigger dictionaries more, and the paper measures at convergence. Even 3,072 latents clear the 80% target.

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

A follow-up from Bussmann et al. 2025 (arXiv:2503.17547): same data, settings and learning rate, but the loss is the mean of the reconstruction errors using only the first 384, 1152, 2688, 5760 and all 12288 latents. Early latents must then reconstruct on their own, which pushes general features to the front and specific ones to the back.

| Held-out | Flat | Matryoshka |
|---|---|---|
| Variance explained, first 384 latents only | none (NMSE 1.025) | **0.570** |
| Variance explained, first 2688 | 0.203 | **0.772** |
| Variance explained, all 12288 | **0.865** | 0.840 |
| CE increase when spliced in | **0.120** | 0.154 |
| Dead (1M window) / never fired on held-out | 0.016% / 7.2% | 0.024% / 29.5% |
| Training time | 57 min | 78 min |

**What matched the paper:** the nesting works as described: 3% of the dictionary recovers 57% of the variance, where the flat SAE's latent order carries no meaning. Full-size reconstruction is slightly worse (paper: 70% vs 72% on Gemma-2-2B; ours: 84.0% vs 86.5%), and training is slower (paper: about +50%; ours: +36%).

**What we couldn't measure:** the paper's main claim, less feature absorption, rests on the first-letter absorption metric, which SAEBench doesn't recommend below 1B parameters or 16k latents. We didn't run it.

**One case study instead: Seattle vs "Washington".** Pairing latents by decoder cosine (`compare.py`, 4,000 fresh contexts):

| Latent | Seattle | Washington (any) |
|---|---|---|
| Flat 4382, "Seattle" | 0.39 | 0.20, on every occurrence |
| Matryoshka 8578 (last group), cosine 0.64 to it | 0.35 | 0.00, on 3% |
| Matryoshka 369 (first group), "Pacific Northwest", cosine 0.91 to flat 8669 | 0.57 | 0.47 |

Matryoshka builds the hierarchy the paper describes: a broad Pacific Northwest feature in its first 384 latents, and a Seattle feature in its last group that no longer fires on "Washington". The ambiguity moved up into the broad feature, which fires on any "Washington", Washington Post included, rather than disappearing. That is one example on small counts (9 Seattle, 58 Washington). **And a second flat SAE (seed 1) also has a Seattle latent that ignores "Washington" (0.00).** So the overlap was specific to the seed-0 run, and with one seed per architecture we can't credit the clean Seattle feature to Matryoshka. What Matryoshka does reliably show here is the ordering: broad feature first, specific feature last.

**Feature stability.** Matched by best decoder cosine (random directions: median 0.14), flat and Matryoshka share fewer features than you might expect: median 0.49, with 13% above 0.7. The overlap falls steadily by group, from 46% above 0.7 in Matryoshka's first 384 latents to 6% in its last 6,528, so the late groups mostly hold directions the flat SAE never learned. The two flat runs (lr 4e-4 and 8e-4) look more alike (median 0.71), but they share seed 0, and half their best matches are the same latent index. That similarity is mostly the shared initialization. A proper test with a different seed (same settings) gives median 0.59, 29% above 0.7 and 6% above 0.9: about a third of features reappear closely in an independent run, and the rest are run-specific at this training budget. Of the named features, the Wikipedia heading (0.97) and Pacific Northwest (0.90) features are stable; Seattle (0.55) and mobile devices (0.50) are not. Final quality is unchanged across seeds (variance explained 0.862 vs 0.865, CE increase 0.120 for both).

**New in our run:** 29.5% of Matryoshka latents never fired on 8,001 held-out tokens (flat: 7.2%), while almost none are dead over 1M training tokens. The dictionary has become more skewed toward rare latents.

**Deviations from Bussmann et al.:** per-token TopK instead of BatchTopK, the mean over prefixes instead of the paper's sum (the official trainer uses the mean), and 20M tokens instead of 500M.

## Engineering notes

- **Activation cache:** 10M tokens of layer-6 activations as an fp16 memmap (15.4 GB), cached in about 14 minutes by running only GPT-2's first 6 blocks.
- **A hang at exit:** abandoning the Hugging Face parquet stream mid-file left a pyarrow thread blocking process exit for 20+ minutes (apache/arrow#45214). Every script now exits through `os._exit` after flushing, and still returns a nonzero code with a traceback on failure.
- **Throughput:** 1.42 steps/s at batch 4,096 once AuxK was active (2.19 steps/s before). The full run peaked at about 0.5 GB of swap.
