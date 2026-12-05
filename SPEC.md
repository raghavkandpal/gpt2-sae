# SPEC: Sparse autoencoder on GPT-2 small

## Idea

GPT-2 represents each token internally as 768 numbers. It tracks far more than 768 concepts, so it packs them on top of each other ("superposition"), and no single number means one thing.

A sparse autoencoder (SAE) untangles this: it learns a dictionary of ~12k directions ("features") such that each 768-number vector is rebuilt from only a few of them. Sparsity pushes each feature toward a single concept. We then inspect features by their top-activating text and steer GPT-2 by adding a feature's direction during generation.

## Paper being reproduced

Gao et al., 2024, *Scaling and Evaluating Sparse Autoencoders* (OpenAI), arXiv:2406.04093. This project reproduces their TopK SAE recipe at small scale (GPT-2 small, one layer, ~10M tokens) on a laptop.

Before milestone 2, pull from the paper (don't quote from memory):
- Their GPT-2 small setup: layer, d_sae, k, tokens trained, normalization, init and dead-latent handling (AuxK loss).
- Their reported metrics for comparable sizes: normalized MSE, dead-latent fraction, downstream loss increase.

Deviations from the paper are allowed for compute, but each one is listed in the teardown.

## Setup

- PyTorch on MPS; Hugging Face `transformers` GPT-2 small (124M), `output_hidden_states=True`.
- Hook point: residual stream after block 6 of 12 (`hidden_states[6]`), d_model = 768.
- Hardware budget: M1, 16 GB RAM, ~15 GB disk for cached activations.

## 1. `cache.py`: record activations

- Stream ~10M tokens of OpenWebText (`datasets`, streaming), context length 128.
- Save layer-6 activations as fp16 to a `np.memmap` in `data/` (~15 GB; never fully in RAM).
- Drop position 0 of each context: its norm is abnormally large and skews training.
- `--tokens` flag so a small sample run comes first.

## 2. `train.py`: train the SAE

- TopK SAE: d_sae = 12,288 (16x), k = 32 active features per token.
  - Encoder: `z = topk(relu(W_enc (x - b_dec) + b_enc), k)`
  - Decoder: `x_hat = W_dec z + b_dec`, decoder columns kept unit-norm.
- TopK sets sparsity directly: no L1 coefficient to tune, fewer dead features.
- Loss: MSE reconstruction. Adam, batch 4,096, ~2 epochs.
- Track dead features (no activation in the last ~1M tokens) every few hundred steps.
- Save checkpoints to `checkpoints/`.

## 3. Quality checks

| Metric | Meaning | Target |
|---|---|---|
| Variance explained | How much of the original vector the reconstruction recovers | > 80% |
| Dead features | Features that never fire | < 10% |
| CE loss increase when spliced in | GPT-2's next-token loss with layer 6 replaced by the SAE reconstruction | Small vs. zero-ablating the layer |

## 4. `explore.py`: look inside

- Top 20 activating contexts per feature, written to a static HTML page with highlighted tokens.
- Steering: during generation add `alpha * W_dec[:, i]` to the layer-6 residual, with alpha in latent-activation units (the decoder column is scaled into raw space by the SAE's input `scale`); compare outputs with and without.

## Milestones

1. Caching works and activations look sane (small sample, then full run).
2. SAE trains and meets the quality targets.
3. Browse features; find 5 clearly nameable ones.
4. One working steering demo.
5. Hugging Face release: SAE weights (safetensors), config, training logs (loss, variance explained, dead features per step) and the feature-browser HTML, with a model card naming the paper and our deviations.
6. Teardown in `TEARDOWN.md`: our metrics next to the paper's, what matched, what didn't and why (scale, data, compute), plus the 5 named features and the steering demo.
7. Matryoshka TopK SAE (Bussmann et al. 2025, arXiv:2503.17547; notes in `docs/research/matryoshka.md`): same cache, d_sae and k. The loss is the mean (the official trainer's equal 1/n weights; the paper's Eq. 5 sums) of reconstruction MSEs over the nested prefixes {384, 1152, 2688, 5760, 12288}; AuxK is unchanged. Compare it against the flat TopK SAE on variance explained, dead features and CE. The first-letter absorption metric may be added, labelled suggestive only, since SAEBench doesn't recommend it below 1B parameters or 16k latents. Deviation: per-token TopK instead of the paper's BatchTopK.

## Out of scope for v1

Multiple layers, web UI, automated feature labeling with an LLM.

## v2 candidates

- Faster training with custom Metal kernels, guided by the profile in RESULTS.md (`profile_step.py`): a fast top-k (or fused encoder matmul + top-k), sparse decoder forward/backward and sparse dW_enc kernels via `torch.mps.compile_shader`, each checked against the dense version. Also a shuffle-buffer data loader, since random-row loading becomes the bottleneck once the GPU is faster. Benchmark against PyTorch MPS and plain MLX, with a roofline analysis.
- SASA, Subspace-Aware SAEs (arXiv:2606.06333; notes in `docs/research/sasa.md`): group decoder subspaces with top-s group gating. Its gains are mixed in the controlled v2 comparison, and the released configs disable the nuclear-norm term. Its signed group codes would need changes to `explore.py`.
