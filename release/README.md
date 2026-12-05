---
license: mit
base_model: openai-community/gpt2
tags:
  - sparse-autoencoder
  - interpretability
  - gpt2
datasets:
  - Skylion007/openwebtext
---

# TopK and Matryoshka sparse autoencoders for GPT-2 small, layer 6

A small-scale reproduction of the TopK SAE recipe from Gao et al. 2024, [*Scaling and Evaluating Sparse Autoencoders*](https://arxiv.org/abs/2406.04093), trained in about an hour on an Apple M1 laptop (16 GB), plus a Matryoshka variant ([Bussmann et al. 2025](https://arxiv.org/abs/2503.17547)) trained on the same data. Code, tests and the full write-up are at [github.com/raghavkandpal/gpt2-sae](https://github.com/raghavkandpal/gpt2-sae).

## Files

| Path | What |
|---|---|
| `topk/sae.safetensors` | Weights: `W_enc`, `b_enc`, `W_dec`, `b_pre`, and the normalization buffers `mean`, `scale` |
| `topk/config.json` | d_model 768, d_sae 12288, k 32, hook point, normalization, tokens trained |
| `topk/train_log.jsonl` | Loss, NMSE (raw and paper-style), L0 and dead fraction every 50 steps (rebuilt from the console log, so values are rounded to 4 significant figures) |
| `topk/features.html` | Top 20 activating contexts for 300 features spread across the frequency ranking |
| `matryoshka/` | The same four files for the Matryoshka SAE; `config.json` has `groups: [384, 1152, 2688, 5760, 12288]` |

## Model

- **Hook:** the residual stream after block 6 of 12 (`hidden_states[6]`, the output of `transformer.h[5]`), positions 1 and up. Position 0 is excluded from training because its norm is about 40x larger.
- **Encoder:** `z = relu(topk(W_enc (x_n - b_pre) + b_enc, k=32))`, where `x_n = (x - mean) / scale` uses the stored buffers.
- **Decoder:** `x_hat = (W_dec z + b_pre) * scale + mean`, with unit-norm decoder columns. Reconstructions come back in GPT-2's raw activation space.
- **Training:** 20M tokens of OpenWebText (10M cached tokens × 2 epochs) in 128-token contexts. Adam, lr 4e-4, batch 4096, AuxK loss (k_aux 512, alpha 1/32) for dead latents, tied init, b_pre initialized at the geometric median.

## Usage

```python
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from sae import TopKSAE  # sae.py from the GitHub repo

sae = TopKSAE(d_model=768, d_sae=12288, k=32)
sae.load_state_dict(load_file(hf_hub_download("square-diff/gpt2-small-l6-sae", "topk/sae.safetensors")), strict=False)  # since_fired is training-only

# Matryoshka: TopKSAE(768, 12288, 32, groups=[384, 1152, 2688, 5760, 12288]) and "matryoshka/sae.safetensors"
# h: GPT-2 hidden_states[6], shape (..., 768), positions 1+
x_hat, z = sae(h)
```

## Results (held-out data)

| Metric | Ours | Paper (approx.) |
|---|---|---|
| Variance explained | 0.865 | ~0.83 at n=12288, layer 8, converged |
| Dead latents (1M-token window) | 0.016% (2 of 12,288) | ~0.01% |
| CE loss clean / spliced / zero-ablated | 3.456 / 3.576 / 11.858 | n/a |
| CE increase when spliced in | 0.120 nats (1.4% of the zero-ablation increase) | ~0.073 at n=131,072 |
| L0 | 32 | 32 |

The paper's numbers are for layer 8, 64-token contexts and about 500x more tokens, so the comparison is loose.

## Scaling with dictionary size

Extra runs at 3,072 and 6,144 latents (not released), same data, learning rate scaled as 1/sqrt(n):

| Latents | Variance explained | CE increase |
|---|---|---|
| 3,072 | 0.816 | 0.190 |
| 6,144 | 0.845 | 0.142 |
| 12,288 | 0.865 | 0.120 |

NMSE fits n^-0.22, close to the paper's -0.24 to -0.26 at convergence.

## Matryoshka variant

The loss is the mean of the reconstruction errors using only the first 384, 1152, 2688, 5760 and all 12288 latents, so early latents must reconstruct on their own. Same data, settings and lr; 78 min of training.

| Held-out | Flat (`topk/`) | Matryoshka (`matryoshka/`) |
|---|---|---|
| Variance explained, first 384 latents only | none | 0.570 |
| Variance explained, first 2688 | 0.203 | 0.772 |
| Variance explained, all 12288 | 0.865 | 0.840 |
| CE increase when spliced in | 0.120 | 0.154 |
| Dead (1M window) | 0.016% | 0.024% |

Deviations from Bussmann et al.: per-token TopK instead of BatchTopK, and the mean over prefixes (as in the official trainer) rather than the paper's sum. Feature absorption was not measured.

## Example features (flat SAE)

| Feature | Name | Top activations |
|---|---|---|
| 4382 | Seattle (and the word "Washington") | "lived in **Seattle**", "attending **Tacoma** middle schools" |
| 1905 | Mobile devices | "trial for our **iPad**", "with your **mobile** device" |
| 11088 | Sufficiency, "enough to" | "large **enough** to handle", "**sufficient** experience" |
| 2286 | Hurt / harm | "wolves don't **hurt** humans", "**harmed** fish populations" |
| 7352 | End of a Wikipedia section heading | "See also [ edit **]**" |

**Steering:** adding feature 4382's decoder direction at strength 0.5 (latent units) to the layer-6 residual changes GPT-2's "I grew up in a city called New York City" to "…called Seattle", and "My favorite sports team is the NFL" to "…the Seahawks".

## Deviations from the paper

1. Layer 6 instead of layer 8.
2. 128-token contexts instead of 64, with position 0 dropped.
3. 20M training tokens instead of about 1e10.
4. Batch 4,096 instead of 131,072.
5. A 1M-token dead-latent window instead of 10M.
6. Dataset-level normalization (one mean vector and one scalar) instead of per-token normalization.
7. No weight EMA; fp32 on MPS.
8. Dataset is OpenWebText; the paper's is not stated.

## Citation

```bibtex
@article{gao2024scaling,
  title   = {Scaling and Evaluating Sparse Autoencoders},
  author  = {Gao, Leo and Dupr{\'e} la Tour, Tom and Tillman, Henk and Goh, Gabriel and Troll, Rajan and Radford, Alec and Sutskever, Ilya and Leike, Jan and Wu, Jeffrey},
  journal = {arXiv preprint arXiv:2406.04093},
  year    = {2024}
}
```

```bibtex
@article{bussmann2025matryoshka,
  title   = {Learning Multi-Level Features with Matryoshka Sparse Autoencoders},
  author  = {Bussmann, Bart and Nabeshima, Noa and Karvonen, Adam and Nanda, Neel},
  journal = {arXiv preprint arXiv:2503.17547},
  year    = {2025}
}
```
