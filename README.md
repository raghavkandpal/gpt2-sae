# gpt2-sae

Sparse autoencoders on GPT-2 small's layer-6 residual stream, trained on an M1 laptop (16 GB) with PyTorch + MPS. A small-scale reproduction of Gao et al. 2024, [*Scaling and Evaluating Sparse Autoencoders*](https://arxiv.org/abs/2406.04093), plus a Matryoshka variant ([Bussmann et al. 2025](https://arxiv.org/abs/2503.17547)).

**Weights:** [huggingface.co/square-diff/gpt2-small-l6-sae](https://huggingface.co/square-diff/gpt2-small-l6-sae)

## Results

12,288 latents, k=32, 20M training tokens of OpenWebText, about an hour per run.

| Held-out | TopK | Matryoshka TopK | Paper (TopK, approx.) |
|---|---|---|---|
| Variance explained | **0.865** | 0.840 | ~0.83 (layer 8, converged) |
| Variance explained, first 384 latents only | none | **0.570** | n/a |
| Dead latents | 0.016% | 0.024% | ~0.01% |
| CE increase when spliced in | **0.120** nats | 0.154 nats | ~0.073 (10x larger dictionary) |

**Scaling:** with 3,072, 6,144 and 12,288 latents, error falls as n^-0.22, close to the paper's -0.24 to -0.26.

**Features:** a city (Seattle), mobile devices, "enough to", hurt/harm, a Wikipedia formatting marker. **Steering:** adding the Seattle feature turns GPT-2's "I grew up in a city called New York City" into "…called Seattle".

- [TEARDOWN.md](TEARDOWN.md): what matched the paper, what didn't and why, all deviations
- [RESULTS.md](RESULTS.md): full metrics, the LR sweep, timings
- [FEATURES.md](FEATURES.md): the named features and the steering demo
- [PAPER_NOTES.md](PAPER_NOTES.md): the recipe as checked against the paper and its code
- [SPEC.md](SPEC.md): the plan and milestones

## Reproduce

```bash
uv sync
uv run python cache.py                      # 10M tokens of layer-6 activations, 15.4 GB in data/, ~14 min
uv run python train.py --lr 4e-4 --out checkpoints/full.pt                  # TopK, ~57 min
uv run python train.py --lr 4e-4 --groups 384,1152,2688,5760,12288 --out checkpoints/matryoshka.pt  # ~78 min
uv run python train.py --eval-only --out checkpoints/full.pt               # metrics table
uv run python explore.py top --ckpt checkpoints/full.pt --out checkpoints/features.html
uv run python explore.py steer --ckpt checkpoints/full.pt --feature 4382 --alpha 0.5 --prompt "I grew up in a city called"
uv run python release.py --ckpt checkpoints/full.pt --out release/topk     # safetensors + config.json
```

Start with `cache.py --tokens 100000` for a quick smoke run. Tests: `uv run pytest`.

| File | Does |
|---|---|
| `cache.py` | Streams OpenWebText, runs GPT-2's first 6 blocks, writes an fp16 memmap (position 0 dropped) |
| `sae.py` | `TopKSAE`: TopK encoder, unit-norm decoder, AuxK loss, optional Matryoshka prefix groups |
| `train.py` | Training loop, dead-latent tracking, held-out eval (NMSE, CE splice), JSONL log |
| `explore.py` | Top-activating-contexts HTML page; steering by adding a decoder direction |
| `release.py` | Exports a checkpoint for Hugging Face |
