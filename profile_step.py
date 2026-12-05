"""Time each phase of train.py's step on MPS: uv run python profile_step.py [d_sae]."""
import json
import sys
import time

import numpy as np
import torch

from sae import TopKSAE
from train import AUX_ALPHA, DATA, K_AUX, LAYER, get_batch

d_sae = int(sys.argv[1]) if len(sys.argv) > 1 else 12288
dev, B = "mps", 4096
meta = json.loads((DATA / f"acts_L{LAYER}.json").read_text())
acts = np.memmap(DATA / f"acts_L{LAYER}.bin", dtype=np.float16, mode="r", shape=(meta["n_tokens"], meta["d_model"]))
rng = np.random.default_rng(1)
sae = TopKSAE(768, d_sae, 32).to(dev)
sae.set_normalization(get_batch(acts, rng.choice(len(acts), 32768, replace=False), dev))
opt = torch.optim.Adam(sae.parameters(), lr=4e-4, eps=6.25e-10)
dead = torch.zeros(d_sae, dtype=torch.bool, device=dev)
dead[:200] = True  # AuxK active, as in most of a real run

T = {}
def tick(name, t):
    torch.mps.synchronize()
    now = time.perf_counter()
    T.setdefault(name, []).append(now - t)
    return now

def step(x):
    t = time.perf_counter()
    mse, recons, z, pre = sae.matryoshka_loss(x); t = tick("encode+topk+decode+mse", t)
    aux = sae.auxk_loss(x, recons[-1], pre, dead, K_AUX); t = tick("auxk", t)
    loss = 768 * mse + AUX_ALPHA * aux
    opt.zero_grad(); loss.backward(); t = tick("backward", t)
    sae.project_decoder_grad(); opt.step(); sae.normalize_decoder(); t = tick("project+adam+normalize", t)
    with torch.no_grad():
        fired = (z > 1e-3).any(0)
        sae.since_fired.copy_(torch.where(fired, 0.0, sae.since_fired + B))
    tick("dead tracking", t)

for name, pick in [("random rows (as train.py)", lambda: rng.choice(len(acts), B, replace=False)),
                   ("contiguous block", lambda: np.arange(s := rng.integers(len(acts) - B), s + B))]:
    for _ in range(25):
        t = time.perf_counter(); x = get_batch(acts, pick(), dev); t = tick(f"load: {name}", t)
        step(x)
for _ in range(25):  # GPU-only ceiling: same batch, no loading
    step(x)

print(f"d_sae={d_sae}  median ms over 50 steps (25 for loads):")
for k, v in T.items():
    print(f"  {k:32} {1000 * np.median(v[3:]):7.1f}")
