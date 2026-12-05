"""Train a TopK SAE on cached GPT-2 layer-6 activations, then evaluate (SPEC sections 2-3)."""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from cache import CTX, pack, run, stream_texts
from sae import TopKSAE

DATA = Path("data")
LAYER = 6
AUX_ALPHA = 1 / 32
K_AUX = 512
# Deviation: the paper uses 10M tokens, which is our whole dataset; SPEC says ~1M.
DEAD_TOKENS = 1_000_000
FIRE_EPS = 1e-3  # official code: a latent fired if any top-k value > 1e-3


def paper_nmse(x, x_hat):
    """Paper-style NMSE: per token subtract the mean over d_model of x, scale to unit norm of x
    (same mu/norm applied to x_hat), then error / error of predicting the batch mean."""
    mu = x.mean(-1, keepdim=True)
    nrm = (x - mu).norm(dim=-1, keepdim=True)
    a, b = (x - mu) / nrm, (x_hat - mu) / nrm
    return ((b - a) ** 2).sum() / ((a - a.mean(0)) ** 2).sum()


def raw_nmse(x, x_hat):
    return ((x_hat - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()


def eval_ends(sae):
    """Prefix ends for the per-prefix NMSE: the SAE's groups, else the paper's fractions of d_sae."""
    if sae.config["groups"]:
        return sae.config["groups"]
    d = sae.config["d_sae"]
    return [max(1, d * f // 32) for f in (1, 3, 7, 15)] + [d]


def split_rows(n_rows, ctx_rows=CTX - 1, every=10, cap=8192):
    """Hold out whole contexts spread over the file (every `every`-th, thinned to fit `cap` rows).
    Returns (train_idx, val_idx); a trailing partial context stays in train."""
    n_ctx = n_rows // ctx_rows
    stride = max(every, math.ceil(n_ctx / max(1, cap // ctx_rows)))
    val_ctx = np.arange(stride - 1, n_ctx, stride)
    val_idx = (val_ctx[:, None] * ctx_rows + np.arange(ctx_rows)).ravel()
    mask = np.ones(n_rows, dtype=bool)
    mask[val_idx] = False
    return np.flatnonzero(mask), val_idx


def get_batch(acts, idx, device):
    return torch.from_numpy(acts[np.sort(idx)].astype(np.float32)).to(device)


def iter_batches(acts, train_idx, batch, rng, device, chunk_rows=2**20):
    """One epoch of shuffled batches. Reads train rows in contiguous chunks (1.6 GB at 2**20 rows),
    in random chunk order, shuffling within each chunk: random-row reads from a memmap bigger than
    RAM cost ~380 ms per batch, a chunk read is one sequential pass.
    shortcut: a batch mixes rows from one chunk (~8k contexts) only; interleave chunks if that shows."""
    starts = rng.permutation(np.arange(0, len(train_idx), chunk_rows))
    for s in starts:
        chunk = acts[train_idx[s : s + chunk_rows]]  # sorted indices: near-sequential read
        perm = rng.permutation(len(chunk))
        for i in range(0, len(perm) - batch + 1, batch):  # drops < batch rows per chunk
            yield torch.from_numpy(chunk[perm[i : i + batch]].astype(np.float32)).to(device)


@torch.no_grad()
def val_metrics(sae, acts, device, bs=4096):
    """NMSE (raw and paper-style), L0 and never-fired fraction over the held-out rows."""
    ends = eval_ends(sae)
    xs, xhs, l0, fired = (
        [],
        [[] for _ in ends],
        [],
        torch.zeros(sae.config["d_sae"], dtype=torch.bool, device=device),
    )
    for i in range(0, len(acts), bs):
        x = torch.from_numpy(acts[i : i + bs].astype(np.float32)).to(device)
        z = sae.encode(x)
        xs.append(x), l0.append((z > 0).sum(-1).float())
        fired |= (z > FIRE_EPS).any(0)
        for acc, r in zip(xhs, sae.prefix_decode(z, ends)):
            acc.append(r)
    x = torch.cat(xs)
    xhs = [torch.cat(a) for a in xhs]
    x_hat = xhs[-1]
    return {
        "prefix_ends": ends,
        "nmse_prefix": [raw_nmse(x, r).item() for r in xhs],
        "nmse_raw": raw_nmse(x, x_hat).item(),
        "nmse_paper": paper_nmse(x, x_hat).item(),
        "l0": torch.cat(l0).mean().item(),
        "heldout_never_fired": 1 - fired.float().mean().item(),
        "heldout_tokens": len(x),
    }


@torch.no_grad()
def ce_losses(model, ctxs, fns, layer_idx, device, bs=32):
    """Mean next-token CE per splice fn on layer_idx's output, positions >= 1 replaced by fn(h).
    Position 0 stays untouched and its own prediction (of token 1) is excluded from the loss."""
    mode = {"fn": None}

    def hook(_, __, out):
        if mode["fn"] is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        h = torch.cat([h[:, :1], mode["fn"](h[:, 1:])], 1)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    handle = model.transformer.h[layer_idx].register_forward_hook(hook)
    res = {}
    for name, fn in fns.items():
        mode["fn"], tot = fn, 0.0
        for i in range(0, len(ctxs), bs):
            ids = ctxs[i : i + bs].to(device)
            logits = model(ids).logits[:, 1:-1]
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 2:].reshape(-1))
            tot += ce.item() * len(ids)
        res[name] = tot / len(ctxs)
    handle.remove()
    return res


def fresh_contexts(meta, n_ctx):
    """n_ctx token contexts of CTX tokens from the cache's dataset, past the docs it may have used."""
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.model_max_length = 10**9
    name, texts = stream_texts()
    assert name == meta["dataset"], f"cache used {meta['dataset']}, streaming {name}"
    skip = meta["n_tokens"] // 300  # docs the cache may have used (>=300 tokens/doc is generous)
    docs = (tok(t)["input_ids"] for t in itertools.islice(texts, skip, None))
    return tok, torch.tensor(list(itertools.islice(pack(docs, CTX, tok.eos_token_id), n_ctx)))


@torch.no_grad()
def ce_eval(sae, device, meta, n_ctx=256, bs=32):
    """CE on fresh contexts: clean, SAE spliced after block 5, zero-ablated."""
    _, ctxs = fresh_contexts(meta, n_ctx)
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    fns = {
        "clean": None,
        "spliced": lambda h: sae(h.reshape(-1, h.shape[-1]))[0].reshape(h.shape),
        "zero": torch.zeros_like,
    }
    return ce_losses(model, ctxs, fns, LAYER - 1, device, bs)


def dead_fraction(sae, ck, default_cutoff):
    """Dead fraction from the saved training window, or None if unknown (old checkpoint, or fewer
    tokens trained than the cutoff so nothing could have been counted dead)."""
    cutoff = ck.get("dead_tokens", default_cutoff)
    if torch.isnan(sae.since_fired).any() or ck.get("tokens_trained", 0) < cutoff:
        return None, cutoff
    return (sae.since_fired >= cutoff).float().mean().item(), cutoff


def print_table(v, ce, dead_train, dead_tokens):
    inc_s, inc_z = ce["spliced"] - ce["clean"], ce["zero"] - ce["clean"]
    rows = [
        ("Variance explained (raw)", f"{1 - v['nmse_raw']:.3f}", "> 0.80"),
        ("Variance explained (paper-style NMSE)", f"{1 - v['nmse_paper']:.3f}", "> 0.80"),
        (
            f"Dead (no fire in last {dead_tokens:,} train tokens)",
            f"{dead_train:.3%}" if dead_train is not None else "n/a",
            "< 10%",
        ),
        (
            f"Never fired on {v['heldout_tokens']:,} held-out tokens",
            f"{v['heldout_never_fired']:.3%}",
            "",
        ),
        ("L0", f"{v['l0']:.1f}", "= k"),
        (
            "Raw NMSE at prefixes " + "/".join(map(str, v["prefix_ends"])),
            " / ".join(f"{n:.3f}" for n in v["nmse_prefix"]),
            "",
        ),
        (
            "CE clean / spliced / zero-ablated",
            f"{ce['clean']:.3f} / {ce['spliced']:.3f} / {ce['zero']:.3f}",
            "",
        ),
        (
            "CE increase spliced vs zero-ablation",
            f"{inc_s:.3f} vs {inc_z:.3f} ({inc_s / inc_z:.1%})",
            "small",
        ),
    ]
    for r in rows:
        print(f"{r[0]:<54}{r[1]:<32}{r[2]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d-sae", type=int, default=12288)
    p.add_argument("--groups", help="Matryoshka cumulative prefix ends, e.g. 384,1152,12288")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--steps", type=int, help="override epochs*rows/batch")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--dead-tokens", type=int, default=DEAD_TOKENS)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-contexts", type=int, default=256)
    p.add_argument(
        "--out", default="checkpoints/sae.pt", help="checkpoint FILE path (not a directory)"
    )
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    meta = json.loads((DATA / f"acts_L{LAYER}.json").read_text())
    acts = np.memmap(DATA / f"acts_L{LAYER}.bin", dtype=np.float16, mode="r").reshape(
        -1, meta["d_model"]
    )
    train_idx, val_idx = split_rows(len(acts))
    val = acts[val_idx]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if a.eval_only:
        sae = TopKSAE.load(out, device)
    else:
        sae = TopKSAE(
            meta["d_model"],
            a.d_sae,
            a.k,
            [int(g) for g in a.groups.split(",")] if a.groups else None,
        ).to(device)
        sample = get_batch(
            acts, rng.choice(train_idx, min(32768, len(train_idx)), replace=False), device
        )
        sae.set_normalization(sample)  # also sets b_pre
        xn = sae._norm(sample)
        mse_scale = 1 / ((xn - xn.mean(0)) ** 2).mean().item()  # fixed at start, as in the paper
        opt = torch.optim.Adam(sae.parameters(), lr=a.lr, betas=(0.9, 0.999), eps=6.25e-10)
        steps = a.steps or a.epochs * (len(train_idx) // a.batch)
        # one log per checkpoint, so runs never overwrite each other
        log_path = out.with_suffix(".jsonl")
        log_path.write_text("")
        print(f"device={device} rows={len(train_idx)} steps={steps} mse_scale={mse_scale:.1f}")
        t0, step = time.time(), 0
        while step < steps:
            for x in iter_batches(acts, train_idx, a.batch, rng, device):
                if step >= steps:
                    break
                mse, recons, z, pre = sae.matryoshka_loss(x)
                x_hat = recons[-1]
                dead = sae.since_fired >= a.dead_tokens
                aux = sae.auxk_loss(x, x_hat, pre, dead, K_AUX)
                loss = mse_scale * mse + AUX_ALPHA * aux
                opt.zero_grad()
                loss.backward()
                sae.project_decoder_grad()
                opt.step()
                sae.normalize_decoder()
                with torch.no_grad():
                    fired = (z > FIRE_EPS).any(0)
                    sae.since_fired.copy_(torch.where(fired, 0.0, sae.since_fired + a.batch))
                step += 1
                if step % a.log_every == 0 or step == steps:
                    with torch.no_grad():
                        rec = {
                            "step": step,
                            "tokens": step * a.batch,
                            "loss": loss.item(),
                            "mse": mse.item(),
                            "aux": aux.item(),
                            "nmse_raw": raw_nmse(x, x_hat).item(),
                            "nmse_paper": paper_nmse(x, x_hat).item(),
                            "nmse_prefix": [
                                raw_nmse(x, r).item() for r in sae.prefix_decode(z, eval_ends(sae))
                            ],
                            "l0": (z > 0).sum(-1).float().mean().item(),
                            "dead_frac": dead.float().mean().item(),
                            "steps_per_s": step / (time.time() - t0),
                        }
                    with log_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(
                        " ".join(
                            f"{k}=[{','.join(f'{u:.3f}' for u in v)}]"
                            if isinstance(v, list)
                            else f"{k}={v:.4g}"
                            for k, v in rec.items()
                        )
                    )
                if step % a.ckpt_every == 0:
                    sae.save(out, dead_tokens=a.dead_tokens, tokens_trained=step * a.batch)
        sae.save(out, dead_tokens=a.dead_tokens, tokens_trained=step * a.batch)
        print(f"trained {step} steps in {time.time() - t0:.1f}s")

    sae.eval()
    v = val_metrics(sae, val, device)
    ce = ce_eval(sae, device, meta, a.eval_contexts)
    dead_train, cutoff = dead_fraction(sae, torch.load(out, map_location="cpu"), a.dead_tokens)
    print_table(v, ce, dead_train, cutoff)


if __name__ == "__main__":
    run(main)
