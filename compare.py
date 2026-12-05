"""Compare SAEs: match decoder directions across checkpoints, and see which latents fire on given words."""

import argparse
import json
from collections import defaultdict

import torch

from cache import run
from explore import act_chunks, truncated_gpt2
from sae import TopKSAE
from train import DATA, LAYER, fresh_contexts


def best_cos(a, b, chunk=2048):
    """For each unit column of a (d, n_a), the max cosine over the columns of b (d, n_b), and its index."""
    vals, idx = [], []
    for s in range(0, a.shape[1], chunk):
        v, i = (a[:, s : s + chunk].T @ b).max(1)
        vals.append(v)
        idx.append(i)
    return torch.cat(vals), torch.cat(idx)


def match(a):
    A, B = (TopKSAE.load(p).W_dec.detach() for p in (a.a, a.b))
    A, B = A / A.norm(dim=0), B / B.norm(dim=0)
    for name, (x, y) in {f"{a.a} -> {a.b}": (A, B), f"{a.b} -> {a.a}": (B, A)}.items():
        v, _ = best_cos(x, y)
        cuts = "  ".join(f">{t}: {(v > t).float().mean():.1%}" for t in (0.9, 0.7, 0.5))
        print(f"{name}  median best cos {v.median():.3f}  {cuts}")
        groups = TopKSAE.load(a.a if x is A else a.b).config.get("groups")
        for lo, hi in zip([0, *(groups or [])], groups or []):
            print(f"   latents {lo:>5}-{hi:<5}  median {v[lo:hi].median():.3f}  >0.7: {(v[lo:hi] > 0.7).float().mean():.1%}")


def words(a):
    meta = json.loads((DATA / f"acts_L{LAYER}.json").read_text())
    tok, ctxs = fresh_contexts(meta, a.contexts)
    ids = {w: tok.encode(" " + w) for w in a.words}
    ids = {w: i[0] for w, i in ids.items() if len(i) == 1}  # single-token words only
    print("words:", ", ".join(ids), f"| contexts: {len(ctxs)}")
    model = truncated_gpt2("cpu")
    for path in a.ckpt:
        sae = TopKSAE.load(path).eval()
        hits = defaultdict(list)  # word -> [(z row, next token)]
        for s, z in act_chunks(model, ctxs, sae, "cpu"):
            for w, t in ids.items():
                c, p = (ctxs[s : s + len(z), 1:] == t).nonzero(as_tuple=True)  # rows exclude position 0
                for ci, pi in zip(c.tolist(), p.tolist()):
                    nxt = tok.decode(ctxs[s + ci, pi + 2]) if pi + 2 < ctxs.shape[1] else ""
                    hits[w].append((z[ci, pi], nxt))
        print(f"\n== {path}")
        for w, rows in hits.items():
            zs = torch.stack([r for r, _ in rows])
            mean, fires = zs.mean(0), (zs > 1e-3).float().mean(0)
            top = mean.topk(a.top).indices.tolist()
            print(f" {w!r} ({len(rows)} occurrences): " + ", ".join(f"L{i} {mean[i]:.2f} ({fires[i]:.0%})" for i in top))
            if a.show:
                print("    shown: " + ", ".join(f"L{i} {mean[i]:.2f} ({fires[i]:.0%})" for i in a.show))
        if a.split and a.split in hits:  # which latents fire on the word, grouped by the next token
            rows, by = hits[a.split], defaultdict(list)
            for z, nxt in rows:
                by[nxt.strip() or "?"].append(z)
            print(f" {a.split!r} by next token:")
            for nxt, zs in sorted(by.items(), key=lambda kv: -len(kv[1]))[:6]:
                m = torch.stack(zs).mean(0)
                print(f"   +{nxt!r:12} n={len(zs):<3} " + ", ".join(f"L{i} {m[i]:.2f}" for i in m.topk(4).indices.tolist()))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match")
    m.add_argument("a")
    m.add_argument("b")
    w = sub.add_parser("words")
    w.add_argument("--ckpt", nargs="+", required=True)
    w.add_argument("--words", nargs="+", required=True)
    w.add_argument("--split", help="word whose latents to group by the following token")
    w.add_argument("--contexts", type=int, default=4000)
    w.add_argument("--top", type=int, default=4)
    w.add_argument("--show", type=int, nargs="*", help="latent ids to always report (same ids for every ckpt)")
    a = p.parse_args()
    torch.set_grad_enabled(False)
    {"match": match, "words": words}[a.cmd](a)


if __name__ == "__main__":
    run(main)
