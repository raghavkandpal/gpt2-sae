"""Look inside the SAE: top-activating contexts per feature (HTML) and feature steering (SPEC 4)."""

import argparse
import html
import json
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2Model, GPT2TokenizerFast

from cache import run
from sae import TopKSAE
from train import DATA, FIRE_EPS, LAYER, fresh_contexts

ROWS = 127  # rows per context: position 0 is dropped, as in the cache
WINDOW = 8  # tokens of context each side of the max


def merge_topk(vals, idx, new_vals, new_idx, k):
    """Merge two (n_features, *) top-value/index tables, keeping the k largest per feature."""
    v, i = torch.cat([vals, new_vals], 1), torch.cat([idx, new_idx], 1)
    top = v.topk(min(k, v.shape[1]), dim=1)
    return top.values, i.gather(1, top.indices)


def chunk_topk(z, first_ctx, k):
    """Per feature, the top-k contexts of z (B, ROWS, d) by their best row. -> (vals, row ids),
    each (d, min(k, B)); id = context * ROWS + row. One slot per context, so no duplicates."""
    m, r = z.max(1)
    v, i = m.T.topk(min(k, z.shape[0]), dim=1)
    return v, (i + first_ctx) * ROWS + r.T.gather(1, i)


def render_html(features, header=""):
    """features: [{id, freq, examples: [{tokens: [str], acts: [float], hit: int}]}] -> page."""
    out = [
        "<!doctype html><meta charset=utf-8><title>SAE features</title>",
        "<style>body{font:14px sans-serif;margin:2em}.ex{font-family:monospace}.hit{outline:1px solid #000}</style>",
        f"<p>{html.escape(header)}</p>",
    ]
    for f in features:
        mx = max(max(e["acts"]) for e in f["examples"]) or 1.0
        out.append(f"<h3>Feature {int(f['id'])} (fires on {f['freq']:.3%} of tokens)</h3>")
        for e in f["examples"]:
            spans = []
            for j, (tok, a) in enumerate(zip(e["tokens"], e["acts"])):
                cls = ' class="hit"' if j == e["hit"] else ""
                bg = f"background:rgba(255,140,0,{max(0.0, a) / mx:.2f})"
                text = html.escape(tok).replace("\n", "&crarr;")
                spans.append(f'<span{cls} style="{bg}" title="{a:.3f}">{text}</span>')
            out.append(f'<div class="ex">{"".join(spans)}</div>')
    return "\n".join(out)


def act_chunks(model, ctxs, sae, device, bs=32):
    """Yield (first context index, z of shape (B, ROWS, d_sae)) from the cached layer's output."""
    with torch.no_grad():
        for s in range(0, len(ctxs), bs):
            h = model(ctxs[s : s + bs].to(device)).last_hidden_state[:, 1:]
            yield s, sae.encode(h.reshape(-1, h.shape[-1])).reshape(h.shape[0], ROWS, -1)


def truncated_gpt2(device):
    m = GPT2Model.from_pretrained("gpt2").to(device).eval()
    m.h, m.ln_f = m.h[:LAYER], torch.nn.Identity()  # last_hidden_state == hidden_states[6]
    return m


def top(a, device):
    meta = json.loads((DATA / f"acts_L{LAYER}.json").read_text())
    sae = TopKSAE.load(a.ckpt, device).eval()
    tok, ctxs = fresh_contexts(meta, a.contexts)
    model, d = truncated_gpt2(device), sae.config["d_sae"]
    vals = torch.full((d, a.examples), -1.0, device=device)
    idx = torch.full((d, a.examples), -1, dtype=torch.long, device=device)
    freq = torch.zeros(d, device=device)
    for s, z in act_chunks(model, ctxs, sae, device):  # pass 1: best row of the best contexts
        v, i = chunk_topk(z, s, a.examples)
        vals, idx = merge_topk(vals, idx, v, i, a.examples)
        freq += (z > FIRE_EPS).sum((0, 1))
    alive = freq.argsort(descending=True)
    alive = alive[freq[alive] > 0]
    if len(alive) > a.max_features:  # spread evenly over the frequency ranking, not just the top
        alive = alive[torch.linspace(0, len(alive) - 1, a.max_features).round().long()]
    order = alive.tolist()
    pending = {}  # context index -> [(feature slot, example slot, row in context)]
    feats = []
    for fi, f in enumerate(order):
        exs = []
        for r, v in zip(idx[f].tolist(), vals[f].tolist()):
            if v > 0:
                pending.setdefault(r // ROWS, []).append((fi, len(exs), r % ROWS))
                exs.append({"tokens": [], "acts": [], "hit": 0})
        feats.append({"id": f, "freq": freq[f].item() / (len(ctxs) * ROWS), "examples": exs})
    for s, z in act_chunks(model, ctxs, sae, device):  # pass 2: activations around each max
        for c in range(s, s + len(z)):
            for fi, ei, row in pending.get(c, []):
                lo, hi = max(0, row - WINDOW), min(ROWS, row + WINDOW + 1)
                e = feats[fi]["examples"][ei]
                e["acts"] = z[c - s, lo:hi, feats[fi]["id"]].tolist()
                e["tokens"] = [tok.decode([t]) for t in ctxs[c, lo + 1 : hi + 1].tolist()]
                e["hit"] = row - lo
    header = (
        f"{len(feats)} features, picked evenly across the firing-frequency ranking "
        f"(most frequent first) of {int((freq > 0).sum())} alive features; {len(ctxs)} contexts."
    )
    Path(a.out).write_text(render_html(feats, header))
    print(f"wrote {a.out}: {len(feats)} features, {len(pending)} contexts shown")


def steer(a, device):
    sae = TopKSAE.load(a.ckpt, device).eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    # decoder columns live in normalized space: raw-space direction = scale * column
    direction = (sae.W_dec[:, a.feature] * sae.scale).detach()
    on = {"alpha": 0.0}

    def hook(_, __, out):
        h = out[0] if isinstance(out, tuple) else out
        h = torch.cat([h[:, :1], h[:, 1:] + on["alpha"] * direction], 1)  # never position 0
        return (h, *out[1:]) if isinstance(out, tuple) else h

    model.transformer.h[LAYER - 1].register_forward_hook(hook)
    ids = tok(a.prompt, return_tensors="pt").input_ids.to(device)
    for name, alpha in (("baseline", 0.0), (f"alpha={a.alpha}", a.alpha)):
        on["alpha"] = alpha
        out = model.generate(  # no KV cache so the hook always sees the full sequence
            ids,
            max_new_tokens=a.tokens,
            do_sample=False,
            use_cache=False,
            pad_token_id=tok.eos_token_id,
        )
        print(f"--- {name} (feature {a.feature}) ---\n{tok.decode(out[0])}\n")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("top")
    t.add_argument("--ckpt", default="checkpoints/sae.pt")
    t.add_argument("--contexts", type=int, default=2000)
    t.add_argument("--examples", type=int, default=20)
    t.add_argument("--max-features", type=int, default=300)  # keeps the page browsable
    t.add_argument("--out", default="checkpoints/features.html")
    s = sub.add_parser("steer")
    s.add_argument("--ckpt", default="checkpoints/sae.pt")
    s.add_argument("--feature", type=int, required=True)
    s.add_argument(
        "--alpha",
        type=float,
        required=True,
        help="in latent-activation units: adds alpha * scale * W_dec[:, i] (scale = SAE input norm)",
    )
    s.add_argument("--prompt", required=True)
    s.add_argument("--tokens", type=int, default=40)
    a = p.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    {"top": top, "steer": steer}[a.cmd](a, device)


if __name__ == "__main__":
    run(main)
