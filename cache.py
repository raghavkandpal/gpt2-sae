"""Cache GPT-2 small layer-6 residual activations to a fp16 memmap in data/."""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import GPT2Model, GPT2TokenizerFast

LAYER, D_MODEL, CTX = 6, 768, 128
OUT = Path("data")


def pack(docs, ctx, eos):
    """Concatenate token lists (eos after each doc) and yield ctx-length chunks."""
    buf = []
    for ids in docs:
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= ctx:
            yield buf[:ctx]
            buf = buf[ctx:]


def stream_texts():
    try:
        ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)
        name = "Skylion007/openwebtext"
        next(iter(ds))
    except (RuntimeError, OSError, ValueError) as e:  # script-loader refusal, network, auth
        print(f"openwebtext failed ({e!r}); falling back to fineweb sample-10BT")
        ds = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True)
        name = "HuggingFaceFW/fineweb:sample-10BT"
    return name, (row["text"] for row in ds)


def run(main):
    """Run a script's main(), then exit without interpreter teardown.

    Abandoning the HF parquet stream mid-file (we only need the first N docs) leaves a pyarrow
    read task retrying a closed file; Arrow's thread pool then blocks process exit for many
    minutes (apache/arrow#45214, datasets only guards pyarrow<=24). Close/gc didn't help.
    """
    code = 0
    try:
        main()
    except SystemExit as e:  # argparse errors / --help
        code = e.code if isinstance(e.code, int) else 1
    except BaseException:  # noqa: BLE001 - any failure must still reach os._exit, or the hang returns
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=10_000_000)
    p.add_argument("--batch", type=int, default=32, help="contexts per forward pass")
    args = p.parse_args()
    n = args.tokens
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.model_max_length = 10**9  # we chunk ourselves; silence the length warning
    model = GPT2Model.from_pretrained("gpt2").to(device).eval()
    # Only blocks 0..5 are needed. With ln_f removed, the last hidden state of the
    # truncated model equals hidden_states[6] of the full model; halves compute.
    model.h = model.h[:LAYER]
    model.ln_f = torch.nn.Identity()

    dataset, texts = stream_texts()
    docs = (tok(t)["input_ids"] for t in texts)
    contexts = pack(docs, CTX, tok.eos_token_id)

    OUT.mkdir(exist_ok=True)
    acts = np.memmap(OUT / f"acts_L{LAYER}.bin", dtype=np.float16, mode="w+", shape=(n, D_MODEL))
    written, step, t0 = 0, 0, time.time()
    pos0_norms, rest_norms = [], []
    with torch.no_grad():
        while written < n:
            batch = [c for _, c in zip(range(args.batch), contexts)]
            if not batch:
                raise RuntimeError(f"dataset exhausted after {written} tokens")
            h = model(torch.tensor(batch, device=device)).last_hidden_state
            if len(pos0_norms) < 20:  # sanity sample from the first batches
                pos0_norms.append(h[:, 0].norm(dim=-1).mean().item())
                rest_norms.append(h[:, 1:].norm(dim=-1).mean().item())
            rows = h[:, 1:].reshape(-1, D_MODEL)[: n - written]  # drop position 0
            acts[written : written + len(rows)] = rows.half().cpu().numpy()
            written += len(rows)
            step += 1
            if step % 50 == 0 or written == n:
                rate = written / (time.time() - t0)
                eta = (n - written) / rate
                print(f"{written:>11,}/{n:,} tokens  {rate:,.0f} tok/s  ETA {eta / 60:.1f} min")
    acts.flush()

    meta = {"model": "gpt2", "layer": LAYER, "d_model": D_MODEL, "ctx": CTX,
            "n_tokens": n, "dataset": dataset}
    (OUT / f"acts_L{LAYER}.json").write_text(json.dumps(meta, indent=2))

    elapsed = time.time() - t0
    sample = np.asarray(acts[np.random.default_rng(0).choice(n, min(n, 10_000), replace=False)])
    print(f"done: {n:,} tokens in {elapsed:.1f}s ({n / elapsed:,.0f} tok/s)")
    print(f"mean norm of cached rows (sample): {np.linalg.norm(sample.astype(np.float32), axis=1).mean():.1f}")
    print(f"mean norm position 0 (dropped): {np.mean(pos0_norms):.1f}  vs positions 1+: {np.mean(rest_norms):.1f}")


if __name__ == "__main__":
    run(main)
