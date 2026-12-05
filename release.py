"""Export a training checkpoint to a Hugging Face-ready folder: sae.safetensors + config.json."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from cache import CTX, LAYER, run
from sae import TopKSAE


def export(ckpt, out):
    ck = torch.load(ckpt, map_location="cpu")
    sae = TopKSAE.load(ckpt)
    weights = {k: v.contiguous() for k, v in sae.state_dict().items() if k != "since_fired"}  # training state only
    out.mkdir(parents=True, exist_ok=True)
    save_file(weights, out / "sae.safetensors")
    config = {
        **sae.config,
        "model": "gpt2",
        "hook": f"hidden_states[{LAYER}] (output of transformer.h[{LAYER - 1}]), positions 1+",
        "context_length": CTX,
        "tokens_trained": ck.get("tokens_trained"),
        "normalization": "x_n = (x - mean) / scale with the stored buffers; decode returns raw space",
        "activation": "z = relu(topk(W_enc @ (x_n - b_pre) + b_enc, k)); x_hat_n = W_dec @ z + b_pre",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))

    # self-check: the exported files rebuild the same SAE
    back = TopKSAE(**sae.config)
    missing = back.load_state_dict(load_file(out / "sae.safetensors"), strict=False).missing_keys
    assert missing == ["since_fired"], missing
    x = torch.randn(8, sae.config["d_model"]) * sae.scale + sae.mean
    assert torch.allclose(back(x)[0], sae(x)[0])
    print(f"wrote {out}/sae.safetensors and config.json ({sum(v.numel() for v in weights.values()):,} params)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True, help="folder, e.g. release/topk")
    a = p.parse_args()
    export(a.ckpt, Path(a.out))


if __name__ == "__main__":
    run(main)
