"""TopK sparse autoencoder (Gao et al. 2024). Takes raw activations; normalization is in buffers."""

from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn


class TopKSAE(nn.Module):
    def __init__(self, d_model: int, d_sae: int, k: int, groups=None):
        super().__init__()
        if groups is not None:  # Matryoshka: cumulative prefix ends, last == d_sae
            groups = [int(g) for g in groups]
            if (
                not groups
                or groups[-1] != d_sae
                or groups[0] <= 0
                or any(a >= b for a, b in pairwise(groups))
            ):
                raise ValueError(
                    f"groups must be strictly increasing, positive, end at {d_sae}: {groups}"
                )
        self.config = {"d_model": d_model, "d_sae": d_sae, "k": k, "groups": groups}
        self.k = k
        enc = nn.Linear(d_model, d_sae)  # torch-default init, as in the official code
        self.W_enc = nn.Parameter(enc.weight.data.clone())  # (d_sae, d_model)
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(self.W_enc.data.T.clone())  # tied at init only: (d_model, d_sae)
        self.b_pre = nn.Parameter(torch.zeros(d_model))  # lives in normalized space
        self.register_buffer("mean", torch.zeros(d_model))
        self.register_buffer("scale", torch.ones(()))
        # training tokens since each latent last fired; train.py updates it, saved for dead counts
        self.register_buffer("since_fired", torch.zeros(d_sae))
        self.normalize_decoder()

    # --- normalization (dataset-level, not per token: see PAPER_NOTES 7.6b) ---
    @torch.no_grad()
    def set_normalization(self, sample: torch.Tensor):
        """Mean and scalar scale so that E||x - mean||^2 = 1 on the sample, then b_pre from it."""
        self.mean.copy_(sample.mean(0))
        self.scale.copy_((sample - self.mean).pow(2).sum(-1).mean().sqrt())
        self.init_b_pre(sample)

    @torch.no_grad()
    def init_b_pre(self, sample: torch.Tensor, iters: int = 50):
        """Geometric median (Weiszfeld) of the normalized sample (called by set_normalization)."""
        xn = self._norm(sample)
        m = xn.mean(0)
        for _ in range(iters):
            w = 1 / (xn - m).norm(dim=-1).clamp_min(1e-8)
            m = (xn * w[:, None]).sum(0) / w.sum()
        self.b_pre.copy_(m)

    def _norm(self, x):
        return (x - self.mean) / self.scale

    # --- model ---
    def _pre(self, xn):
        return (xn - self.b_pre) @ self.W_enc.T + self.b_enc

    def encode(self, x):
        return self._topk_relu(self._pre(self._norm(x)))

    def decode(self, z):
        return (z @ self.W_dec.T + self.b_pre) * self.scale + self.mean

    def prefix_decode(self, z, ends=None):
        """Raw-space reconstructions from latents [0, end) for each end: one matmul per chunk,
        accumulated, so the total cost is one full decode. Default ends: groups, else full."""
        ends = ends or self.config["groups"] or [self.config["d_sae"]]
        acc, lo, out = self.b_pre, 0, []
        for hi in ends:
            acc = acc + z[:, lo:hi] @ self.W_dec[:, lo:hi].T
            out.append(acc * self.scale + self.mean)
            lo = hi
        return out

    def matryoshka_loss(self, x):
        """Mean over prefixes of normalized-space MSE (== flat MSE when there is one group).
        Returns (loss, prefix recons [last is the full x_hat], z, pre)."""
        pre = self._pre(self._norm(x))
        z = self._topk_relu(pre)
        recons = self.prefix_decode(z)
        xn = self._norm(x)
        loss = sum(F.mse_loss(self._norm(r), xn) for r in recons) / len(recons)
        return loss, recons, z, pre

    def _topk_relu(self, pre):
        top = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, top.indices, top.values.relu())

    def forward_pre(self, x):
        """forward plus the pre-activations, for auxk_loss (avoids a second encoder pass)."""
        pre = self._pre(self._norm(x))
        z = self._topk_relu(pre)
        return self.decode(z), z, pre

    def forward(self, x):
        x_hat, z, _ = self.forward_pre(x)
        return x_hat, z

    # --- training helpers ---
    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))

    @torch.no_grad()
    def project_decoder_grad(self):
        """Remove the gradient component parallel to each (unit-norm) decoder column."""
        g = self.W_dec.grad
        g.sub_((g * self.W_dec).sum(0, keepdim=True) * self.W_dec)

    def auxk_loss(self, x, x_hat, pre, dead_mask, k_aux: int = 512):
        """AuxK: dead latents reconstruct the main residual. Zero if nothing is dead.

        x_hat, pre come from forward_pre(x). The residual is detached and the MSE is divided by
        the MSE of predicting the batch-mean residual.
        """
        n_dead = int(dead_mask.sum())
        if n_dead == 0:
            return x.new_zeros(())
        e = (self._norm(x) - self._norm(x_hat)).detach()
        a = pre.masked_fill(~dead_mask, float("-inf")).topk(min(k_aux, n_dead), dim=-1)
        z_aux = torch.zeros_like(pre).scatter(-1, a.indices, a.values.relu())
        # Paper: e_hat = W_dec z_aux. Official code adds b_pre, which also sends AuxK grad to b_pre.
        e_hat = z_aux @ self.W_dec.T
        denom = F.mse_loss(e, e.mean(0, keepdim=True).expand_as(e))
        return torch.nan_to_num(F.mse_loss(e_hat, e) / denom, nan=0.0)

    # --- io ---
    def save(self, path, **extra):
        """extra (e.g. dead_tokens, tokens_trained) sits beside, not inside, config/state_dict."""
        torch.save({"config": self.config, "state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device)
        m = cls(**ck["config"])
        sd = ck["state_dict"]
        if "since_fired" not in sd:  # older checkpoint: unknown, NaN so it can't read as 0% dead
            sd = {**sd, "since_fired": torch.full((ck["config"]["d_sae"],), float("nan"))}
        m.load_state_dict(sd)
        return m.to(device)
