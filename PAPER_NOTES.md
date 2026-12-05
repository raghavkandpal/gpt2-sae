# Paper notes: Gao et al. 2024, "Scaling and evaluating sparse autoencoders"

Sources checked (2026-12-05):
- arXiv **2406.04093** (id confirmed; title matches). Only v1 exists (6 Jun 2024). Read from the arXiv LaTeX source (`arxiv.org/e-print/2406.04093`); section names below are the paper's.
- Official code: github.com/openai/sparse_autoencoder, commit `4965b94` (2024-06-30): `sparse_autoencoder/train.py`, `model.py`, `loss.py`, `kernels.py`, `paths.py`, `README.md`.

Where the paper and the code disagree, both are given. Numbers read off plots are marked "approx. (from Fig.)": they are my readings of log-scale axes, good to roughly ±10%.

---

## 1. TopK SAE architecture

**Paper** (Sec. 2.2 "Baseline: ReLU autoencoders", Eq. 1; Sec. 2.3 "TopK activation function", Eq. 2):

```
z     = TopK(W_enc (x - b_pre))          # Eq. 2 (no b_enc written)
x_hat = W_dec z + b_pre                  # decoder "unchanged" from Eq. 1
L     = ||x - x_hat||_2^2
```
W_enc is n x d, W_dec is d x n, b_pre is d. **b_pre (= our `b_dec`) is subtracted from the input before the encoder and added back after the decoder.** That is the same parameter in both places.

- **ReLU:** Sec. 2.3 footnote: "In our code, we also apply a ReLU to guarantee activations to be non-negative", and training curves are indistinguishable. In the code (`train.py` `FastAutoencoder.forward`), the ReLU is applied **after** the top-k: `latents = relu(topk(encoder(x - pre_bias) + latent_bias))`. The SPEC writes `topk(relu(...))`. Both give the same output: the kept values agree, and the two differ only in which zeros they keep.
- **b_enc:** left out of Eq. 2, but the code has `latent_bias` (initialised to zero) added before the top-k. Appendix "Training ablations" → "b_enc" (Fig. "b_enc does not strongly affect loss", gpt2sm 128k, k=32) says it does not change MSE at convergence, but "convergence is slightly slower without b_enc". **Keep b_enc.**
- **Tied init** (App. A.1 "Initialization"): encoder directions start parallel to the decoder directions ("so that the corresponding latent read/write directions are the same"). This happens **at init only. The weights are not tied during training.** Directions are "chosen uniformly randomly". Code: `self.decoder.weight.data = self.encoder.weight.data.T.clone()`, so the decoder starts as the transpose of a torch-default (Kaiming-uniform) `nn.Linear` encoder, followed by `unit_norm_decoder_`. Sec. 2.4 and App. "Dead latent prevention" say tied init is one of the two main ways they prevent dead latents.
- **Encoder magnitude at init** (App. A.1): for TopK they scale the encoder so that reconstructed vectors have the same norm as the inputs. The ablation (Fig. "Initialization ablation") found "no effect or a weak negative effect" when tied init is used. Code: `init_from_data_` divides `encoder.weight` by the mean reconstruction norm of 256 random unit vectors (+ b_pre). Code comment: "we couldn't find clear evidence that this is beneficial". **This step can be skipped.**
- **b_pre init** (App. A.1): geometric median of a sample of data. Code: `geom_median` on the first 32768 sample activations.
- **Decoder norm** (App. A.1; App. "Training ablations" → "Decoder normalization"): decoder columns (latent directions) are unit norm at init and "after each training step". For TopK this is optional, but it "still improves MSE". **Gradient projection** (App. A.3 "Optimizer"): "We project away gradient information parallel to the decoder vectors" (Bricken et al. 2023).
  Code order in `training_loop_`: `loss.backward()` → `unit_norm_decoder_` (normalise W_dec columns) → `unit_norm_decoder_grad_adjustment_` (grad -= (w·grad) w per column) → `opt.step()`. So in the code the renormalisation runs just before each step, not after it. The difference is minor: renormalising right after `opt.step()` is equivalent apart from the first and last step.

## 2. Input normalization

- **Paper** (Sec. 2.1 "Setup", Inputs): "We subtract the mean over the d_model dimension and normalize all inputs to unit norm, prior to passing to the autoencoder (or computing reconstruction errors)." This is done **per token** (a LayerNorm without learned weights), and the MSE is computed in the normalised space.
- App. B "Other training details": unless otherwise noted, they train on the residual activation "directly after the layernorm (with layernorm weights folded into the attention weights)". This makes "importance of input vectors uniform, rather than weighted by norm". The footnote says the main effect is that first-token positions are down-weighted.
- **Released code** (`model.py`): `normalize=True` for the TopK checkpoints. `LN(x)` = subtract the per-token mean, divide by the per-token std (eps 1e-5). `decode` reverses it with `* std + mu`. (Unit-norm scaling and std scaling differ only by a constant factor of sqrt(d).) `paths.py` v5 checkpoints: "Layer normed inputs: true".
- `train.py` itself does no normalisation ("dataloading is left as an exercise for the reader"), so in the code the normalisation must happen in the data loader.
- **Conflict with our contract:** `decode(z) -> x_hat` has no way to receive the per-token mu/std, so the paper's per-token normalisation cannot be reversed inside `decode` alone. See Sec. 7.

## 3. AuxK loss (dead latents)

- **Definition** (App. A.2 "Auxiliary loss"): e = x - x_hat (main reconstruction error), e_hat = W_dec z where z holds the **top-k_aux dead latents**. L_aux = ||e - e_hat||^2. Total loss = L + alpha * L_aux. When AuxK is NaN they set it to zero.
- **k_aux:** "typically k_aux = 512" (App. A.2). App. B.1 "TopK training details": "a power of two close to d_model/2 (e.g. 512 for GPT-2 small)". **The code default differs:** `Config.auxk = 256`.
- **alpha:** 1/32 (App. A.2, App. B.1). Code: `auxk_coef = 1/32`.
- **Dead threshold:** a latent is dead if it "has not activated" for "typically 10 million" tokens (App. A.2; Sec. 2.4 footnote, following Templeton et al. 2024). Code: `dead_toks_threshold = 10_000_000`, converted to steps as `10M // bs`. A latent counts as active in a step if any of its top-k values is `> 1e-3` (`stats_last_nonzero`).
- **Normalisation** (App. A.6 "Other details"): the AuxK MSE is normalised "per token, because the scale of the error changes throughout training". Code (`kernels.normalized_mse`, "only used for auxk") actually divides the MSE by the MSE of predicting the **batch mean** of e, i.e. normalisation per batch.
- **Code details** (`train.py`): the dead mask multiplies the pre-activations by 0 for live latents, then top-k_aux is taken and passed through ReLU. The target is `x - recons.detach() + pre_bias.detach()` and the prediction is `decode_sparse(auxk) = W_dec z_aux + pre_bias`, so b_pre cancels and effectively `e_hat = W_dec z_aux` with e detached. Gradients reach the encoder and the decoder columns of the dead latents.
- Cost: about +10% compute (App. A.2). Effect: Fig. "Methods that reduce the number of dead latents" (gpt2sm 2M, k=32). Without mitigation, about 95% of latents are dead. With AuxK + tied init, dead latents peak at about 28% around 2e9 tokens and fall to about 1% by about 8e10 tokens (approx. (from Fig.)).

## 4. Optimisation

From App. A.3–A.6 unless noted:
- **Adam**, beta1 = 0.9, beta2 = 0.999, **constant LR**. "We tried several learning rate decay schedules but did not find consistent improvements". **No warmup or decay** (Sec. 2.1 "Hyperparameters": "we do not consider learning rate warmup or decay unless otherwise noted").
- **eps = 6.25e-10** (A.3.1 "Adam epsilon"). Gradients are averaged over the batch, so the gradient RMS is tiny and the default eps breaks scale invariance. Code default matches.
- **Gradient projection** parallel to decoder vectors: yes (see Sec. 1).
- **Gradient clipping:** used only for GPT-4. "We did not use gradient clipping for the GPT-2 small runs" (A.3.2).
- **Batch size:** 131,072 tokens for most experiments (A.4). L(N) "does not depend strongly on batch size when optimization hyperparameters are set appropriately" (Fig. "With correct hyperparameter settings, different batch sizes converge to the same L(N) loss (gpt2small)"). Code default `bs = 131072`.
- **LR scaling:** the largest LR that converges scales as 1/sqrt(n). The optimal L(N) LR is about 4x smaller than the optimal L(C) LR (Sec. 3.1.2). GPT-2 optimal LR vs n, averaged across k: exponent -0.42 (Fig. "Token budget, MSE, and learning rate power laws", top row). For k=32 the plotted LRs are about 1e-3 (n=2048), 4e-4 (8192), 2e-4 (32768), 2e-4 (131072), 1e-4 (524288) (approx. (from Fig.)). These are for unit-normalised inputs at bs 131072. Code default `lr = 1e-4` (for n=32768).
- **MSE loss scaling** (A.6): a normalisation constant is computed once at the start, with no per-batch normalisation. Code: `mse_scale = 1 / mean((mean(x) - x)^2)` over the init sample, and `loss = mse_scale * mean((x_hat - x)^2)`. The main loss is therefore the NMSE relative to predicting the mean.
- **EMA** of weights, 0.999 with Adam-style bias correction, "in all experiments" (A.5). **The code default differs:** `ema_multiplier = None`.
- **Mixed precision:** the code uses `torch.cuda.amp` autocast + GradScaler. The paper text does not describe this.

## 5. GPT-2 small experiments

- **Layer:** layer 8 of 12 ("3/4 of the way") for GPT-2 small (Sec. 2.1). Sec. 4.4 ("Ablation sparsity") specifies "the post-MLP residual stream at layer 8". **UNVERIFIED:** whether "layer 8" is 0- or 1-indexed (that is, whether it is `hidden_states[8]` or `hidden_states[9]`). App. "Impact of different locations" covers a sweep over all 12 layers and locations (k=32, n=32768).
- **Context length:** 64 tokens for all experiments (Sec. 2.1).
- **d_sae (n):** the L(N) sweep uses n of about 2048, 8192, 32768, 131072 and 524288 (2^11..2^19, by 4x; read from the x-axis of Fig. "Token budget, MSE, and LR power laws"). The ablations use n = 128k (2^17) and 2M. The code comment says models up to 8M were trained on layer 8 resid_post_mlp. The released checkpoints (`paths.py` v5) are n = 2^15 and 2^17, TopK(32), for all 12 layers and 4 locations.
- **k:** 8, 16, 32, 64 and 128 in the scaling sweep (colour bar of the same figure). 256 and 512 appear in Sec. 4 metric grids and App. E.5 ("Solutions with dense latents"), where k ≥ 256 (especially 512) gives dense, less interpretable latents.
- **Tokens:** they train to convergence (L(N)). Tokens to convergence scale as about n^0.60 for GPT-2 (Sec. 3.1.2). Read from the figure: about 2–6e9 tokens at n=2048, about 1e10 at 8192, about 2e10 at 32768, about 4–5e10 at 131072, and about 6–10e10 at 524288 (approx. (from Fig.)). The ReLU/Gated/ProLU baselines (App. B.2) used 6–8 epochs of 6.4B tokens at bs 131072.
- **Dataset: UNVERIFIED.** The paper does not name the text dataset used for GPT-2 activations, and neither does the code.

## 6. Metrics for comparison at GPT-2 small scale

**Definitions**
- **Normalized MSE** (Sec. 2.1 "Evaluation"): MSE divided by "a baseline reconstruction error of always predicting the mean activations", computed in the normalised input space. So **variance explained = 1 - NMSE**. Note: the README example in the code computes `sum((x_hat-x)^2)/sum(x^2)` per token instead (relative to predicting zero, on raw activations). That is a different quantity, so do not mix the two.
- **Dead latent:** not activated in the last 10M tokens (Sec. 2.4 footnote).
- **Downstream loss** (Sec. 4.1): replace the residual stream with the SAE reconstruction during the forward pass. They report **delta cross-entropy** = CE(with reconstruction) - CE(clean model) ("difference to the perfect-autoencoder cross-entropy"), plus KL. They deliberately do **not** use zero-ablation "fraction of loss recovered" as the main metric, because zero-ablation loss is so high that it inflates scores. The only number they give for it is 98.2% for the 16M GPT-4 SAE. **UNVERIFIED:** units of delta CE (nats is likely), and whether position 0 is included in the CE average.

**Numbers** (all approx. (from Fig.) unless quoted)
- **NMSE at convergence, layer 8, k=32** (Fig. "Token budget, MSE, and LR power laws", top-middle panel): n=2048 about 0.25; 8192 about 0.18; 32768 about 0.14; 131072 about 0.105; 524288 about 0.08. Log-log interpolation at **n=12288 gives about 0.17 NMSE (about 83% variance explained)**, and that is *after* about 1e10 tokens. Other k at n=32768: k=8 about 0.22, k=16 about 0.17, k=64 about 0.11, k=128 about 0.08. NMSE vs n exponent: -0.24 averaged over k. The appendix text gives "approximately -0.26 we see on GPT-2-small activations" (App. "Irreducible loss").
- **Delta CE, n=131072, layer 8** (Fig. "For a fixed number of latents (n=2^17)… TopK", Sec. 4.1): TopK k=16 about 0.11, **k=32 about 0.073**, k=64 about 0.047, k=128 about 0.030. ReLU at L0 of about 40 gives about 0.15.
- **Delta CE vs NMSE at L0=128** (same figure group, panel b): TopK goes from about 0.065 at NMSE 0.06 to about 0.1 at NMSE 0.13 (log-log power law).
- **Dead fraction, TopK** (Fig. "Dead latent ratios for GPT-2", App. B.2; the caption gives no n, most likely the same n=2^17 benchmark sweep): at L0=32 about **1e-4**; L0=16 about 6e-2; L0=64 about 0.18 (outlier); L0=128 about 6e-5; L0 ≤ 4 gives ≥ 0.5. App. B.1: "using AuxK eliminates almost all dead latents by the end of training".

## 7. Recommended settings for our laptop run (d_sae=12288, k=32, ~10M tokens)

Paper-faithful choices:
- Architecture: `z = relu(topk(W_enc (x_n - b_pre) + b_enc, k))`, `x_hat_n = W_dec z + b_pre`. Keep b_enc (init 0). Tied init (W_dec = W_enc^T, then unit-norm the W_dec columns). Initialise b_pre to the geometric median of a sample (a few Weiszfeld iterations in torch, so no new dependency; the mean is an acceptable fallback). Skip the encoder-magnitude init (the paper's own ablation shows no gain).
- Unit-norm W_dec columns after every step, and project out the parallel gradient component before `opt.step()`.
- Loss: `mse_scale * mean((x_hat_n - x_n)^2)`, with `mse_scale = 1/mean((x_n - mean(x_n))^2)` fixed from a sample at start. Add AuxK with alpha = 1/32 and k_aux = 512 (paper text; the code uses 256), with the target error detached, normalised by its batch variance, and NaN set to 0.
- Adam(0.9, 0.999), eps = 6.25e-10, constant LR, no warmup or decay, no clipping.
- Report NMSE relative to the mean predictor (= 1 - variance explained), dead fraction, and delta CE vs the clean model (plus zero-ablation delta for the SPEC's comparison).

Deviations (to list in the teardown):
1. **Layer:** `hidden_states[6]` (after block index 5) vs paper layer 8. App. "Impact of different locations" reports that NMSE rises with depth until the last layers, so a mid layer is a reasonable but not directly comparable choice.
2. **Context 128** vs 64, and **position 0 dropped** (the paper keeps it and relies on per-token normalisation to down-weight it).
3. **Tokens: ~10M (×~2 epochs)** vs about 1e10 to convergence, roughly 1000x less. Expect NMSE well above the paper's about 0.17 at this n. **The SPEC target of >80% variance explained is about the paper's *converged* value for n=12288, so it may not be reached.**
4. **Batch 4096** vs 131072. The paper finds that L(N) is batch-insensitive when hyperparameters are tuned (App. A.4). LR for this batch size is UNVERIFIED: the paper's k=32 value is about 2–4e-4 at n of about 8k–32k with bs 131072 and unit-norm inputs. Start at about 2e-4 and do a short sweep (1e-4, 2e-4, 4e-4, 8e-4) on a tiny run.
5. **Dead threshold:** 10M tokens equals our whole dataset, so scale it down to about 1M tokens (as the SPEC says). AuxK then turns on much earlier relative to training than in the paper.
6. **Normalisation:** the paper normalises per token (subtract the mean over d_model, scale to unit norm) and has nothing learned or stored. Our contract's `decode(z)` cannot reverse a per-token scale. Options: (a) apply the per-token normalisation inside `forward` (keeping mu and norm locally for the output) and document that `decode` returns normalised-space vectors; or (b) use dataset-level buffers (a mean vector plus one scalar so that E||x - mean||^2 = 1), which makes `encode`/`decode` exact inverses in raw space. (b) fits the contract but is a deviation, because large-norm tokens get more weight. This decision belongs to whoever owns `sae.py`. **UNVERIFIED** which option is closer in practice.
7. **No EMA** (paper: 0.999 in all experiments; code default: off). **fp32 on MPS**, no autocast or GradScaler.
8. **Dataset:** OpenWebText (the paper's dataset is UNVERIFIED, so this cannot be confirmed as matching).
