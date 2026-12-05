# SASA (arXiv 2606.06333) verification

Dalili and Mahdavi, "Subspace-Aware Sparse Autoencoders for Effective Mechanistic Interpretability". arXiv abs page: https://arxiv.org/abs/2606.06333. v1 is dated 4 Jun 2026 and v2 6 Nov 2026. v2 is HTML at https://arxiv.org/html/2606.06333v2. The README names it a NeurIPS 2026 paper.

Sources read: v1 and v2 arXiv HTML (downloaded and grepped locally), the repo https://github.com/arshandalili/sasa at commit 7972bfa (6 Nov 2026), and the HF release https://huggingface.co/arshandalili/sasa-gpt2-layer7. I did not read the PDF. HTML section and table labels below are v2 unless marked v1. I ran small MPS timing tests on this machine (section 6). I did not run SASA training or any evaluation.

## 0. Version warning (matters for the headline)

v1 and v2 report different GPT-2 results. The 37.2% to 6.6% pair appears only in v1 (Table 2). v2 has no "37.2" and no "half the token budget" in the abstract or intro. For absorption, v2 compares GPT-2 only against TopK, BatchTopK and Matryoshka trained by the authors (Table 1, Table 5). The only absorption comparison against a published SAE in v2 is the Mistral one (Table 5). GPT-2 vs the published Bloom SAE survives in v2 only as reconstruction scores (Table 4).

## 1. Method (v2 Sec. 4, App. B)

- **Decoder subspaces.** The encoder is E in R^{m x d}, split into K blocks E_k in R^{r x d}, with m = K*r. The decoder is block-columned D = [D_1 ... D_K], D_k in R^{d x r}. The pre-activation p_k = E_k h (Sec. 4 "Model").
- **Code.** There is no ReLU and no per-coordinate sparsity. a_k = p_k if group k is selected, else 0. Codes are signed and linear (Sec. 4).
- **Top-s group gating.** Keep the s groups with the largest ||p_k||_2. No penalty is applied inside a group (Sec. 4).
- **Objective (Eq. 7).** min (1/n) sum_i ||h_i - D a(h_i)||^2 + lambda_dim * sum_k ||D_k E_k||_*. The nuclear norm acts on the d x d reconstruction map W_k = D_k E_k, whose rank is at most r. The paper cites the identity ||W||_* = min over factorizations of (||D||_F^2 + ||E||_F^2)/2 and says the penalty "can be evaluated in batch through the Gram trace identity" tr((W^T W)^{1/2}) (Sec. 4). No SVD is named.
- **Aux loss (App. B.2, Eq. 8).**
  - Dead coordinates are those inactive for every token over the previous 100 steps (GPT-2) or 1,000 steps (Mistral).
  - The top s_aux dead coordinates by pre-activation reconstruct the frozen residual with a squared error loss.
  - lambda_aux = 1, s_aux = 384 (GPT-2).
  - The paper calls it a "stabilization heuristic" (Sec. 4).
- **Total (Alg. 1, App. B.3).** MSE + lambda_aux * L_aux + lambda_dim * nuclear term. Alg. 1 first rescales the D columns to unit norm.
- **lambda_dim values.**
  - D.1 states lambda_dim = 0.5 for the GPT-2 absorption comparisons.
  - D.4.1 uses 0 to isolate the effect of group width.
  - D.4.2 uses 300 on synthetic data.
- **Group count and size, GPT-2 main.** K = 4096, r = 6, s = 20, so 24,576 columns and scalar l0 = 120 (Sec. 6, B.1). Other widths and ranks are swept in D.4.3 (Table 12), with r in {2, 4, 6, 8} at 12,288 columns.
- **Training setup (B.1).**
  - Adam (0.9, 0.999), no weight decay, lr 4e-4, token batch 4,096.
  - 1,000-step linear warm-up, then linear decay over the final fifth.
  - Inputs are layer-normalised and decoder columns are unit-norm.
- **Init: not stated in the paper.** I found only a generic reproducibility checklist mention. The code inherits the SAELens defaults. SAELens v6.25.0 `SAE.initialize_weights` uses Kaiming-uniform W_dec, W_enc = W_dec^T and zero b_dec (source: https://raw.githubusercontent.com/decoderesearch/SAELens/v6.25.0/sae_lens/saes/sae.py, read via the fetch tool). `sasa/model.py` adds b_enc = 0.

### Paper and code disagree on the nuclear norm (important)

- `configs/gpt2_l7.yaml`, method `sasa`, is the matched grid that includes `sasa_r6_l0120_w24576`. It sets `nuclear_coefficient: 0.0` with `nuclear_target: composition`. The Mistral config also sets 0.0.
- Paper D.1 says lambda_dim = 0.5 for these GPT-2 comparisons. The `SASAConfig` default is 0.5, but the YAML overrides it to 0.0 (`sasa/model.py`).
- Method `sasa_topk` (the "compared with Bloom" run, `sasa_topk_r6_l060_w12288`) uses `nuclear_coefficient: 100.0` and `nuclear_target: decoder`. That is ||D_k||_*, not the paper's ||D_k E_k||_*. It also uses lr 2e-4, 150M tokens, apply_b_dec_to_input true, and encoder-norm renorm.
- The HF `cfg.json` files hold only inference configs, so the trained coefficient cannot be read from them.
- Scale: the code applies `coefficient * norms.mean()` over groups, while Eq. 7 sums over K.
- UNVERIFIED: which coefficient produced the published numbers. Verifying needs a retrain, the authors, or training logs.
- Consequence: the gain over TopK in Table 1 may owe nothing to the nuclear norm. It may come only from group gating (D.4.3 and Table 12 suggest rank and width matter). The paper has no real-GPT-2 ablation of the regularizer. D.4.2 is synthetic only.

## 2. GPT-2 setup

| Item | Value | Source |
|---|---|---|
| Model | GPT-2 small, d = 768 | Sec. 6 |
| Layer and hook | `blocks.7.hook_resid_pre`, the input to block 7 (0-indexed), equal to HF `hidden_states[7]` | App. B.1, `configs/gpt2_l7.yaml` |
| Dictionary | 24,576 columns main; 12,288 and 49,152 in sweeps | Sec. 6, D.1, Table 7 |
| Sparsity | scalar l0 120 main; 30, 60 and 240 in sweeps. For SASA, l0 = r * s | D.1 |
| Tokens | 300M (matched runs); 150M for the SASA run against Bloom's SAE | B.1, Table 3 |
| Dataset | OpenWebText, ctx 128. The code uses `apollo-research/Skylion007-openwebtext-tokenizer-gpt2`, pre-tokenised | B.1, YAML |
| Hardware | one A100 80GB | B.1 |
| Seeds | 3, mean +/- std | Table 1 |

- Our layer is `hidden_states[6]`, so it is one block earlier than theirs.
- Our context length (128) matches theirs.

## 3. Headline numbers

**37.2% to 6.6% absorption**

- It is real as a v1 claim: v1 Table 2, mean fractional absorption on the first-letter benchmark, GPT-2, "Standard" 37.2% vs SASA 6.6%. Full absorption is 49.6% vs 4.7%.
- What it compares (v1 Table 1 and the v1 protocol text): the published Bloom ReLU/L1 GPT-2 SAE (24,576 wide, 300M tokens, l0 60) against SASA (12,288 wide, 150M tokens, l0 60). The pair is a different architecture, width, token budget and training recipe, so it is not a controlled comparison.
- The v1 matched-architecture table (v1 Table 3) shows mean absorption of TopK 0.114, BatchTopK 0.192 and TopK-SASA 0.046. Those are fractions, 4.6% vs 11.4%.
- v2 replaced the headline. The matched comparison at l0 = 120 gives SASA 11.3 +/- 0.9% vs TopK 21.7 +/- 3.0% and BatchTopK 25.3 +/- 2.3% (Table 1 and Table 5). Full absorption is 8.7% vs 22.8% and 21.4%.
- The v2 gains are not uniform (Table 5):
  - l0 = 60: SASA 10.7% vs BatchTopK 9.1% and TopK 11.6%. SASA is not best.
  - l0 = 240: SASA 21.5% vs TopK 23.1%.
- Table 12 (12,288 columns, six seeds): mean first-letter absorption is 14.9% at r = 6 and 7.7% at r = 2 for l0 = 30. This is closest to our setting.
- For comparison, Table 12 gives 15.9% at r = 6, l0 = 60, 12,288 columns, versus 10.7% in Table 5 at 24,576 columns. Width changes the absorption numbers noticeably.

**Reconstruction comparability**

- SASA reports CE score, KL score and explained variance via SAEBench (D.1). The CE score is normalised so zero ablation is 0% and the clean model is 100%.
  - Their GPT-2 values are 98.7% (SASA) vs 99.6% (TopK) at 24,576 columns and l0 120 (Table 1). Table 4 gives 97.1% for the l0 = 60 SASA vs 98.0% for Bloom.
  - Table 12 at 12,288 columns and l0 = 30: CE score 95.8% (r = 6) and 96.8% (r = 2).
- Our numbers are NMSE-based (0.135, variance explained 0.865) and the CE increase is 0.120 nats (RESULTS.md). Conversion: our CE fraction recovered is 1 - 0.120/8.402, about 98.6%. This follows from the zero-ablation CE in RESULTS.md and the CE score definition in D.1.
  - It is only loosely comparable: their layer is 7, their l0 is 30-120 vs our 32, the dictionary is 12,288 or 24,576, and whether SAEBench's CE score excludes position 0 as ours does is UNVERIFIED.
- Their "explained variance" is 98.8-99.1% for l0 = 60 (Table 4). Our 0.865 is not comparable. The definition is SAEBench's and I did not verify it, so it is UNVERIFIED whether it is relative to the mean or to zero. Likely it is relative to zero, which is higher for high-norm layer-normed activations.
- Their 300M-token runs are 15x our 20M trained tokens.

**"Half the token budget"**

- v1 abstract: "roughly half the token budget". The quantitative support is Table 3 of v2 and Table 1 of v1: SASA trained for 150M tokens (GPT-2) and 500M (Mistral), against 300M and 1B for the published SAEs.
- It is not a controlled sample-efficiency measurement: width, l0 and recipe also differ. The one-line claim is gone from the v2 abstract. The v2 theory part does not show a half-budget guarantee (Sec. 5 is sample-complexity bounds).

## 4. First-letter absorption benchmark (v2 App. D.2.1)

- Origin: Chanin et al. 2025, "A is for absorption" (cited as [10] in the paper), implemented in SAEBench (Karvonen et al., arXiv 2503.09532, cited as [22] in the paper). The SASA code uses the `sae_bench.evals.absorption` package from SAEBench, pinned to commit fbc649fd.
- Protocol, as the paper describes it:
  - Prompts: `{word} has the first letter:`, with up to ten in-context examples. Activations come from the word token.
  - For each letter, train k-sparse logistic probes for k = 1..10 on the SAE latents.
  - Retain a coordinate only if it improves F1 by more than 0.03. The selected set is the "main latents".
  - Project decoded latent outputs onto the unit-norm residual-stream probe direction.
  - Mean fractional absorption: up to 3 absorbing latents with decoder-probe cosine of at least 0.1 and a combined contribution of at least 40% of the probe projection.
  - Full absorption: all main activations are below 1e-8, and the top contributing latent explains at least 40% of the projection (cosine of at least 0.025).
  - Average over true positives, then over letters with probe F1 above 0.6.
- Cheap on GPT-2 small? Medium effort, and I did not run it.
  - Inputs are only GPT-2 forward passes on short prompts plus logistic probes. No LLM judge is needed.
  - A residual-stream probe is needed at our layer. The repo ships probes only for layer 7 (`data/absorption/probes/gpt2/layer_7`), so layer 6 needs retraining, likely cheap.
  - The repo script `eval/absorption.py` (475 lines) imports sae_bench, transformer_lens and sklearn, and depends on SAELens-style dictionary classes. For our `TopKSAE` it is simpler to use SAEBench's absorption eval directly with a thin wrapper exposing `encode`, `W_dec` and so on (UNVERIFIED, not tried).
  - Chanin's benchmark scores the latents' main activations individually, so for a ungrouped TopK SAE it works unchanged.
  - Adding `sae_bench` (pinned to SAELens 6.25) to our venv is a heavy dependency. The probe and scoring logic could be re-implemented in roughly 150-250 lines (my estimate).

## 5. Public code

- Yes. https://github.com/arshandalili/sasa, MIT licence (LICENSE file, copyright 2026 Dalili and Mahdavi; HF card metadata also says mit).
- Framework: PyTorch plus SAELens 6.25.0, SAEBench (pinned commit), TransformerLens 2.16.1, torch 2.9.0 (`requirements.txt`). The model is `sasa/model.py` (213 lines), registered as architectures `topk_sasa` and `batchtopk_manifold_sae`.
- `train.py` sets `device="cuda" if torch.cuda.is_available() else "cpu"`, so it never selects MPS. Training uses the SAELens runner with an activation cache (300M tokens is about 0.9 TB, README).
- Pretrained GPT-2 layer-7 weights on HF include `sasa_r2_l030_w12288` and `sasa_r6_l030_w12288`, the closest to our width and sparsity (HF file list).

## 6. Feasibility on M1 16 GB at our scale

SVDs per step: none. The paper does not describe how the nuclear norm is computed (no SVD, wall-clock or overhead statement; grep of v2 for "SVD", "overhead", "wall-clock" returns nothing).

The repo (`sasa/model.py`):
- "decoder" target: `torch.linalg.eigvalsh` of the r x r Gram D_k D_k^T, batched over K groups.
- "composition" target: float64 `torch.linalg.eigh` on r x r matrices, three times per step (matrix square roots and polar factor), with a custom gradient formulation.
- Both only decompose r x r matrices, never d x d. For r = 2 or 6 these are tiny.

My MPS measurements (this machine, project `.venv`, torch reported as 2.15.0):
- `eigh`, `eigvalsh`, `svdvals` and `cholesky` of batched r x r float32 matrices all run on MPS, with no error. Whether they run natively on the GPU or internally on the CPU is UNVERIFIED (no fallback warning appeared).
- Forward plus backward of the decoder-target nuclear loss:

| Shape | ms per step |
|---|---|
| r = 2, K = 6144 | 22.8 |
| r = 6, K = 2048 | 35.9 |
| r = 1, K = 12288 | 46.6 |

- Composition target without float64 (my own Cholesky plus eigvalsh formulation, r = 2, K = 6144): 62 ms per step. Max relative error against CPU `svdvals(D^T E)` on 50 groups was 9.5e-6, so the formula is right. This is my code, not the repo's.
- Float64 does not exist on MPS ("MPS framework doesn't support float64"). The repo's composition loss calls `.double()`, so it cannot run on MPS as written. Its CPU-double fallback is only on `LinAlgError`.
- Our baseline step is about 0.7 s (1.42 steps/s, RESULTS.md). The extra is 23-62 ms, about 3-9%, so training would take roughly 59-62 min instead of 57 (0.7 s x 4878 steps, plus 3-9%).
- Memory: parameters are the same (two d x d_sae matrices). Gating uses a (B, K) norm tensor, small. The nuclear term has (K, r, r) tensors, negligible.
- Gradient risk: `eigvalsh(...).clamp(min=0).sqrt()` has an infinite gradient if an eigenvalue hits 0, as when the columns within a group become collinear. The repo's `decoder_nuclear_norm` does exactly this. Not stress-tested (UNVERIFIED over a full run).

## 7. Reuse from our TopKSAE and train.py

Verdict: small change, no rewrite. Our cache (`data/acts_L6.bin`, ctx 128, fp16, position 0 dropped) stays as it is, but it is layer 6 where the paper is layer 7. That is a deviation to list, not a blocker.

What differs from `sae.py` and `train.py` (I read both):
1. **`sae.py`: a SASA class or flags.** About 40-60 lines.
   - View the pre-activation as (B, K, r) and take the top-s by `.norm(-1)`.
   - Drop the ReLU, since codes are signed.
   - Keep the geometric-median b_pre and the dataset-level normalisation. The paper uses per-token layer norm, a deviation that is already documented for us.
   - Unit-norm decoder columns work as they are. `project_decoder_grad` also applies.
2. **Dead tracking.** `since_fired` is per-latent. For groups, mark fired at group level, or per coordinate with abs value above eps. About 3 lines.
3. **AuxK.** The paper's aux loss uses the dead-coordinate mask and the top s_aux dead coordinates, lambda_aux = 1, window 100 steps. Our `auxk_loss` needs a dead mask over coordinates and no ReLU on the aux activations. About 5 lines. Our version also normalises by batch variance, which differs from theirs. They use a plain sum of squares, so loss-coefficient scaling must be redone.
4. **Nuclear term.** About 15 lines in `train.py` or a method on the SAE. The decoder-target form is a one-liner on `W_dec.T.view(K, r, d)`. The composition form needs the Cholesky or eigvalsh variant above. Add `--rank`, `--lambda-dim` and `--k` meaning scalar l0 = r*s.
5. **Tests and `explore.py`.** The `encode`/`decode` contract is unchanged. Feature browsing and steering need a group-level notion (activation = group norm; steering along a group subspace). That is more work and is out of scope for v1.
6. **Mapping to our size.** l0 = 32 scalar: r = 2 gives s = 16 and K = 6144; r = 4 gives s = 8 and K = 3072. r = 6 does not divide 32 (the paper uses l0 = 30, s = 5, K = 2048 at 12,288 columns, Table 12).

Estimated change: roughly 80-120 added lines across `sae.py` and `train.py`, plus a small test. The absorption evaluation (section 4) is a separate piece, roughly 150-250 lines or a SAEBench dependency.

## Verdict: fit = medium

Risks:
1. The headline (37.2 to 6.6) is v1 only, and compares against a different SAE (Bloom ReLU, 24,576 wide, 300M tokens). The v2 matched comparison is 11.3% vs 21.7-25.3% at l0 = 120, with no gain at l0 = 60.
2. The released config trains the main `sasa` models with `nuclear_coefficient: 0.0`, contradicting the paper's lambda_dim = 0.5. The nuclear norm may not be what produces the gain.
3. Reproduction scale: they use 300M tokens; we train on 20M (15x less). The absorption gain at l0 near 30-32 is also smaller and noisier (14.9% vs 7.7% for r = 6 and r = 2, Table 12).
4. Their repo has no MPS path (CUDA or CPU only) and its composition loss needs float64, so we would carry our own implementation.
5. The absorption benchmark needs a layer-6 probe and either a SAEBench dependency or a re-implementation.
6. Signed, ungated codes change interpretability tooling (top-activating contexts, steering), which is out of scope for v1.
