# Matryoshka SAEs and Matryoshka transcoders: verification notes

Written 2026-12-05. Sources read this session: arXiv 2503.17547 (HTML v1), official code (`saprmarks/dictionary_learning`), `adamkarvonen/SAEBench`, SAEBench paper (arXiv 2503.09532, HTML), Chanin et al. (arXiv 2409.14507, HTML v5), the NeurIPS poster page, and the `qdng0/matryoshka-transcoders` repo. Project context: SPEC.md; PAPER_NOTES.md section 7; `sae.py`, `train.py`; `RESULTS.md`.
"UNVERIFIED" means I could not confirm it; the missing check is named.

## 0. Identity and provenance

- (a) "Learning Multi-Level Features with Matryoshka Sparse Autoencoders", Bussmann, Nabeshima, Karvonen, Nanda. arXiv 2503.17547, only v1 (21 Mar 2025), CC BY 4.0. https://arxiv.org/abs/2503.17547. The abs page lists no code link; the paper links code in App. B and App. C.1.
- (b) "Matryoshka Transcoders and Hierarchy Misalignment: When SAE Absorption Protection Does Not Transfer", Quoc Dat Ngo, Hung Nguyen. NeurIPS 2026 poster, Thu Dec 10 2026, Hall 1-4 #S501. https://neurips.cc/virtual/2026/poster/153497. The page gives only the abstract and the code link.
- **No arXiv version of (b) found.** Evidence: the poster page has no arXiv or OpenReview link; the GitHub README has only a BibTeX entry (`@inproceedings`, NeurIPS 2026, no eprint field); two web searches found no arXiv or OpenReview entry. Absence of evidence only. A different paper, arXiv 2511.10094 ("How does My Model Fail? ... Matryoshka Transcoders"), shares the name but is unrelated.
- Consequence for (b): the full text and its numbers are not accessible to me. Everything below on (b) comes from the abstract plus the public repo configs. All of its result numbers are UNVERIFIED (would need the PDF from the authors or the NeurIPS proceedings).

## 1. Exact Matryoshka loss (paper a)

- Setup (Sec. 3): nested sizes M = {m_1 < ... < m_n = m}; sub-SAE i reconstructs from the first m_i latents only: x_hat_i = W_dec[0:m_i]^T f[0:m_i] + b_dec (Eq. 4).
- Loss (Sec. 3.1, Eq. 5): sum over m in M of the squared L2 error of the prefix-m reconstruction, plus alpha * L_aux, with L_aux "the standard auxiliary loss" of Gao et al. Equal weight on every prefix. No other regularizer (Sec. 4.3).
- Sampled or fixed (Sec. 3, Sec. 4.3, App. G.4): both "random prefix" (M sampled per batch) and "fixed prefix" were tried. Gemma-2-2B runs use **fixed**, because they were slightly better on eval metrics. Random sampling used a truncated Pareto distribution in the toy model (Sec. 4.1) and gave similar or slightly worse results on 16k SAEs (App. G.4, Fig. 19).
- Prefix sizes for the main run (Sec. 4.3): D = 65536 with five nested sub-SAEs, M = {2048, 6144, 14336, 30720, 65536}. This is cumulative fractions 1/32, 3/32, 7/32, 15/32, 1 (App. G.3 gives the group fractions [1/32, 1/16, 1/8, 1/4, 1/2+1/32]). Applied to our d_sae = 12288 (my arithmetic, not the paper's): 384, 1152, 2688, 5760, 12288.
- Ablations (App. G): 3 groups [1/8, 1/4, 5/8] gives better loss recovered but worse absorption and SCR; 10 groups gives slightly better absorption but much worse loss recovered and autointerp; 5 is the chosen balance (G.3). Weighting the groups by size (G.1) restores CE but loses absorption and SCR gains. Stop-gradient between groups (G.2) is mixed. Not pursued.
- TopK or BatchTopK: Gemma runs use **BatchTopK** (Sec. 3.2, Eqs. 6-7; inference uses a calibrated threshold theta). The toy model uses ReLU (Sec. 4.1). Eq. 5 itself is activation-agnostic. The paper does **not** report a per-sample TopK Matryoshka. Whether ours (per-token TopK) behaves the same is UNVERIFIED (would need a run). The Ngo repo's "Matryoshka" also uses BatchTopK (`activation_type: "batchtopk"`, `batchtopk_mode: "global"` in its run config) and compares against flat TopK separately.
- Coefficients: AuxK alpha = 1/32 in the official trainer (`auxk_alpha=1/32`). The paper does not state alpha in the main text (UNVERIFIED in the paper itself; confirmed only in code). Optimizer (Sec. 4.3): Adam, lr 3e-4, batch 2048, 500M tokens of the Pile, layer 12 residual of Gemma-2-2B.
- Mechanism detail, from the code (App. B listing, and the trainer below): BatchTopK is applied **once** over the full dictionary. Each prefix reconstruction then just truncates that same sparse code. There is no per-prefix top-k, so a small prefix only gets the selected latents that fall inside it.

Official-trainer details (https://github.com/saprmarks/dictionary_learning/blob/main/dictionary_learning/trainers/matryoshka_batch_top_k.py, read at main on 2026-12-05; UNVERIFIED that it is byte-identical to the version used for the paper):
- `group_fractions` required; `group_weights` default 1/len(groups) each (so a **mean**, not the sum in Eq. 5). Per group: cumulative recon from b_dec, loss = `(x - x_reconstruct).pow(2).sum(-1).mean() * weight`.
- AuxK: alpha 1/32, `top_k_aux = activation_dim // 2` (comment: heuristic from B.1 of Gao), dead threshold 10M tokens, residual taken from the final (full) reconstruction, normalized by the batch-mean-residual error. Matches our `auxk_loss` structurally.
- lr auto: `2e-4 / sqrt(dict_size / 2**14)`. Adam (0.9, 0.999). Grad-norm clip 1.0, warmup 1000 steps, decoder unit-norm plus parallel-gradient removal, b_dec = geometric median at step 0.
- Listing 1 in App. B (illustrative) uses `.mean()` over all elements per prefix and sums them. The scale differs from the trainer by a constant. Only the ratio to AuxK matters.

## 2. Reported numbers, GPT-2 small or nearest (paper a)

- **No GPT-2 and no Pythia results are in the paper.** `grep` of the HTML finds Pythia only in App. A (baseline suite description). All reported results: toy model, a 4-layer TinyStories model (qualitative), and Gemma-2-2B layer 12 (Sec. 4.3).
- Figures are not machine-readable here. Numbers stated in text (Sec. 4.3), Gemma-2-2B layer 12, 65k width, 500M tokens:
  - Variance explained at L0 = 40: Matryoshka 70% vs BatchTopK 72% (Fig. 5 text). NMSE therefore about 0.30 vs 0.28.
  - Downstream CE: "comparable, especially at larger L0s". No number in the text (values would have to be read off Fig. 5; not done).
  - Absorption at L0 = 40: **0.05 vs 0.49** (Matryoshka vs BatchTopK) (Fig. 6 text). Which SAEBench absorption variant (full rate vs absorption fraction) this is: UNVERIFIED. The paper says "absorption rate"; the SAEBench absorption eval in March 2025 may have differed from today's two-score version.
  - Feature splitting at L0 = 40: about 1 latent per first letter vs about 3 for BatchTopK.
  - Sparse probing: best at low sparsity, better than BatchTopK at all L0. SCR and TPP: "significantly outperform" all baselines (Fig. 7, no numbers in text). Autointerp (gpt-4o-mini, 1000 latents): comparable to BatchTopK (Fig. 9). Mean max decoder cosine similarity lower (Fig. 8). Scaling 4k/16k/65k: improves or stays stable on almost all metrics (Fig. 10).
  - Cost: nested objectives add about 50% training time with 5 groups (Sec. 5).
- SAEBench paper (https://arxiv.org/abs/2503.09532) independently: "Matryoshka Batch TopK SAEs perform best on concept detection and feature disentanglement tasks, especially in the typical L0 range of 40-200 (5 of 8 metrics)", while ranking below TopK and BatchTopK on the sparsity-fidelity frontier at L0 < 100. Absorption "worsens with dictionary size for all architectures except Matryoshka".
- **Nearest-to-GPT-2 evidence and why it matters:** SAEBench trained Pythia-160M layer 8 suites (4k/16k/65k; Figs. 21-23, App. J, figures only, not read). Its text states that on Pythia-160M the supervised metrics (SCR, TPP, sparse probing, absorption) "show substantially different patterns" and the hierarchical-architecture SCR advantage "doesn't appear", which the authors attribute to weaker spelling and concept knowledge in small models. Whether Matryoshka SAEs were in the Pythia suite: UNVERIFIED (would need App. J figures).

## 3. Matryoshka transcoder paper (b)

- Claim (abstract): Matryoshka prefix training, which cuts absorption in SAEs, does not carry over to transcoders (MLP input to MLP output). On Gemma-2-2B transcoders at 16k width, Matryoshka models do form real prefix hierarchies but flat BatchTopK transcoders reconstruct the MLP output better, learn cleaner first-letter features, and have slightly lower full absorption. "Bridge controls" (removing the cross-space map) restore the Matryoshka advantage, so the failure is specific to predicting outputs from inputs. Explanation offered: "hierarchy misalignment", prefix losses reward directions predicting the output rather than broad parents in the source space. Adding a source-space term cuts full absorption 5-17x at layers where source and target letter geometry diverge, but Matryoshka still does not consistently beat flat.
- Models and setup (repo `config/config.json`, `config/runs/default2/training/matryoshka/6/config.json`, README, read 2026-12-05):
  - Gemma-2-2B (d 2304), layers 0, 6, 12, 18, 24, width 16384 (also 8k, 32k); Llama-3.1-8B cross-check, layers 8/16/24, width 32k.
  - 5 architectures: Matryoshka, TopK, BatchTopK, ReLU, JumpReLU. 500M tokens of `monology/pile-uncopyrighted`, 122,070 steps, batch 4096, seq_len 1024, Adam lr 7e-5, beta1 0, grad clip 1.0, seed 49 (extra seeds 50, 51).
  - Source hook `blocks.{L}.ln2.hook_normalized` (MLP input after LN2), target `blocks.{L}.hook_mlp_out`.
  - Matryoshka prefix groups [1024, 1024, 2048, 4096, 8192], i.e. cumulative 1024/2048/4096/8192/16384 (equal weights; `group_fractions` in the same JSON lists only 4 values and is inconsistent with `group_sizes`; treat `group_sizes` as authoritative, UNVERIFIED which is read by the code). Aux penalty 0.03125. Per-layer L0 targets 115/95/111/99/96. 24 GB GPU per run.
  - Interventions: skip residual, frozen output-SAE decoder, joint x+y prefix loss (`--joint-source-weight`).
- Metrics (README): first-letter absorption and k-sparse probing (two-hook SAEBench adaptation), y-FVU, eval L0, dead latents, AutoInterp (needs an OpenAI key), loss recovered, RAVEL, SCR; plus mechanism diagnostics (source vs target letter probes, group target covariance, skip decomposition).
- Reported numbers: none accessible. UNVERIFIED.
- Reproducible on GPT-2 small? Code path is plausible (TransformerLens hooks exist for GPT-2: `blocks.L.ln2.hook_normalized`, `blocks.L.hook_mlp_out`; set act_size 768), but nobody has done it and I did not run it. A faithful reproduction is **not** possible at our scale, for three reasons: the claim is about Gemma-2-2B at 500M tokens (50x our 10M cache); the absorption eval's own README says it is not recommended for LLMs under 1B parameters or SAEs under 16k latents (https://github.com/adamkarvonen/SAEBench/blob/main/sae_bench/evals/absorption/README.md; the eval also prints a warning unless "gemma" is in the model name); and SAEBench itself finds absorption/SCR patterns differ on Pythia-160M. At best a miniature, directionally-informative check.

## 4. Public code, license, framework

| Item | Location | License | Framework |
|---|---|---|---|
| Official Matryoshka BatchTopK trainer (the paper's link) | https://github.com/saprmarks/dictionary_learning (file above) | MIT (GitHub API, LICENSE file present) | PyTorch; CUDA default but takes `device` |
| Toy model (paper App. C.1) | https://github.com/noanabeshima/matryoshka-saes (`sae.py`, `toy_model.py`) | MIT | PyTorch |
| Eval | https://github.com/adamkarvonen/SAEBench | **No license file** (repo root listing; GitHub API `license: null`; the Ngo repo's THIRD_PARTY_NOTICES.md says the same) | PyTorch, TransformerLens, sae_lens |
| Transcoder paper code | https://github.com/qdng0/matryoshka-transcoders | MIT for own code; vendored SAEBench and Bussmann `matryoshka_sae` code carry upstream terms (no license) | Python 3.12, PyTorch 2.6, CUDA 12.4, TransformerLens, W&B on by default |
| Bussmann standalone | https://github.com/bartbussmann/matryoshka_sae | no license file per the Ngo repo's notices; I did not open it | PyTorch |

No Apple-MPS support is claimed by any of them. Not tested.

## 5. Feasibility on M1 16 GB (estimates, not measured unless noted)

Measured from RESULTS.md: caching 10M tokens took about 14 min (12:35 to 12:49), file 15.36 GB (`data/acts_L6.bin`, 10M x 768 x 2 bytes); full TopK training 3443 s (57 min) for 4878 steps; disk has about 504 GB free (`df`), so the "15 GB budget" in SPEC.md is a project choice, not a hardware limit.

- **Matryoshka SAE (residual hidden_states[6])**: reuses the existing cache. Matmul FLOPs are the same as flat TopK, since the five prefix chunks of the decoder tile the dictionary once. Extra work: five MSEs and their backward. The paper's own figure is about +50% training time for 5 groups on GPU (Sec. 5); my expectation on MPS is +10 to 40%, UNVERIFIED until benchmarked (`train.py --steps 100` timing). So about 65 to 80 min per run. Memory unchanged in practice (five extra (4096 x 768) tensors).
- **Transcoder**: the existing cache is the block-output residual, not MLP input/output, so a **new cache** is required with two arrays (x = MLP input after ln_2, y = MLP output). At 10M tokens, fp16: 2 x 15.36 = **30.72 GB**. That fits the 504 GB free disk but not the SPEC's 15 GB figure, and it is read via memmap with random batches, so page-cache pressure on 16 GB RAM would be about twice the current run (UNVERIFIED effect on throughput). Caching time: roughly 14 min or more per 10M tokens (needs one more block's MLP than the truncated-model trick used now; see cache.py line 75 comment); UNVERIFIED.
- **Cheaper token count (suggestion)**: 3M tokens gives 2 x 4.61 = **9.2 GB** (fits the old 15 GB budget), about 5 min to cache, and about 17 min per 2-epoch run if time scales linearly with tokens (our 10M x 2 epochs = 57 min). 2M tokens gives 6.1 GB. Below about 2M the SAE is badly under-trained (our own LR check: NMSE 0.23 to 0.38 after 400 steps, about 1.6M tokens; RESULTS.md), and the paper's own absorption README warns that under-trained SAEs give low absorption scores that do not mean the architecture solved absorption. A transcoder comparison needs two runs (flat and Matryoshka) at least.
- **Absorption eval**: see section 7. Cheap in compute; the larger risk is validity, not cost.

## 6. Reuse of `sae.py` and `train.py`

**Matryoshka TopK SAE: small change (about 15 to 30 lines plus a test).**
- `sae.py`: add `group_sizes` (cumulative edges) to `config`; no new parameters; `forward`, `encode`, `decode`, `auxk_loss`, normalization, `save`/`load` unchanged (old checkpoints still load if `group_sizes` defaults to a single group, which gives plain TopK as the special case).
- `train.py`: replace the single `mse = F.mse_loss(sae._norm(x_hat), sae._norm(x))` with a loop over edges accumulating `cum = b_pre; cum += z[:, lo:hi] @ W_dec[:, lo:hi].T` and averaging `F.mse_loss(cum, xn)`. The last `cum` equals the current full reconstruction. AuxK stays as is, computed from the full reconstruction (same as the official trainer). The `mse_scale` normalization stays valid because each prefix MSE is in the same normalized space.
- Per-token TopK stays (no BatchTopK needed); this is a deviation from the paper (BatchTopK), to be listed in the teardown. One consequence from the code design: a small prefix receives only the selected latents inside it, so some tokens may have no active latent in the 384-latent prefix and that prefix then reconstructs from b_pre alone. Official code has the same property.
- Prefix sizes to use: 384/1152/2688/5760/12288 (section 1). Weights equal.
- `explore.py` and CE eval are untouched.

**Transcoder: loss is the same, but it is a medium change (about 80 to 150 lines across 3 files; my estimate, UNVERIFIED).** The prefix loss is the same code with target y instead of x, but:
- Two normalizations: `mean`/`scale` for the input x and a separate pair for y, plus a decoder bias in y-space distinct from the encoder-side `b_pre`. `decode` must denormalize with y stats; `encode` normalizes x.
- `cache.py`: a new cache storing x (ln_2 output) and y (mlp output) of the chosen block, probably as two memmaps with identical row order; `train.py` loads both with the same index.
- `ce_eval` currently splices the block-output residual (`transformer.h[layer].register_forward_hook`); a transcoder splice must replace the MLP output inside the block (hook on `h[i].mlp`, feeding it the real MLP input). Note GPT-2 MLP input is already `ln_2(resid_mid)`, matching the Ngo hook choice.
- Our current layer-6 residual `hidden_states[6]` is the output of block index 5, so the matching transcoder would be block 5's MLP (or pick another block). The transcoder paper chose its layers on Gemma; for GPT-2 there is no precedent.
- Absorption for transcoders needs the two-hook probe logic of the Ngo repo (source-space probe, target-space decoder); this is new code beyond the SAE metric.

## 7. Absorption metric (Chanin et al., arXiv 2409.14507; SAEBench implementation)

Chanin first-letter task (HTML v5; exact section numbers not recorded): prompts of the form "{token} has the first letter: {Letter}" with ICL examples; a logistic-regression (LR) probe on residual activations at the token position predicts the first letter (26 probes); k-sparse probing (L1 coefficient 0.01, top-k latents by probe weight, k from 1 to 15) finds the SAE "main" latents, and a jump in F1 of at least tau = 0.03 from k-1 to k marks feature splitting. Original absorption rate: take tokens where the main latents do not fire but the LR probe is correct (false negatives, sampling up to 200 per letter), run integrated-gradients ablation; absorption if the top ablation latent has cosine similarity with the probe above 0.025 and exceeds the second latent by at least 1.0. Only applied up to about layer 17 of Gemma-2-2B because of the ablation (App. A.12, as referenced in the paper text).

SAEBench version (current main, `sae_bench/evals/absorption/feature_absorption_calculator.py`, `eval_config.py`): no ablation; it uses probe projections instead. Two scores: `mean_full_absorption_score` and `mean_absorption_fraction_score`. Defaults: ICL prompt "{word} has the first letter:" with `prompt_token_pos = -6`, 10 ICL examples, `f1_jump_threshold` 0.03, `max_k_value` 10, `min_GT_probe_f1` 0.6 (letter counted if probe F1 above it), `min_feats_for_eval` 20 (of 26 letters), probe cos threshold 0.025 (full) / 0.1 (fraction), projection proportion 0.4, up to 3 absorbing latents. Full absorption for a false-negative token: all main latents inactive (< 1e-8), top-projection latent has probe cosine at least 0.025, probe projection non-negative, and that latent supplies at least 40% of the probe projection. Vocabulary: GPT-2 tokens made of letters only, with an optional leading space (`vocab.get_alpha_tokens`). My count with that rule on the GPT-2 tokenizer: 46,893 of 50,257 tokens (the real pipeline may filter further).

Cost to implement for us (my estimate): about 150 to 250 lines in pure PyTorch, or an adapter to reuse SAEBench code.
1. Build the alpha vocabulary (done in 10 lines), train/test split.
2. Run each token through GPT-2 once inside a fixed ICL template and read `hidden_states[6]` at the word position (46.9k forward passes of about 100-token prompts; a few minutes on MPS, UNVERIFIED). Prompt token position must be recomputed for the GPT-2 tokenizer; `-6` is not portable.
3. Fit a 26-way LR probe; compute F1 per letter, keep letters with F1 above 0.6.
4. k-sparse probing on SAE activations (up to k = 10) to find main latents; then the calculator loop above on false-negative tokens.
- Adapter gotcha (my reading of our `sae.py` vs the calculator): SAEBench multiplies activations by `cos(W_dec_row, probe)` and compares to the raw-space probe projection. Our SAE normalizes dataset-level, so latent activations must be multiplied by `scale` (and `W_dec` taken in (d_sae, d_model) orientation) before that comparison. Not run.
- Validity risks: (i) SAEBench README says not recommended below 16k latents (ours 12288) or below 1B parameters (GPT-2 small is 124M); (ii) the metric needs at least 20 letters with probe F1 above 0.6, which should hold for single-token first-letter at layer 6 but I did not check; (iii) our SAE trains on 10M tokens, and the README says undertrained SAEs yield low absorption scores that are not evidence; (iv) per-token TopK Matryoshka versus the BatchTopK in the paper changes comparability. The metric would be a sanity comparison between our flat TopK and our Matryoshka TopK, not a replication of 0.05 vs 0.49.

## Summary (fit verdict)

1. Matryoshka SAE loss (Eq. 5): equal-weight sum of prefix MSEs plus AuxK (1/32), fixed 5 groups with cumulative 1/32, 3/32, 7/32, 15/32, 1 of the dictionary; paper uses BatchTopK on Gemma-2-2B layer 12 (65k, 500M tokens).
2. The paper reports nothing for GPT-2 or Pythia; Gemma numbers: absorption 0.05 vs 0.49 (L0 40), variance explained 70% vs 72%, about +50% train time.
3. The Matryoshka transcoder paper (NeurIPS 2026) reports that the benefit does not transfer on Gemma-2-2B; no arXiv version found; full results unavailable; only abstract plus repo configs verified.
4. Code: dictionary_learning (MIT, PyTorch); SAEBench has no license; transcoder repo MIT, CUDA 12.4, Gemma/Llama, W&B.
5. Matryoshka TopK SAE on our existing cache: about 15-30 lines, about 65-80 min run (estimate), no new data.
6. Transcoder: new two-array cache (30.7 GB at 10M tokens, about 9.2 GB at 3M), second normalization, MLP-level CE splice, about 80-150 lines.
7. Absorption eval is cheap to compute (about 46.9k tokens) but SAEBench says it is unsuitable below 16k latents and below 1B params; SAEBench found supervised metrics unreliable on Pythia-160M.
8. Fit: Matryoshka SAE on GPT-2 = **medium** (cheap, clean ablation vs our flat TopK, but absorption evidence will be weak and BatchTopK deviation). Matryoshka transcoder = **weak** (new cache and code, claim is about Gemma at 50x tokens, no paper full text).
9. Main risks: absorption metric invalid at this model/SAE size; undertrained 10M-token SAEs; per-token TopK vs the paper's BatchTopK; the transcoder result is a negative finding that a miniature run cannot confirm or refute.
10. Unverified: transcoder paper numbers, whether the official trainer matches the paper's run, MPS timing overheads, Matryoshka-on-Pythia SAEBench figures, and the Feature Hedging paper's claim (arXiv 2505.11756, seen only in a search snippet, not read).
