# "Every Component Is a Lookup" (arXiv 2605.23393): fit check for gpt2-sae

Checked 2026-12-05. Sources: arXiv abs https://arxiv.org/abs/2605.23393, HTML https://arxiv.org/html/2605.23393v3 (read through Appendix J; the page text I got ended mid-Appendix G in the first pass, then the offset-100000 pass covered H-J), repo https://github.com/Fun-Cry/unpacklm (cloned at b75f92e, 2026-05-25, read statically). I did NOT run the code (see section 4). The PDF was not read directly; the HTML was.
Note: title is "Every Component Is a Lookup: One Linear Graph for Interaction, Composition and Attribution". Authors are Po-Kai Chen, Aske Plaat, Niki van Stein (abs page). v1 22 May 2026, v2 19 Jul 2026, v3 24 Sep 2026.

## 1. Method (Unpack)
- "Lookup": every attention head and MLP is one template, Sublayer(X) = phi(S) U (Eq. 3, Sec 3.1, Table 1). Attention: phi = softmax, S = QK^T/sqrt(d_head), U = X W_V, entries = source positions. MLP: phi = ReLU/GELU, S = X W_up, U = W_down, entries = neurons (keys = up-proj columns, values = down-proj rows). Follows Geva et al. 2021.
- Second assumption: components write additively into the residual stream (Eqs. 1-2).
- What is attributed to what: credit for one target logit (projection of each residual component on a centred unembedding direction, Eq. 4) flows backward. Stage 1 splits a component's credit among its entries (positions / neurons). Stage 2 splits each entry's credit among the upstream components that built it: MLP = 1 branch (pre-activation); head = K, Q, V branches, weight 1/3 each (Eq. 10). Recurses to embeddings. (Sec 3.2-3.3, App A.)
- Outputs (Sec 3.3): (a) component interaction scores (std of QK row for heads, Eq. 6; L2 of pre-activation contribution for MLPs, Eq. 7), (b) named paths with K/Q/V labels, pruned at tau = 1e-3, (c) per-input-token credit.
- Why no gradients/training: softmax weights, activation values and LayerNorm scales are frozen at their forward-pass values, so the model is a linear graph and credit is a backward walk on one forward pass. Abstract/Sec 1 say no patching, no gradients, no training. Bias terms dropped (App B). LayerNorm treated marginally (full-stream std held constant, Sec 5), so the decomposition is approximate. SafeDenom floor beta = 0.8 (Eq. 8; beta = 0 drops faithfulness to chance, 53%, App I Table 13).
- Caveat: the first-pass HTML summary came from a fetch tool that paraphrases. Equation numbers above are from that summary; re-check against the PDF before citing in a write-up. UNVERIFIED against the PDF.

## 2. Models, tasks, results
- Pythia-deduped step 143000: 160M, 410M, 1.4B, 2.8B, 6.9B (Sec 4.1, App C). GPT-2 small: IOI composition (Sec 4.2), token attribution (Sec 4.3), greater-than (App F). Data: The Pile (1,000 sentences for scores, 200 held out for ablation); 300 Pile sentences for token attribution; IOI 100 prompts + ABC controls; greater-than 768 two-token years (Hanna et al. 2023).
- Interaction scores vs knockout: within-layer Spearman 0.86-0.96 (MLP) and 0.72-0.86 (attention) (Sec 4.1, Fig 2, Table 5). Pythia-6.9B, 156 knockouts: 0.86 attn, 0.90 MLP.
- Composition: matches the IOI circuit of Wang et al. 2023 (Table 2); e.g. S-Inhibition heads rank 1 on the Q side of Name Movers, rank 10 on the K side. Greater-than: all 4 Hanna et al. claims in top 4 once layer-0 writers excluded (App F, Table 9).
- Token attribution, input-flipping faithfulness, 300 sentences (Sec 4.3, Table 3): Unpack dA +0.085, 100% f; AttnLRP +0.066 / 99; CP-LRP +0.049 / 91; IFR +0.084 / 99; Random -0.001 / 49. So it ties IFR and beats LRP variants; it is not a large win.
- Other: contribution is not causal effect; task-relevant components at layers 2-6 lose roughly 30-70 points of coverage when the task is removed, layer-0 barely moves (Sec 4.2, Fig 3, App E).
- Limitations stated (Sec 5): pre-norm models only (GPT-2, Pythia), path enumeration is combinatorial in depth, may miss low-magnitude routes.

## 3. Code
- Repo https://github.com/Fun-Cry/unpacklm, 15 commits, last 2026-05-25, 4 stars (GitHub page + git log). Package name `unpacklm`, import `unpack`.
- License is inconsistent: LICENSE.md is Apache-2.0, but pyproject.toml says `license = {text = "MIT"}` and an MIT classifier. UNVERIFIED which is intended; ask the authors or treat as Apache-2.0 (the file), low stakes for private use.
- Framework: raw Hugging Face `transformers` (`GPT2LMHeadModel`, forward hooks via a `ModelAdapter`), not TransformerLens (grep for transformer_lens/nnsight: none). Deps: torch>=2.0, numpy, transformers>=4.36, tqdm (pyproject.toml). `load_model` forces `attn_implementation="eager"`, float32.
- GPT-2 is supported natively: `src/unpack/models/gpt2.py` (GPT2Adapter), plus `gpt_neox.py` for Pythia. README: "GPT-2 (all sizes)". No porting needed. Our project already uses HF GPT-2, so the same `GPT2LMHeadModel` can be passed in via `Tracer(model=..., tokenizer=...)`.
- Device: `device="auto"` picks cuda else cpu (models/__init__.py), never mps. You can pass `device="mps"` or a preloaded model (README, tracer.py signature). Whether MPS works end to end is UNVERIFIED (see 4). Much of the backward recursion is numpy float64 on CPU (core/flow.py, prep.py `.cpu().numpy()`), so MPS only helps the forward/hook step.
- Repro: `experiments/`, `scripts/trace_flow.py`, `trace_single.py`, `tests/test_real_model.py` (GPT-2 small factual + IOI demo, `--device` flag), `unpack.validate(tracer)` runs 6 closure checks. README does not explain how to reproduce the paper tables (README read in full).

## 4. Feasibility on M1 16 GB
- Size: GPT-2 small and Pythia-160m/410m fit trivially in fp32 (124M params ~0.5 GB; 410M ~1.6 GB). Pythia-1.4B fp32 is ~5.6 GB, probably fits; 2.8B (~11 GB) and 6.9B (~28 GB) do not fit in fp32 on 16 GB. These are arithmetic from parameter counts, not measured.
- Memory beyond weights: prep stores per-layer attention and key-side score matrices, O(L^2 H n) (Sec 5); for a 12-layer GPT-2 and short prompts this is small. Streaming one source layer at a time keeps it linear in L (Sec 5).
- Runtime: the paper reports no hardware or wall-clock (HTML, searched). I attempted to install the package in a scratch venv and time `Tracer("gpt2").trace(...)` on cpu and mps, but the permission classifier denied running it, so I stopped. Runtime on M1 is UNVERIFIED. To verify: in a scratch venv run `python tests/test_real_model.py --device cpu` from the repo and time it (GPT-2 is already in ~/.cache/huggingface).

## 5. Connection to SAEs
- Neither the paper nor the repo mentions SAEs, transcoders, dictionaries or features (HTML pass-through searched; grep of repo for sae/autoencoder/transcoder/dictionary found nothing). Only related cite: Ameisen et al. 2025 "Circuit tracing", as the trained alternative the method avoids (Sec 2). So there is no official SAE support.
- Graph nodes are heads and MLP neurons/blocks, with the residual stream as a sum of component writes. A layer-6 SAE feature is a direction in the residual stream, not a component, so it is not a node.
- Possible composition (my inference, not in the paper, UNVERIFIED): (a) project each component's write into layer-6 residual onto a decoder column W_dec[:, i] and use that as the "root" credit instead of the unembedding direction, to ask which heads/MLPs (layers 0-5) wrote feature i. The repo's rerooting API roots at a component, not at an arbitrary direction, so this needs a code change in the root step (Eq. 4 analogue). (b) Direct logit attribution of a feature via W_dec[:, i] to unembedding is already ordinary (no paper needed), but only through layers 7-12 with LayerNorm frozen is the paper's linearization relevant. Validity of the frozen-LayerNorm approximation on SAE directions is unchecked.
- Steering demo: Unpack explains forward passes by component credit. It does not explain why adding alpha * W_dec[:, i] changes output; that is already handled by comparing generations. A rooted-at-logit trace on steered vs unsteered text might show which layer 7-12 components changed credit, but nothing in the paper tests that. UNVERIFIED and speculative.

## 6. Size of work to reproduce a headline result
- Cheapest: token attribution faithfulness (Table 3) or IOI path ranking on GPT-2 small (Table 2). Using the repo's own `tests/test_real_model.py` the IOI trace on GPT-2 small is a ~one-hour smoke check (run + read output), UNVERIFIED runtime. Matching Table 2 exactly needs 100 IOI prompts + ABC controls and the experiments/ scripts, plus reading ablation code: roughly 1-2 days (estimate). Table 3 needs AttnLRP/CP-LRP/IFR baselines, which are not in the repo as far as I saw; I did not check `experiments/` in depth. Reproducing Pythia knockout correlations (Table 5) on 160M: Pile subset + knockout loop, 1-2 days estimate, plus data download.
- Adding SAE-feature attribution (5a): new root-direction code, ~0.5-1 day estimate, plus validating that components' projections sum to the layer-6 feature pre-activation (not true for the SAE nonlinearity).

## Summary (10 lines)
1. Unpack is a gradient-free backward credit walk over a frozen-softmax/LN/activation linear graph of heads and MLPs (Sec 3, abstract).
2. It attributes target-logit credit to components, entries, paths (K/Q/V labelled) and input tokens; SAE features are not in scope.
3. Evidence: Spearman 0.72-0.96 vs knockouts on Pythia 160M-6.9B; token faithfulness ties IFR (+0.085 vs +0.084), beats AttnLRP (+0.066) (Table 3).
4. Code: Fun-Cry/unpacklm, HF transformers (not TransformerLens), native GPT-2 adapter, Apache-2.0 in LICENSE.md vs MIT in pyproject (inconsistent).
5. Repo is young (15 commits, last 2026-05-25, 4 stars), alpha status; no paper-table reproduction instructions.
6. M1 16 GB: GPT-2/Pythia-160m/410m/1.4B fit in fp32 (arithmetic); 2.8B/6.9B do not. Runtime UNVERIFIED (run was blocked).
7. MPS is not auto-selected; backward recursion runs in numpy on CPU, so expect CPU-bound speed.
8. No SAE connection in paper or repo. Attributing to SAE features would be our own extension (new root direction), unvalidated.
9. Fit verdict for THIS project: WEAK. It is a separate project that touches the same model; it does not serve milestones 3-6 and layer-6 SAE features are not nodes in its graph.
10. Main risks: scope creep into a second project; approximation (frozen LayerNorm, "contribution is not causal effect") undermining feature explanations; unverified runtime and MPS support; license ambiguity; equation numbers taken from a tool summary of the HTML, not the PDF.
