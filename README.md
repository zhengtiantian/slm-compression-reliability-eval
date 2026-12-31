# Empirical Technical Note: Quantisation Drift, Knowledge Distillation Scaling, and Evaluation Reliability in Small Language Models

**Author:** Xiangyu Zheng  
**Date:** December 2026  
**Scope:** Structured multi-entity corporate news-text classification and retrieval benchmark (2018–2026)  
**Artefacts:** [PDF version](SLM_Compression_Reliability_Technical_Note.pdf) · Aggregated metrics in [`data/summary_metrics.json`](data/summary_metrics.json) · Plotting script in [`scripts/generate_figures.py`](scripts/generate_figures.py)

> **Framing note.** This is a preliminary empirical technical note documenting failure modes observed while compressing, distilling, and evaluating Small Language Models (SLMs, 0.6B–4B parameters) for local inference. It is **not** a peer-reviewed publication. Raw third-party news texts are withheld for copyright reasons.

---

## Background and Objective

This work audits a local, high-throughput **structured news-annotation and semantic retrieval pipeline** built to process **1.78M English corporate news articles (2018–2026)** on a single workstation (**MacBook Pro, Apple M5 Pro, 48 GB unified memory**). Each incoming article requires three sequential stages: (i) **binary entity-relevance filtering** to discard incidental mentions, (ii) **multi-field structured classification** (event type, sentiment, signal strength, thematic tags, and cross-entity spillover impacts), and (iii) **calibrated evaluation** for local retrieval-augmented search.

Running a frontier cloud API on all 1.78M historical records and daily streams is cost-prohibitive. Conversely, serving 9B–31B open models locally is too slow for full-corpus relabelling (e.g., `2.22` articles/s for local `Qwen3.5-9B`) and relies on 4-bit quantisation that silently alters decision boundaries; meanwhile, off-the-shelf 0.6B–4B models lack task accuracy. To resolve this tension, I implemented a **cloud-distillation to local-BF16** workflow—fine-tuning compact `0.6B–4B` students via BF16 LoRA on Google Colab (G4) and deploying them locally via Apple Silicon MLX—and conducted four controlled studies to diagnose the main reliability failure modes: quantisation and runtime drift, teacher label noise, long-tail class collapse, and uncalibrated local LLM judges.

---

## Summary of Findings

1. **4-bit quantisation and runtime differences cause severe output drift relative to BF16.** On identical inputs (`n=1,000`–`1,002`), local 4-bit `Qwen3.5-9B` served via LM Studio agrees with its own GPU BF16 weights on only **64.7–71.1%** of exact three-field labels (vs **93.0%** self-repeat); `Gemma-4-E4B` drops to **70.2–74.2%** (vs **98.2%** self-repeat). With LM Studio removed and both sides run one article at a time (`n=200` per split), 4-bit MLX and BF16 GPU outputs still agree on only **73.5–74.0%**. By contrast, merged BF16 LoRA students reproduce almost identically across CUDA (PyTorch) and Apple Silicon (MLX): **98.1–99.6%** exact agreement for single-task students and **96.6–97.7%** for the longer multi-task outputs. In a separate 30-input pilot, most predictions survived simulated 4-bit rounding while the token attributions behind them changed substantially (see 2.1).
2. **Teacher noise, not student capacity, was the primary bottleneck.** Replacing noisy local 4-bit teachers (`52.7%`–`56.5%` blind full-set estimate) with a calibrated closed-set teacher (`Gemini Decision 1`, `83.6%`) raised a distilled `Qwen3-1.7B` student from **54.8%** to **85.4%** blind accuracy (`+30.6` pp) and raised binary relevance accuracy from **80.8%** to **86.1%** (`n=496` blind gold).
3. **Scaling past 1.7B yields diminishing returns on structured classification.** Across `0.6B–4B` students trained on `96,816` teacher labels, `Qwen3-0.6B` achieves `81.1%` blind three-field / `83.7%` binary relevance (`30–32` articles/s) and `Qwen3.5-0.8B` reaches `79.5%` / `85.5%`. `Qwen3-1.7B` (`85.4%` blind three-field, `86.1%` relevance, `17.2–21` articles/s on Apple M5 Pro MLX) sits at the Pareto knee: it matches `Qwen3-4B` (`84.8%` blind, ~2× slower) and a `1.7B + Gemma-4-E2B` average ensemble (`84.8%`), with `Gemma-4-E2B` at `83.0%`. Only `240` articles were judged, so gaps of a few points between students are not conclusive (see 4.2).
4. **Multi-task compression still collapses on rare tail classes.** Extending `Qwen3-1.7B` to jointly predict 14 themes and up to 5 cross-entity impacts (`v3`) yields `0` parse failures and `0` length errors (`n=2,002`), but rare themes fail without intervention; targeted oversampling (`v3b`) lifts overall theme F1 from **70.3%** to **76.6%** (`ai_capex` `38% → 64%`), yet themes with `n ≤ 12` remain fragile (`0–29%` on `ai_policy`, `export_controls`, and `memory_cycle`).
5. **Evaluation rubrics must be calibrated before comparing systems.** Tightening an SLM-as-a-judge rubric raised `Cohen's κ` against `150` stratified reference pairs from **0.414** to **0.670** (linear-weighted **0.758**). Re-scoring `2,487` retrieval pairs under a second model (`Qwen3.8-27B`, strict `g=2 κ=0.853`) left the conclusions unchanged: dense and hybrid retrieval tie, and both beat sparse.

---

## 1. Task Setup and Training Protocol

All experiments operate on a large-scale corpus of English corporate news texts (2018–2026) formatted as compact prompts with no long system instructions so that structured task behaviour is learned inside the weights:

- **Three-field classification (`label`):** Given `symbol (name)`, title, and the first 500 characters of body text, emit `{event_type}|{sentiment}|{signal_strength}`, where `event_type ∈ {earnings, MA, regulation, product, competition, macro, other}`, `sentiment ∈ [-1.0, +1.0]` (0.1 grid; bucketed into 5 bins at `-0.5, -0.15, +0.15, +0.5` for exact agreement), and `signal_strength ∈ {low, medium, high}`.
- **Binary relevance (`relevance`):** Given `Company`, title, and first 600 body characters, emit `YES` or `NO` indicating whether the article materially concerns the named entity.
- **Multi-task structured extension (`v3`):** Adds a `leadership` event class, multi-label tagging across 14 thematic categories, and ordinal spillover scores `{-2, -1, 0, +1, +2}` for up to 5 referenced or peer entities in a single output string (`max_tokens=64`).

**Illustrative input → output example (synthetic).** All three tasks use compact, instruction-free prompts so schema and classification behaviour are learned inside the weights:

```text
Input (compact prompt):
  ACME (Acme Semiconductor)
  Title: Acme expands packaging capacity with Beta Foundry for next-gen AI accelerators
  Content: Acme Semiconductor announced a multi-year packaging agreement with Beta Foundry...
  Others: BETA (Beta Foundry), GAMMA (Gamma Cloud)

Stage 1 — Relevance (binary):        YES
Stage 2 — 3-field label:             product|+0.4|medium
Stage 3 — Multi-task v3 (5 fields):  product|+0.4|medium|ai_capex,supply_chain|+1,0
```

Stage 1 gates which articles proceed to Stages 2–3, and the resulting structured fields populate the local metadata index used by the retrieval pipeline evaluated in Study 4.

**Training recipe and hardware.** LoRA adapters (`r=16`, `α=32`, dropout `0.0`, all linear layers: `q/k/v/o/gate/up/down_proj`) were trained in BF16 on **Google Colab (G4 runtime: NVIDIA RTX PRO 6000, 96 GB)** using PyTorch + PEFT (`AdamW`, weight decay `0.01`, linear warmup 300 steps to `1.5e-4`, cosine decay to `1e-5`, batch size `8`, max length `512` tokens). Compared with local training, the Colab G4 run reached **`11.2` vs `1.6` steps/s (~7× speedup, ~21 min for one pass over 115,000 rows)**. Chain-of-thought reasoning is suppressed at both training and inference time via an empty `<think>\n\n</think>` prefix. The first target token (event class) receives `3×` cross-entropy weight. Trained adapters are converted back to MLX layout (`A.T`, `B.T`) and deployed/benchmarked locally on a **MacBook Pro (Apple M5 Pro, 15-core CPU, 48 GB unified memory)** via MLX BF16 (no re-quantisation) and LM Studio 4-bit.

**Leakage control.** The relevance gold set (`n=496`) is excluded from training by article ID and exact `(entity, title)`. The label test sets (`realmix n=1,000` and `check n=1,002`, which contain the `n=240` blind audit) are excluded by exact URL only, so some syndicated copies remain: in the `96,816`-row training set, `46` of the `2,002` test articles share an entity and title with a training row, and `98` count as near-duplicates once titles and opening text are normalised. Leaving those `98` out does not change the selected student's agreement with its teacher (`69.2%` either way).

---

## 2. Study 1: Quantisation and Inference-Runtime Parity Drift

Local distillation pipelines frequently rely on 4-bit quantised models served via desktop runtimes as pseudo-labelling teachers. To test whether 4-bit serving preserves the full-precision teacher's decision boundary, I compared local 4-bit models (LM Studio) against GPU BF16 models derived from the **same base checkpoint**, and separately isolated inference-runtime and batching effects on controlled `n=200` slices.

| Model & Comparison | Split (`n`) | All-3 Exact (%) | Event (%) | Sent. Bin (%) | Strength (%) | Within ±0.2 (%) | Pearson `r` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B** Mac 4-bit self-repeat | `check` (1,002) | **93.0** | 98.1 | 96.4 | 96.9 | 98.4 | 0.978 |
| **Qwen3.5-9B** Mac 4-bit vs GPU BF16 | `realmix` (1,000) | **71.1** | 87.8 | 83.7 | 89.3 | 90.9 | 0.817 |
| **Qwen3.5-9B** Mac 4-bit vs GPU BF16 (run 1) | `check` (1,002) | **64.7** | 85.1 | 80.5 | 86.4 | 87.4 | 0.828 |
| **Qwen3.5-9B** Mac 4-bit vs GPU BF16 (run 2) | `check` (1,002) | **65.3** | 85.3 | 80.3 | 87.3 | 87.3 | 0.826 |
| **Gemma-4-E4B** Mac 4-bit self-repeat | `check` (1,002) | **98.2** | 99.8 | 98.7 | 99.5 | 99.7 | 0.993 |
| **Gemma-4-E4B** Mac 4-bit vs GPU BF16 | `realmix` (1,000) | **74.2** | 93.2 | 83.9 | 90.8 | 94.3 | 0.922 |
| **Gemma-4-E4B** Mac 4-bit vs GPU BF16 (runs 1 & 2) | `check` (1,002) | **70.2** | 92.6–92.8 | 80.1–80.5 | 88.3 | 92.0–92.3 | 0.915–0.919 |

**Decomposing the drift (`n=200` controlled slices, `Qwen3.5-9B`).** While LM Studio self-repeat on `check` is `91.5%`, switching away from LM Studio *using the same 4-bit weights* already drops agreement to **83.5–86.0%** (`mlx_lm`, `bs=1`; `86.0%` on `realmix`) and **80.5–83.5%** (batched `mlx_lm`; `83.5%` on `realmix`). Moving from 4-bit to GPU BF16 (`bs=1`) reduces agreement with LM Studio further to **63.0–66.0%** (`check`) and **69.0%** (`realmix`). Comparing the two directly, with no LM Studio and `bs=1` on both sides, 4-bit `mlx_lm` and GPU BF16 agree on **73.5%** (`check`) and **74.0%** (`realmix`). Thus, **both low-bit quantisation and runtime/batching kernels introduce systematic decision noise**—especially on the continuous sentiment boundary (`80.1–83.9%` bin match).

**Contrast: BF16 cross-hardware student reproducibility.** Once distilled into compact BF16 checkpoints, greedy inference across CUDA (PyTorch) and Apple Silicon (MLX) reproduces almost identically:

- **Phase 0 merged `Qwen3-1.7B` BF16:** `99.3%` all-three / `98.7%` exact text (`realmix n=1,000`), `99.0%` / `98.7%` (`check n=1,002`), `98.4%` / `98.1%` (`daily n=2,093`).
- **G5 `96.8K` students (exact string):** `Qwen3-1.7B` label `98.1–98.2%`; `Qwen3-4B` label `98.6–99.0%`; `Qwen3-1.7B` relevance `99.6%` (`494/496`).
- **G9 multi-task `v3` (`64`-token output):** `97.6–97.7%` (`v3`) and `96.6–97.4%` (`v3b`).

![Figure 1: Quantisation and runtime parity drift alongside the blind multi-teacher audit](figures/fig1_quantization_runtime_parity.png)

### 2.1 Token-attribution pilot under simulated quantisation (`n=30`)

Output agreement does not show whether a quantised model still relies on the same input tokens. As a first check, I ran Captum `LayerIntegratedGradients` on the merged `Qwen3-1.7B` label student (the `96.8K` model in Study 3), first in full precision (FP32) and then with its attention and MLP weights rounded to 8-bit or 4-bit.

**Setup.** The 30 articles come from `check` and are spread across the seven event classes, with the user input capped at `200` tokens. Attributions explain the first output token (the start of the event class) chosen by the FP32 model, using a pad-token baseline and `16` integration steps. Before the run, the FP32 model reproduced the CUDA BF16 outputs exactly on `5/5` test articles.

| Rounded weights vs FP32 | Same first token | Cosine (mean / median) | Spearman `ρ` (mean / median) | Top-10 token overlap (mean Jaccard) | KL divergence (mean / median) |
|---|---:|---:|---:|---:|---:|
| 8-bit, all 30 inputs | **30/30** | **0.855** / 0.956 | 0.866 / 0.883 | 0.696 | 0.246 / 0.127 |
| 4-bit, all 30 inputs | **28/30** | 0.134 / 0.155 | 0.429 / 0.442 | 0.315 | 0.850 / 0.737 |
| 4-bit, the 28 inputs with the same first token | 28/28 | **0.137** / 0.155 | 0.444 / 0.444 | 0.330 | 0.842 / 0.696 |

Cosine uses signed attributions; Spearman, top-10 overlap and KL (FP32 relative to rounded) use absolute values, normalised to sum to one for KL.

At 8-bit, both the predictions and the attributions largely held. At 4-bit, 28 of 30 predictions held, yet on average their attributions only weakly resembled the FP32 ones. This is a motivating observation rather than a finding, for four reasons:

- **Large spread:** the 4-bit cosine varies widely between inputs (standard deviation `0.57` on the 28 unchanged predictions).
- **Possible gradient instability:** rounding can destabilise the gradients themselves. I ran no convergence check on the integration and no perturbation-based faithfulness test, so the pilot cannot tell unstable gradients from a real change in what the model relies on.
- **Different rounding schemes:** 8-bit used symmetric rounding and 4-bit used affine rounding (both in groups of 64 weights), so bit-width is not the only difference.
- **Simulated quantisation:** the rounded weights ran in FP32 PyTorch, which isolates weight rounding from serving kernels but does not reproduce a real MLX or LM Studio 4-bit runtime.

---

## 3. Study 2: Blind Multi-Teacher Audit and API Packing Instability

Because 4-bit vs BF16 drift exceeded `25–35` percentage points, "agreement with the local teacher" could no longer serve as a valid optimisation target. Across `2,002` evaluation articles, `1,375` elicited disagreements among eight candidate teachers and `627` were unanimous. A stratified sample of `240` articles (`200` disagreements + `40` unanimous; full-set weight `w_unanimous = 627 / 2,002 ≈ 0.313`) was judged blind—reading only the article before viewing any model prediction.

**Blind scoring rule.** Where the label definitions allow more than one reading, the judge could accept several event types or strengths (`155` of the `240` articles), and a sentiment prediction counts as correct within `±0.2` of the judged value. Blind accuracy is therefore more lenient than the exact three-field agreement reported elsewhere in this note, and the two should not be compared directly.

| Teacher Model | Precision | Disagreement (`n=200`) | Unanimous (`n=40`) | Full-Set Est. (`n=2,002`) |
|---|---|---:|---:|---:|
| Mac `Qwen3.5-9B` | 4-bit | 38.0% | 85.0% | **52.7%** |
| Mac `Gemma-4-E4B` | 4-bit | 43.5% | 85.0% | **56.5%** |
| `Gemma-4-E4B` | BF16 | 45.0% | 85.0% | **57.5%** |
| `Qwen3.5-35B-A3B` | BF16 | 49.0% | 82.5% | **59.5%** |
| `Qwen3.5-9B` | BF16 | 47.5% | 87.5% | **60.0%** |
| `Qwen3.5-27B` | BF16 | 49.5% | 87.5% | **61.4%** |
| `Qwen3.8-27B` | BF16 | 60.0% | 87.5% | **68.6%** |
| `Gemma-4-31B` | BF16 | 65.0% | 87.5% | **72.0%** |
| `Gemini Decision 1` (v1) | API (closed-set) | 82.5% | 85.0% | **83.3%** |
| `Gemini Decision 1` (v2) | API (closed-set) | 83.0% | 85.0% | **83.6%** |

Two observations drove the downstream experimental design:

- **Local 4-bit serving costs task accuracy:** Moving `Qwen3.5-9B` from 4-bit in LM Studio to GPU BF16 raised blind full-set accuracy by **`+7.3` pp** (`52.7% → 60.0%`; paired bootstrap 95% CI: `+3.1` to `+11.4`). This step changes the serving runtime as well as the bit-width. In addition, `Gemini Decision 1` outperformed the strongest local BF16 model (`Gemma-4-31B`) by **`+15.0` pp** on disagreement cases using argmax sentiment (95% CI: `+6.5` to `+23.5` pp).
- **Prompt packing breaks determinism:** To test cost reduction, 10 articles were packed into a single API call sharing definitions. Across `2,002` articles, packed-10 calls matched single-article calls on only **57.2%** exact all-three labels (`event 83.7%`, `strength 74.9%`, `sent_bin 89.0%`; argmax sentiment level). Multi-article packing was therefore rejected in favour of single-article teacher requests.

---

## 4. Study 3: Knowledge Distillation Scaling, Capacity Pareto, and Long-Tail Limits

### 4.1 Teacher quality vs data scale (`Qwen3-1.7B`)

| Training Configuration | Rows | Epochs | GD1 v2 All-3 (`n=2,002`) | Sent. ±0.2 (%) | Blind Dis. / Una. | Blind Full-Set Est. |
|---|---:|---:|---:|---:|---:|---:|
| Mac 4-bit `9B` teacher | 115,000 | 1 | 32.0% | 80.3% | 41.0% / 85.0% | **54.8%** |
| GD1 pilot | 9,585 | 1 | 57.3% | 93.6% | 76.0% / 95.0% | **82.0%** |
| GD1 pilot | 9,585 | 3 | 63.5% | 95.9% | 80.0% / 82.5% | **80.8%** |
| GD1 hard labels | 54,765 | 2 | 68.0% | 97.4% | 83.5% / 87.5% | **84.8%** |
| GD1 soft-sampled (2 draws/row)* | 109,530 | 1 | 64.8% | 92.2% | 84.0% / 97.5% | **88.2%*** |
| **GD1 hard labels (selected)** | **96,816** | **2** | **69.2%** | **98.1%** | **84.5% / 87.5%** | **85.4%** |

*Row counts include repeats:* the `115,000` rows contain `63,312` distinct training examples (most of that set was included twice), and the `96,816` rows contain `90,628`.

*\*Caveat on soft-sampled labels:* The `88.2%` full-set point estimate is heavily influenced by the small `n=40` unanimous sample (`39/40 = 97.5%`, vs `35/40 = 87.5%` for hard labels; disagreement accuracy differs by only `0.5` pp). On the full `2,002`-article test set, sampling from teacher probability distributions *reduced* deterministic agreement (`64.8%` vs `68.0%`; sentiment `±0.2` dropped from `97.4%` to `92.2%`). Hard expected-score targets were retained for production determinism.

### 4.2 Student capacity frontier (`96,816` GD1 labels, 2 epochs)

| Model | 3-Field Blind Est. (`n=240`) | GD1 v2 All-3 (`n=2,002`) | Relevance Gold (`n=496`) | Rel. False YES / NO | MLX Throughput |
|---|---:|---:|---:|---:|---:|
| Prior student (`9B v4`, `22.7K`) | — | — | 80.8% | 71 / 24 | ~21 art/s |
| `Qwen3.5-9B v4` teacher | — | — | 81.2% | 69 / 24 | 2.22 art/s |
| `GD1` teacher (`p ≥ 0.5`) | 83.6% | 100.0% | 86.5% | 26 / 41 | API |
| `Qwen3-0.6B` | 81.1% | 66.5% | 83.7% | 33 / 48 | 30–32 art/s |
| `Qwen3.5-0.8B` | 79.5% | 64.3% | 85.5% | 34 / 38 | — |
| **`Qwen3-1.7B` (selected)** | **85.4%** | **69.2%** | **86.1%** | **29 / 40** | **17.2 (lab) / ~21 (rel)** |
| `Gemma-4-E2B` | 83.0% | 70.2% | — | — | — |
| `Qwen3-4B` | 84.8% | 72.7% | — | — | ~2× slower than 1.7B |
| `1.7B + E2B` average ensemble | 84.8% | 70.3% | — | — | — |

`Qwen3-1.7B` sits on the Pareto knee: scaling to `4B` improves deterministic teacher agreement by `+3.5` pp (`69.2% → 72.7%`; 95% CI: `+1.8` to `+5.2`) but does not measurably change blind accuracy (`84.8%` vs `85.4%`; 95% CI for the difference: `-2.3` to `+3.7` pp in favour of `1.7B`) at roughly twice the inference cost. The `+4.3` pp blind lead of `1.7B` over `0.6B` is borderline at this sample size (95% CI: about `0` to `+9` pp), while its teacher-agreement lead is clearer (`+2.6` pp on `n=2,002`; 95% CI: `+0.8` to `+4.5`). All intervals are paired bootstraps.

![Figure 2: Teacher quality vs data scale and student capacity frontier](figures/fig2_distillation_scaling_pareto.png)

### 4.3 Multi-task structured extension and long-tail collapse (`v3` vs `v3b`)

Adding `leadership`, 14 themes, and up to 5 cross-entity spillover impacts to `Qwen3-1.7B` produced `0` parse failures and `0` wrong-length impact vectors across all `2,002` test articles. However, natural class imbalance caused sharp recall loss on underrepresented themes (`v3`, `96,814` rows: theme precision `80.3%`, recall `62.6%`, F1 `70.3%`, `ai_capex` F1 only `38%`). Oversampling theme-positive and non-zero-impact rows (`v3b`, `132,640` rows) preserved core accuracy while raising theme recall and spillover sign alignment:

| Metric (`n=2,002`, CUDA / MLX) | `v3` (`96,814` rows) | `v3b` oversampled (`132,640` rows) |
|---|---:|---:|
| All-3 exact (`v3` event + `v2` sent/str) | 71.1% / 71.3% | 70.5% / 70.0% |
| Event (`v3`, incl. `leadership`) | 89.6% / 89.8% | 89.7% / 89.7% |
| `leadership` recall (`n=68`) | 57 / 68 | 59 / 68 |
| Themes P / R / F1 (CUDA) | 80.3% / 62.6% / **70.3%** | 80.4% / 73.1% / **76.6%** |
| Themes exact-set match | 86.7% | 88.7% |
| Impacts exact (`n=239` pairs) | 80.3% | 79.1% |
| Impacts non-zero same sign (`n=69`, CUDA / MLX) | 73.9% / 75.4% | **78.3% / 79.7%** |
| Unparsed / wrong-length outputs | **0 / 0** | **0 / 0** |

Despite the overall gain, rare tail classes remained brittle (`ai_policy` `15% → 29%`, `n=12`; `export_controls` `22% → 20%`, `n=4`; `memory_cycle` `0% → 0%`, `n=1`), showing that naive row repetition cannot replace calibrated representation or rare-class objectives. The resulting `1.7B` pipeline was subsequently used to relabel **1.78M historical articles (2018–2026)** after a 7-day shadow trial on **15,413 live articles** (`83.8%` relevance agreement with the legacy pipeline, `0` parse failures).

---

## 5. Study 4: SLM-as-a-Judge Rubric Calibration

Downstream retrieval experiments (`60` queries, `2,487` query–document pairs, graded `0/1/2`) initially suffered from an unreliable local judge. Against `150` stratified blind reference pairs:

| Judge & Rubric | Exact Agreement | Cohen's `κ` (3-class) | Linear-Weighted `κ` | Strict `g=2` `κ` |
|---|---:|---:|---:|---:|
| `Gemma` v1 rubric | 62.0% | 0.414 | — | — |
| **`Gemma` v2 rubric (production)** | **79.3%** | **0.670** *(pilot 0.74)* | **0.758** | 0.761 |
| `Qwen3.8-27B` v3 rubric (robustness) | 73.3% | 0.575 | 0.698 | **0.853** |

Explicitly specifying the boundary between grade `1` (topically related) and grade `2` (directly answers the query) lifted `Cohen's κ` by `+0.256`. Using 5,000-resample paired bootstrap on `2,487` pairs, `dense` (`nDCG@10 = 0.783`) and `hybrid_k60` (`0.777`) both beat `sparse` (`0.669`) under the v2 judge. The tie between them holds under both judges (hybrid minus dense: `Δ = -0.005`, 95% CI `[-0.043, +0.033]` under v2; `Δ = +0.026`, `[-0.014, +0.067]` under v3), although the nominal order flips: under v3, `hybrid_k60` scores `0.781`, `dense` `0.755` and `sparse` `0.662`.

![Figure 3: Multi-task long-tail theme F1 and SLM-as-a-judge rubric calibration](figures/fig3_multitask_and_judge_calibration.png)

---

## 6. Methodological Limitations and Open Computer Science Questions

To keep claims strictly grounded in measured evidence, the following limitations are explicit:

1. **Output parity plus one small attribution pilot.** Study 1 mainly quantifies *output-level* agreement under 4-bit quantisation and runtime changes. The attribution pilot in 2.1 covers one student, 30 inputs and simulated weight rounding, with no convergence or faithfulness check. I have **not yet systematically measured** how token-level attributions drift across pruning, distillation, and quantisation.
2. **Single reference annotator.** Both the `n=240` blind teacher audit and the `n=150` retrieval rubric reference were produced by a single LLM annotator rather than multi-rater human consensus. Inter-human agreement and human-vs-judge `κ` remain open checks.
3. **Opaque reasoning.** Suppressing `<think>` tokens yields fast, schema-valid predictions (`0` parse errors), but turns the student SLM into a black-box classifier whose decision basis cannot be audited post hoc.
4. **Small unanimous stratum.** The `n=40` unanimous blind pool introduces sampling noise into weighted full-set estimates (most visibly affecting the `g4_soft` estimate of `88.2%`).

These empirical gaps motivate three open research questions for further computer science investigation:

- **RQ1 (Where a small language model loses performance during compression):** When a `4B` open-weight model is pruned in width and depth to `0.6B–1.7B`, recovered by distillation from the unpruned `4B` model, and then quantised to `8-bit` and `4-bit`, which stage damages accuracy, rare-class recall, confidence calibration, output agreement, and the stability, faithfulness and compactness of token-level attributions? Repeated runs, a same-engine BF16 control and a training-only control would separate compression effects from runtime and training variance. How does the pruned-and-recovered model compare with a size-matched student distilled directly from the same `4B` teacher, and does attribution drift after one stage predict answer flips at the next better than the model's confidence margin alone?
- **RQ2 (Using attributions to improve distillation and pruning):** Can `KL-XAI`, the divergence between teacher and student explanation maps introduced in KD-EX (Mushtaq, Madden & Ullah, ICIP 2026), be adapted to token-level attributions and used to guide both distillation and structured pruning (attention heads, groups of MLP channels, and layers), so that students recover more accuracy, especially on rare classes, at equal size and wall-clock training budget? The comparison would cover strong output-only distillation, attribution- and circuit-alignment distillation, teacher-free fine-tuning, and existing structured and relevance-based pruning. Shuffled attribution maps would test whether gains come from the explanations, and independent perturbation tests would check faithfulness.
- **RQ3 (The efficiency–reliability Pareto frontier):** Defining a reliable model as one that keeps rare-class accuracy, stays calibrated when uncertain, and gives faithful explanations, how do latency and memory trade off against reliability across model size, width pruning, depth pruning, and bit-width? Which reliability property breaks first, and how often does a rule that picks the cheapest configuration meeting all three targets choose wrongly on held-out data, reported alongside `risk–coverage` curves for selective abstention?

---

## 7. Reproducibility Notes

- All numeric summaries plotted or tabulated above are stored in [`data/summary_metrics.json`](data/summary_metrics.json).
- Figures can be regenerated headlessly from the summary JSON with:

```bash
python scripts/generate_figures.py
python scripts/build_pdf.py
```

Raw news article bodies, database credentials, and private deployment configurations are intentionally excluded from this repository.
