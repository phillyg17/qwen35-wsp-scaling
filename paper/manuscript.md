# Scale-Dependent Alignment-Tax Recovery via Module-Asymmetric Task-Vector Scaling in Hybrid Linear–Full Attention Language Models

> **Scope:** This manuscript covers **Part 1**, the completion study through `v3_preregistered`. The five-benchmark thinking-on/off follow-up is **Part 2**; see the [current study overview](../README.md#part-2-testing-the-same-edit-with-thinking-on-and-off). Part 2 has not yet been integrated into this manuscript.

**Authors:** The author  
**Date:** December 2026  
**Code, Protocol, and Audited Artifacts:** [https://github.com/phillyg17/qwen35-wsp-scaling](https://github.com/phillyg17/qwen35-wsp-scaling) (artifact coverage and provenance limits are described in Section 5).

---

## Abstract

We study training-free module-asymmetric task-vector scaling across four dense Qwen3.5 sizes (0.8B, 2B, 4B, and 9B; Base and Instruct). The models share a 3:1 linear/full-attention layout but differ in width and depth, so the study controls model family rather than isolating parameter count causally. An exploratory evaluation of four single-model edit families across eight checkpoints yields no statistically significant positive accuracy gains among 32 selected tests. In a corrected Task-Vector series, the same asymmetric edit is selected at all four sizes from an 11-candidate grid. A frozen-edit bs=1 reference evaluation yields accuracy gains of +1.37, +1.51, +0.92, and +0.22 percentage points, respectively; the first three pass Holm correction across sizes. The question-paired scaling slope is −1.140 pp/10× parameters (95% bootstrap CI [−1.997, −0.299]).

Under a locally preregistered protocol, the frozen edit is then evaluated on 2,498 items with no normalized prompt/question overlap with earlier cached evaluations and on 100 additional WikiText-2 chunks. All three written operational criteria are met: a negative accuracy-gain slope (−1.921 pp/10×, 95% CI [−2.942, −0.909]), significant gains at 0.8B and 2B after Holm correction, and perplexity improvement at every size. The 9B accuracy difference is inconclusive, not evidence of an exactly zero effect. Perplexity improvement across sizes does not establish scale-invariant effect magnitude. Base controls show partial recovery of observed Base–Instruct benchmark gaps; they do not identify a causal mechanism. Small chat controls establish combined non-inferiority only at 2B. These findings support diminishing accuracy benefits for this edit and benchmark mixture, subject to the disclosed numerical, provenance, and generalization limits.

---

## 1. Introduction

Post-training (supervised fine-tuning and preference/reinforcement alignment) transforms pretrained base language models into instruction-following assistants, but frequently degrades base language modeling perplexity and zero-shot completion accuracy. This phenomenon is widely termed the **alignment tax** (Ouyang et al., 2022; Lin et al., 2024). Meanwhile, a growing body of **Weight-Space Programming (WSP)** literature proposes training-free, closed-form weight edits—including SVD low-rank denoising (LASER; Sharma et al., 2024), layer duplication/recirculation (the period-4 intervention labeled RYS here), residual/attention scaling, and task-vector arithmetic (Ilharco et al., 2023; Yadav et al., 2023) to improve reasoning or recover lost capabilities directly in parameter space.

Despite promising single-checkpoint reports, three methodological gaps cloud the practical reliability of WSP:
1. **Selection overfitting & single-scale bias:** Many studies search many candidate edits on small benchmarks without strictly separating DEV selection from held-out TEST evaluation, multiple-testing correction, or an explicit `no_edit` baseline.
2. **Architectural confounds across scale:** Comparing edits across different model families or depths/architectures conflates parameter scale with structural differences.
3. **Numerical & protocol confounds:** In low-precision GPU inference (BF16), batched GEMM vs single-item GEMV rounding can introduce subtle score drift near decision boundaries, while overly tight generation token budgets on chat reasoning tasks can create artificial accuracy drops that look like capability loss.

We examine these issues through a controlled, multi-stage scaling study on the dense **Qwen3.5** family (`0.8B`, `2B`, `4B`, `9B`, both Base and Instruct) every size sharing a common 3:1 hybrid layout of **Gated DeltaNet** linear attention and **Gated Full Attention** layers. Crucially, we maintain strict separation between:
- an **exploratory 4×2 factorial series** (`results/`),
- a **corrected, harmonized rerun** with `bs=1` reference verification and harmonized `bs=1` Base controls (`results/v2_uniform/`), and
- a **locally preregistered fresh evaluation split** with programmatically verified zero overlap (`results/v3_preregistered/`).

---

## 2. Experimental Design & Audit Discipline

### 2.1 Model Family & Native BF16 Evaluation
The study uses an M1 Max MacBook Pro (64 GB unified memory as reported in the project draft), native BF16 checkpoints, and MLX (`mlx-lm 0.31.3`, Python `3.14.3`). Baselines use unedited checkpoints; interventions modify their weights. The 9B blend streams six safetensors chunks using float32 arithmetic followed by BF16 conversion. Its v3 implementation uses a CPU stream; CPU/GPU bitwise equivalence has not been established. A measured peak-memory trace was not available for this review. The harmonized and fresh runs record checkpoint, tokenizer/config, source, and dataset provenance, subject to the historical resume limitation in Section 5. The older exploratory artifacts do not provide equally complete provenance.

### 2.2 Benchmarks, Splitting, and Three Evaluation Tiers
- **Tier 1 — Frozen Exploratory 4×2 Series (`results/`):** 33 DEV candidates across 4 blind single-model families (Family 1: Residual/MLP/Attention Gain; Family 2: DeltaNet `A_log` Decay & Q/K Norm; Family 3: Spectral SVD Truncation/Sharpening [LASER]; Family 4: Period-4 Layer Recirculation [RYS]) evaluated on `n = 3,572` TEST items (ARC-Challenge `1,172`, MMLU-Pro `700` [50/cat × 14], HellaSwag `600`, WinoGrande `1,000`, 4-shot GSM8K `100`) plus `100` WikiText-2 test chunks (`51,100` scored tokens).
- **Tier 2 — Harmonized Task-Vector Rerun (`results/v2_uniform/`) + `bs=1` Reference Verification & Base Controls:** During independent code review, we harmonized the Family 5 Task-Vector grid to a uniform 11-candidate sweep across all four sizes (including module-asymmetric candidates), fixed MMLU-Pro DEV slicing to round-robin 14-category stratification (`10/cat`), added an explicit `no_edit` + hard `ΔWT2 ≤ +0.50` selection guard, and enforced `wg_bs = 1` on WinoGrande. Because Tier 2 re-evaluates the same cached 3,572 TEST items examined in Tier 1, we explicitly classify it as a **corrected, harmonized rerun** rather than independent confirmation. Following a bounded 64-item/benchmark DEV numerical sensitivity check (`2,048` paired `bs_run vs bs=1` checks) that surfaced real BF16 MMLU-Pro tie-flips (`+0.781 pp` DEV edit-benefit drift at `4B`), we ran an exhaustive **frozen-edit `bs=1` reference verification** across all three previously batched TEST paths (`ARC-C`, `MMLU-Pro`, `HellaSwag`) on all 4 sizes (`bs1_sensitivity/`), plus **`bs=1` reference Base controls** across all 3,572 TEST items + 100 WT2 chunks (`bs1_base_controls/`).
- **Tier 3 — Preregistered Fresh Zero-Overlap Confirmation (`results/v3_preregistered/`):** The local file timeline places `PREREGISTRATION.md` (`SHA256: 0a0c3bff2a916d7c...`) before fresh split construction and recorded evaluation; the document specifies the single frozen edit `tv_asym_fa1.10_mlp0.75_dn0.80` (`DeltaNet=0.80, FullAttn=1.10, MLP=0.75, Other=0.85`), zero DEV selection, `bs=1` reference across all paths, and three quantitative confirmation criteria (**H1–H3**). We then constructed a strictly zero-overlap suite (`data_fresh/`, `n = 2,498` items + `100` WT2 chunks new to this evaluation `100..199`) combining two brand-new benchmarks—**OpenBookQA** (`498`, official test deduplicated) and **CommonsenseQA** (`600`, official validation)—with strictly disjoint slices of **MMLU-Pro** (`700`, 50/cat × 14), **HellaSwag** (`600`), and **GSM8K** (`100`).

### 2.3 Statistical Methodology
Per-size accuracy comparisons use exact two-sided McNemar tests on paired discordant items (`w2r`, `r2w`), Holm-Bonferroni family-wise correction across the 4 scales ($m = 4$), paired bootstrap 95% CIs (`5,000` draws, seed `42`), and Newcombe (1998) Method 10 paired Wilson-score 95% CIs (which avoid degenerate `[0, 0]` intervals on small-sample zero-difference controls). Cross-size scaling slopes (`pp` per `10×` parameters on $\log_{10}(\text{params})$) are estimated via a **question-paired, benchmark-stratified bootstrap** (`5,000` draws, seed `42`), resampling identical question indices jointly across all four model sizes within each benchmark stratum; intervals are conditional on the trained checkpoints and DEV-selected edits. WikiText-2 chunk NLL comparisons use paired chunk $z$-scores and exact sign tests across `100` non-overlapping 512-token chunks.

---

## 3. Results

### 3.1 Descriptive Pre-Edit Geometry and Post-Training Asymmetry

![Pre-Edit Weight Geometry & Post-Training Asymmetry](../figures/fig1_geometry.png)
*Figure 1: (A) Normalized effective rank ($\text{erank}/d$) across Qwen3.5 `0.8B–9B`; MLP `down_proj` remains dense and flat (`0.748–0.786`) while DeltaNet and Full-Attention output projections vary alongside width-to-depth aspect ratio $d/L$. (B) Base→Instruct relative weight shift $\|\Delta W\|/\|W\|$ is larger in MLPs at every tested size. Bar annotations are MLP/full-attention ratios; DeltaNet ratios are reported separately in the text.*

| Model | Layers (Lin/FA) | Hidden $d$ | $d/L$ | MLP `down` erank/$d$ | DeltaNet `out` erank/$d$ | FullAttn `o` erank/$d$ | Late Plateau Cos | Rel $\|\Delta W\|/\|W\|$ (DN / FA / MLP) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Qwen3.5-0.8B** | 24 (18/6) | 1024 | 42.7 | 0.7476 | 0.6415 | 0.5609 | 0.8953 | 3.36% / 3.78% / **8.35%** |
| **Qwen3.5-2B** | 24 (18/6) | 2048 | 85.3 | 0.7583 | 0.5228 | 0.4203 | 0.8947 | 3.88% / 3.98% / **8.94%** |
| **Qwen3.5-4B** | 32 (24/8) | 2560 | 80.0 | 0.7864 | 0.6072 | 0.5703 | 0.9175 | 3.26% / 3.50% / **7.54%** |
| **Qwen3.5-9B** | 32 (24/8) | 4096 | 128.0 | 0.7696 | 0.4907 | 0.4576 | 0.9369 | 2.75% / 2.73% / **5.97%** |

These are descriptive observations across four sizes, not a spectral scaling law. MLP normalized effective rank ranges from 0.748 to 0.786, and attention/DeltaNet effective ranks vary with changes in width and depth. Late-layer cosine increases overall but is not strictly monotonic (0.8953, 0.8947, 0.9175, 0.9369). MLP relative weight displacement is 2.15–2.25× the full-attention displacement and 2.17–2.48× the DeltaNet displacement. Neither constant ratios nor a causal connection to the edit's benefits are established.

---

### 3.2 No Significant Positive Accuracy Gains in 32 Selected Single-Model Tests

![Single-Model Weight-Space Interventions](../figures/fig2_single_model_null.png)
*Figure 2: (A) Exploratory TEST micro accuracy changes across all 8 Qwen3.5 checkpoints × 4 single-model families (asterisks denote unadjusted $p < 0.05$): **0 / 32** positive significant accuracy wins, and **4 / 4** significant Instruct degradations from period-4 layer recirculation (RYS). (B) RYS WikiText-2 perplexity penalty shrinks monotonically with scale for Base and drops sharply for Instruct.*

Across all 32 single-model DEV-selected evaluations (8 checkpoints × 4 families), **not a single edit achieved a statistically significant positive TEST accuracy gain** (largest non-significant point estimate: `+0.17 pp`, $p = 0.57$). Period-4 layer recirculation (RYS) significantly **degraded all 4 / 4 Instruct models** (`−1.76%`, `−1.65%`, `−1.88%`, `−1.57%`, all unadjusted $p < 0.004$) and `9B-Base` (`−1.40%`, $p = 0.0038$), even as its WikiText-2 perplexity penalty shrank with scale (`Base: +0.856 → +0.315`; `Inst: +3.608 → +1.245`). Some selected edits showed modest WikiText-2 perplexity improvements on larger Instruct checkpoints (e.g., `deltanet_Alog_all_-0.25`: `−0.072` PPL, $z = -7.4$ at `2B-Inst`; `final_norm_x0.92`: `−0.107` PPL, $z = -7.6$ at `4B-Inst`).

---

### 3.3 Module-Asymmetric Task-Vector Scaling: Harmonized Rerun (`v2`) & `bs=1` Reference Verification

Under the harmonized 11-candidate grid and 14-category stratified DEV split (`v2_uniform`), **all four model sizes independently selected the exact same intervention**: `tv_asym_fa1.10_mlp0.75_dn0.80` (`DeltaNet=0.80, FullAttn=1.10, MLP=0.75, Other=0.85`).

Following our bounded 64-item/benchmark DEV numerical sensitivity audit (which uncovered `3.1%` BF16 option flips on MMLU-Pro near-ties and a `+0.781 pp` DEV edit-benefit drift at `4B`), we re-evaluated the frozen `Instruct` and `tv_asym` checkpoints at **`bs=1` reference** across all three previously batched TEST paths (`ARC-C`, `MMLU-Pro`, `HellaSwag`) and combined them with provenance-verified single-item `WinoGrande` (`wg_bs=1`), `GSM8K`, and `WikiText-2`. Table 2 presents the side-by-side results:

| Size | Orig Batched ΔAcc (95% CI, Holm $p$) | `bs=1` Reference ΔAcc (95% CI, Holm $p$) | Drift (`orig−bs1`) | Flag Flips (Inst/Edit) | WT2 TEST ΔPPL (100 chunks, $z$) |
| :--- | :---: | :---: | ---: | :---: | :---: |
| **0.8B** | **+1.43%** `[+0.67, +2.18]` ($p_H=0.0011$) | **+1.37%** `[+0.62, +2.13]` ($p_H=0.0013$) | `+0.056 pp` | 29 / 25 | **−2.82 (−12.1%)**, 100/100 ($z=-38.6$) |
| **2B** | **+1.29%** `[+0.59, +1.99]` ($p_H=0.0011$) | **+1.51%** `[+0.81, +2.24]` ($p_H=0.0001$) | `−0.224 pp` | 18 / 18 | **−1.22 (−7.8%)**, 100/100 ($z=-25.8$) |
| **4B** | **+0.78%** `[+0.14, +1.40]` ($p_H=0.0351$) | **+0.92%** `[+0.31, +1.54]` ($p_H=0.0069$) | `−0.140 pp` | 14 / 25 | **−1.18 (−9.4%)**, 100/100 ($z=-24.4$) |
| **9B** | `+0.17%` `[-0.42, +0.76]` ($p_H=0.6427$) | `+0.22%` `[-0.36, +0.81]` ($p_H=0.5123$) | `−0.056 pp` | 13 / 19 | **−0.97 (−9.3%)**, 100/100 ($z=-22.1$) |

- **`bs=1` Reference confirms and slightly strengthens `2B`–`9B`:** Contrary to concerns that `4B`'s `+0.781 pp` DEV drift inflated TEST, `bs=1` reference *increased* `4B`'s TEST gain from `+0.78%` to **`+0.92%`** ($p_H=0.0069$, with MMLU-Pro rising to `+2.14 pp`) and `2B`'s from `+1.29%` to **`+1.51%`** ($p_H=0.0001$).
- **Negative slope survives batch sensitivity:** The question-paired, benchmark-stratified bootstrap slope (5,000 draws, seed 42, `3,572` questions) is **`−1.224 pp/10×`** (`95% CI [−2.108, −0.354]`, SE `0.450`) batched vs **`−1.140 pp/10×`** (`95% CI [−1.997, −0.299]`, SE `0.444`) using the `bs=1` reference (difference `−0.084 pp/10×`; equal-weight macro slope `−1.057` vs `−0.885 pp/10×`).

---

### 3.4 Preregistered Fresh Zero-Overlap Confirmation (`v3_preregistered`, `bs=1` Reference)

![Task-Vector Accuracy Gains Across Three Protocols](../figures/fig3_scaling_law.png)
*Figure 3: (A) Aggregate TEST accuracy gains (`Δ(tv_asym − Instruct)`) with 95% paired CIs across `v2` batched (`−1.22 pp/10×`), `v2` `bs=1` reference (`−1.14 pp/10×`), and the preregistered fresh zero-overlap `v3` split (`−1.92 pp/10×`, 95% CI `[−2.94, −0.91]`). (B) WikiText-2 perplexity reduction at all tested sizes (`−7.8%` to `−12.1%`, 100/100 chunks improved across every scale and both splits).*

Evaluating the single frozen intervention `tv_asym_fa1.10_mlp0.75_dn0.80` using the `bs=1` reference on the preregistered zero-overlap `n = 2,498` suite (`OpenBookQA`, `CommonsenseQA`, and disjoint `MMLU-Pro`, `HellaSwag`, `GSM8K` + WT2 chunks new to this evaluation `100..199`) **met all three written operational criteria (3 / 3)**:

| Size | Instruct Acc | `tv_asym` Acc | Δ Acc (95% Boot CI / Wilson CI) | McNemar $p$ (Holm $p$) | Flips (+/−) | Additional WT2 Chunks 100–199 ΔPPL ($z$) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **0.8B** | 33.19% | **34.87%** | **+1.68%** (`[+0.84, +2.56]` / `[+0.82, +2.54]`) | 0.0002 (**0.0005**) | +81 / −39 | **−2.59 (−11.8%)**, 100/100 ($z=-34.9$) |
| **2B** | 40.47% | **42.47%** | **+2.00%** (`[+1.20, +2.84]` / `[+1.16, +2.84]`) | <0.0001 (**<0.0001**) | +82 / −32 | **−1.33 (−8.6%)**, 100/100 ($z=-29.0$) |
| **4B** | 52.96% | **53.92%** | **+0.96%** (`[+0.20, +1.72]` / `[+0.20, +1.72]`) | 0.0172 (**0.0344**) | +59 / −35 | **−1.19 (−9.7%)**, 100/100 ($z=-23.8$) |
| **9B** | 56.65% | 56.41% | `−0.24%` (`[-0.92, +0.40]` / `[-0.92, +0.44]`) | 0.5614 (0.5614) | +34 / −40 | **−0.98 (−9.6%)**, 100/100 ($z=-20.6$) |

- **H1 (criterion met):** Question-paired, benchmark-stratified bootstrap slope = **`−1.921 pp/10×`**, 95% CI **`[−2.942, −0.909]`** (`SE = 0.521`; equal-weight macro slope `−1.598 pp/10×`; per-benchmark descriptive slopes: `openbookqa −3.485`, `commonsenseqa −3.899`, `mmlu_pro −0.898`, `hellaswag −0.248`, `gsm8k +0.541`).
- **H2 (criterion met):** The registered requirement is Holm-significant positive gains at 0.8B and 2B; both pass. Significant gains are observed at `0.8B` ($p_H=0.0005$), `2B` ($p_H<10^{-4}$), and `4B` ($p_H=0.0344$), while `9B` showed no statistically significant aggregate accuracy gain (`−0.24%`, $p_H=0.5614$—positive on OpenBookQA, MMLU-Pro, HellaSwag, and GSM8K [`89% → 90%`], offset by CommonsenseQA `47.8% → 45.0%`).
- **H3 (operational criterion met):** WikiText-2 perplexity dropped **`−8.6%` to `−11.8%`** with **`100 / 100` chunks improved** and $z \le -20.6$ at every single size on the additional token segment. This criterion tests improvement at all sizes, not equality of effect magnitude.

---

### 3.5 Base–Instruct Benchmark Gaps and Chat / Custom-IF-40 Controls

![Alignment Tax Recovery & Chat/IF Control](../figures/fig4_tax_and_chat.png)
*Figure 4: (A) `bs=1` Reference Base→Instruct completion accuracy tax (`Base − Inst`) vs `tv_asym` recovery (`Edit − Inst`), showing fractional recovery of both accuracy tax (`21.6%–68.8%`) and WT2 PPL tax (`51.2% → 63.0%`). (B) Budget-controlled `5,000`-token Chat-GSM8K + `Custom-IF-40` control across Base, Instruct, and `tv_asym`.*

Evaluating all four **Base** checkpoints using the `bs=1` reference on the identical 3,572 TEST items + 100 WT2 chunks (`bs1_base_controls/`) quantifies observed Base–Instruct benchmark gaps. These comparisons are descriptive and do not identify a causal mechanism. Table p-values below are unadjusted; recovery fractions are point estimates without ratio confidence intervals:

| Size | Base Acc | Inst Acc | Alignment Tax (`Inst−Base`, $p$) | `tv_asym` Acc | Recovery (`Edit−Inst`, $p$) | **% Acc Tax Recovered** | WT2 (`Base → Inst → Edit`) | **% PPL Tax Recovered** |
| :--- | ---: | ---: | :---: | ---: | :---: | ---: | :---: | ---: |
| **0.8B** | 45.35% | 42.97% | **−2.38 pp** ($p=0.0002$) | 44.34% | **+1.37 pp** ($p=0.0004$) | **57.7%** | `17.69 → 23.19 → 20.38` | **51.2%** |
| **2B** | 53.42% | 49.30% | **−4.12 pp** ($p<10^{-6}$) | 50.81% | **+1.51 pp** ($p=0.00003$) | **36.7%** | `13.29 → 15.76 → 14.53` | **49.7%** |
| **4B** | 62.12% | 60.78% | **−1.34 pp** ($p=0.0129$) | 61.70% | **+0.92 pp** ($p=0.0035$) | **68.8%** | `10.51 → 12.54 → 11.36` | **58.2%** |
| **9B** | 65.48% | 64.45% | **−1.04 pp** ($p=0.0430$) | 64.67% | `+0.22 pp` ($p=0.5123$) | 21.6% | `8.88 → 10.42 → 9.45` | **63.0%** |

The completion gap is smaller at 4B and 9B than at 2B, consistent with one possible explanation for reduced gains; it does not impose a proven ceiling on what other interventions could achieve. Neither the accuracy gap nor the recovered PPL fraction changes monotonically across all four sizes. The edited model's aggregate accuracy remains below Base at every tested size in point estimate. Lower perplexity is a language-modeling improvement, not a direct measurement of probabilistic calibration.

**Chat & Custom Instruction-Following Control (`chat_if_eval.py`, `gsm_max_tokens=5000`, `if_max_tokens=256`, `enable_thinking=False`):**  
An early 384-token pilot (archived separately in `archive_gsm384/`) showed 68% cap hits and 40% Chat-GSM8K accuracy at 2B-Instruct, compared with 76% accuracy in the later 5,000-token series. The protocol change followed inspection of the pilot. Raising the Chat-GSM8K budget to `5,000` tokens reduced cap hits to `7/5` (`0.8B`), `2/2` (`2B`), `1/0` (`4B`), and `0/1` (`9B`) for Instruct/`tv_asym` (and `IF` cap hits to `2, 0, 0, 1` for `tv_asym`), yielding:

| Size | Base (IF / GSM / Comb) | Instruct (IF / GSM / Comb) | `tv_asym` (IF / GSM / Comb) | `tv_asym` Δ vs Inst ($p$, NI @ `−5 pp`) |
| :--- | :---: | :---: | :---: | :---: |
| **0.8B** | 47.5% / 58.0% / 53.3% | 70.0% / 60.0% / 64.4% | 62.5% / 56.0% / 58.9% | `−5.6 pp` ($p=0.125$, Comb NI:No; IF:N/GSM:N) |
| **2B** | 67.5% / 70.0% / 68.9% | 67.5% / 76.0% / 72.2% | **77.5% / 84.0% / 81.1%** | **+8.9 pp** ($p=0.096$, **Comb NI:Yes**; IF:Y/GSM:N) |
| **4B** | 82.5% / 94.0% / 88.9% | 85.0% / 96.0% / 91.1% | **90.0%** / 92.0% / 91.1% | `+0.0 pp` ($p=1.000$, Comb NI:No; IF:N/GSM:N) |
| **9B** | 62.5% / 98.0% / 82.2% | 87.5% / 96.0% / 92.2% | **90.0%** / 94.0% / 92.2% | `+0.0 pp` ($p=1.000$, Comb NI:No; IF:N/GSM:N) |

All 1,800 saved generations were independently regraded by the audit workflow with no grading mismatches. Pooled descriptive IF accuracy is 65.0% for Base, 77.5% for Instruct and 80.0% for the selected edit; pooled combined accuracy is 80.0% for Instruct and 80.8% for the edit. These pools repeat the same prompts across model sizes and are not independent-item inferential tests. Per-size combined non-inferiority at the −5 pp margin is established only at 2B. Its IF control passes separately, but its GSM lower bound is −5.066 pp and narrowly fails. Preservation remains unestablished at 0.8B, 4B and 9B. The zero combined point differences at 4B/9B do not demonstrate equivalence. The 0.8B combined point estimate falls by 5.6 pp (IF by 7.5 pp). Thus these controls do not support a blanket claim that the edit preserves chat or instruction-following ability.

---

## 4. Discussion & Limitations

1. **Interpretation rather than mechanism.** Module-asymmetric rollback improves some measured completion outcomes and perplexity. Larger relative MLP weight displacement motivates a hypothesis about where post-training changes reside, but parameter norms do not establish instruction-routing mechanisms or causal explanations for accuracy gains.
2. **Scope of scaling.** The negative slope applies to four tested sizes, selected checkpoints, English benchmark mixtures and this fixed edit. Width, depth and training differences remain possible explanations; this is not a general two-regime law. The study does not cover every dense Qwen3.5 size: 27B is also dense and was not evaluated. See the [official model documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5). MoE variants and thinking-enabled evaluations are separate extensions.
3. **Task heterogeneity and sampling.** Per-task slopes differ; the fresh-suite GSM slope is positive. Micro weighting reflects benchmark sample counts. Bootstrap intervals condition on the observed checkpoints, questions and selected edits; they exclude variation from repeated training or independent discovery. Contiguous WikiText chunks can be dependent, so chunk z statistics should not be treated as independent-document evidence.
4. **Freshness and registration.** No normalized prompt/question overlap was found with earlier cached evaluations. This does not establish absence from pretraining or semantic independence. The local timeline supports prospective registration, but no independently authenticated registration timestamp is available. The original locked protocol remains unchanged; H3's operational criterion does not test scale invariance. Nonsignificant 9B gains do not establish an exactly zero effect.
5. **Control limits.** Custom-IF-40 and Chat-GSM8K-50 are small task-specific controls, not comprehensive safety, refusal, multi-turn or human-preference evaluations. Some generations still hit their caps at 5,000 GSM tokens or 256 IF tokens. The increased-cap series followed examination of an earlier 384-token pilot and is a disclosed protocol revision. Exploratory directional edits remain outside the confirmatory claim.

## 5. Reproducibility & Audit Trail

The public repository at [https://github.com/phillyg17/qwen35-wsp-scaling](https://github.com/phillyg17/qwen35-wsp-scaling) contains separated exploratory, harmonized, batch-sensitivity, Base-control and fresh-evaluation artifacts, figure-generation code, and CPU regression tests (13 passing at this review). Audit records are available under `results/v2_uniform/`, its `bs1_sensitivity/` and `bs1_base_controls/` subdirectories, and `results/v3_preregistered/`. Saved outcome checks are not independent model-inference replication. Historical standard GSM evaluations retain parsed answers rather than full generations; the v3 GSM artifacts retain generations.

The v3 runner changed before 9B. The available 9B-era source snapshot is preserved, but the earlier source snapshot and any reused baseline's original execution provenance remain unrecovered. The historical resume cache did not bind all evaluator/settings metadata; future code now does and retains baseline origin records. CPU/GPU blending equivalence was not measured. See [PROVENANCE_FOLLOWUP.md](../results/v3_preregistered/PROVENANCE_FOLLOWUP.md) for the exact hashes and unresolved scope. These limitations remain attached to the numerical findings.

## 6. AI Assistance and Author Responsibility

Gemini 4 Neon, using high reasoning, was used to implement and perform the experimental analysis. GPT 6 Astra was used to audit all reported results through code review, saved-artifact consistency checks, statistical recomputation and reporting review. These model names and roles are reported by the author. The audits did not independently repeat every model-inference run and retain the limitations documented above. The author directed the research, reviewed outputs and made iterative changes, and retains responsibility for the methods, claims and final manuscript. AI systems are disclosed as tools, not authors.

## References

- Ilharco et al. (2023). [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089). ICLR.
- Lin et al. (2024). [Mitigating the Alignment Tax of RLHF](https://aclanthology.org/2024.emnlp-main.35/). EMNLP. This work already studies post-training model interpolation; the present contribution is the bounded scaling evaluation and its controls, not the invention of interpolation for gap recovery.
- Newcombe (1998). Improved Confidence Intervals for the Difference Between Binomial Proportions Based on Paired Data. Statistics in Medicine, 17(22), 2635–2650.
- Ouyang et al. (2022). [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155). NeurIPS.
- Sharma et al. (2024). [The Truth Is in There: Improving Reasoning in Language Models with Layer-Selective Rank Reduction](https://arxiv.org/abs/2312.13558). ICLR.
- Yadav et al. (2023). [TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708). NeurIPS.
