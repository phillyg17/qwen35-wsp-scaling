# Qwen3.5 Weight-Space Programming Scaling Study (Held-Out-From-DEV TEST Summary)

*Protocol note: Candidate selection uses DEV splits only; TEST splits are held out from selection within each run. Where a directory is a corrected, harmonized rerun (e.g., `v2_uniform`) over previously examined cached TEST items, treat it as a harmonized protocol rerun rather than fresh independent confirmation on never-before-seen data.*


## 3. Family 5: Base → Instruct Weight Diff & Task-Vector Scaling (Paired Reference: Instruct)

*Note: No harmonized standard-benchmark Base reports are present in this directory; the paired reference below is unedited Instruct (historical Base runs from an earlier protocol are intentionally not mixed in).*

| Size | Rel `||dW||/||W||` (DN / FA / MLP) | Inst Acc | Edited Inst Acc (`Edit`) | Δ vs Inst (95% CI) | McNemar $p$ (Fam Holm / Global) | TEST Δ WT2 PPL |
| :--- | :---: | ---: | :--- | :---: | :---: | ---: |
| Qwen3.5-0.8B | 0.0336 / 0.0377 / 0.0835 | 42.95% | **44.37%** (`tv_asym_fa1.10_mlp0.75_dn0.80`) | **+1.43%** [+0.67, +2.18] | 0.0003 (0.0011 / 0.001) | -2.8172 (-12.1%) |
| Qwen3.5-2B | 0.0388 / 0.0398 / 0.0894 | 49.47% | **50.76%** (`tv_asym_fa1.10_mlp0.75_dn0.80`) | **+1.29%** [+0.59, +1.99] | 0.0004 (0.0011 / 0.001) | -1.2248 (-7.8%) |
| Qwen3.5-4B | 0.0326 / 0.0350 / 0.0754 | 60.83% | **61.62%** (`tv_asym_fa1.10_mlp0.75_dn0.80`) | **+0.78%** [+0.14, +1.40] | 0.0175 (0.0351 / 0.035) | -1.1784 (-9.4%) |
| Qwen3.5-9B | 0.0275 / 0.0273 / 0.0597 | 64.47% | **64.64%** (`tv_asym_fa1.10_mlp0.75_dn0.80`) | **+0.17%** [-0.42, +0.76] | 0.6427 (0.6427 / 0.643) | -0.9683 (-9.3%) |

*Batch sizes recorded per size: 0.8B: MC=32/MMLU=16/WG=1, 2B: MC=32/MMLU=16/WG=1, 4B: MC=24/MMLU=12/WG=1, 9B: MC=16/MMLU=8/WG=1.*


## 4. Log-Scale Scaling Trends (Descriptive OLS Regression-Residual Intervals; Slope per 10× Params)

*Note: OLS SE & 95% $t$-CI are descriptive regression-residual intervals and do not model cross-size question pairing or DEV-selection variability. When paired raw flags exist in `artifacts/`, a question-paired stratified bootstrap CI is reported below.*

| Scaling Quantity | Data Points (0.8B → 9B) | Slope ± SE | Descriptive 95% $t$-CI | Pearson $r$ |
| :--- | :--- | ---: | :---: | ---: |
| Task-Vector TEST ΔAcc (pp) | +1.43%, +1.29%, +0.78%, +0.17% | -1.22 pp ± 0.26 | [-2.34, -0.11] | -0.958 |
| Base→Inst MLP `||dW||/||W||` (%) | 8.35%, 8.94%, 7.54%, 5.97% | -2.40% ± 1.13 | [-7.27, +2.47] | -0.832 |

Question-paired, benchmark-stratified bootstrap (5,000 draws; seed 42; micro accuracy): slope -1.224 pp/10×; 95% percentile CI [-2.108, -0.354]; SE 0.450; 3572 questions across 4 sizes. Conditional on DEV-selected edits; excludes discovery variability.

*Descriptive benchmark-specific slopes (pp/10×): arc_challenge -1.217; mmlu_pro +0.326; hellaswag -2.251; winogrande -1.789; gsm8k -0.356. Equal-benchmark-weight sensitivity slope: -1.057 pp/10× (micro weighting reflects benchmark sample sizes, e.g. GSM8K = 100/3,572).*


## 5. Chat & Custom Instruction-Following Control (`custom_if_40` + `chat_gsm8k_50`)

*Settings: `custom_if_40` max_tokens=256, `chat_gsm8k_50` max_tokens=5000, `temperature=0.0`, `enable_thinking=False`, Newcombe-Wilson non-inferiority margin=-5.0 pp. Cap hits (`stop_reason == "length"`) reflect generation-budget exhaustion and do not necessarily imply a missing answer. These are small task-specific controls (40 IF + 50 GSM per size); per-size non-inferiority is reported separately for IF, GSM, and Combined.*

| Size | Model / Edit | Custom-IF-40 (Cap) | Chat-GSM8K (Cap) | Combined | Δ vs Instruct ($p$, Comb NI; IF/GSM NI) |
| :--- | :--- | ---: | ---: | ---: | :---: |
| Qwen3.5-0.8B | `instruct` | 70.0% (4/40) | 60.0% (7/50) | 64.4% | *(baseline)* |
| Qwen3.5-0.8B | `base` | 47.5% (4/40) | 58.0% (9/50) | 53.3% | -11.1% ($p=0.052$, NI:No; IF:N/GSM:N) |
| Qwen3.5-0.8B | `tv_global_0.85` | 67.5% (2/40) | 50.0% (6/50) | 57.8% | -6.7% ($p=0.109$, NI:No; IF:N/GSM:N) |
| Qwen3.5-0.8B | `tv_mlp_0.75` | 62.5% (1/40) | 54.0% (5/50) | 57.8% | -6.7% ($p=0.146$, NI:No; IF:N/GSM:N) |
| Qwen3.5-0.8B | `tv_asym_fa1.10_mlp0.75_dn0.80` | 62.5% (2/40) | 56.0% (5/50) | 58.9% | -5.6% ($p=0.125$, NI:No; IF:N/GSM:N) |
| Qwen3.5-2B | `instruct` | 67.5% (0/40) | 76.0% (2/50) | 72.2% | *(baseline)* |
| Qwen3.5-2B | `base` | 67.5% (6/40) | 70.0% (6/50) | 68.9% | -3.3% ($p=0.678$, NI:No; IF:N/GSM:N) |
| Qwen3.5-2B | `tv_global_0.85` | 70.0% (1/40) | 84.0% (2/50) | 77.8% | +5.6% ($p=0.267$, NI:Yes; IF:N/GSM:N) |
| Qwen3.5-2B | `tv_mlp_0.75` | 72.5% (0/40) | 84.0% (2/50) | 78.9% | +6.7% ($p=0.180$, NI:Yes; IF:N/GSM:N) |
| Qwen3.5-2B | `tv_asym_fa1.10_mlp0.75_dn0.80` | 77.5% (0/40) | 84.0% (2/50) | 81.1% | +8.9% ($p=0.096$, NI:Yes; IF:Y/GSM:N) |
| Qwen3.5-4B | `instruct` | 85.0% (0/40) | 96.0% (1/50) | 91.1% | *(baseline)* |
| Qwen3.5-4B | `base` | 82.5% (2/40) | 94.0% (3/50) | 88.9% | -2.2% ($p=0.754$, NI:No; IF:N/GSM:N) |
| Qwen3.5-4B | `tv_global_0.85` | 85.0% (0/40) | 92.0% (0/50) | 88.9% | -2.2% ($p=0.625$, NI:No; IF:N/GSM:N) |
| Qwen3.5-4B | `tv_mlp_0.75` | 92.5% (0/40) | 92.0% (0/50) | 92.2% | +1.1% ($p=1.000$, NI:No; IF:Y/GSM:N) |
| Qwen3.5-4B | `tv_asym_fa1.10_mlp0.75_dn0.80` | 90.0% (0/40) | 92.0% (0/50) | 91.1% | +0.0% ($p=1.000$, NI:No; IF:N/GSM:N) |
| Qwen3.5-9B | `instruct` | 87.5% (0/40) | 96.0% (0/50) | 92.2% | *(baseline)* |
| Qwen3.5-9B | `base` | 62.5% (2/40) | 98.0% (0/50) | 82.2% | -10.0% ($p=0.049$, NI:No; IF:N/GSM:N) |
| Qwen3.5-9B | `tv_global_0.85` | 87.5% (0/40) | 96.0% (0/50) | 92.2% | +0.0% ($p=1.000$, NI:No; IF:N/GSM:N) |
| Qwen3.5-9B | `tv_mlp_0.75` | 85.0% (1/40) | 96.0% (1/50) | 91.1% | -1.1% ($p=1.000$, NI:No; IF:N/GSM:N) |
| Qwen3.5-9B | `tv_asym_fa1.10_mlp0.75_dn0.80` | 90.0% (1/40) | 94.0% (1/50) | 92.2% | +0.0% ($p=1.000$, NI:No; IF:N/GSM:N) |

## 6. Bounded DEV Batch-Size Numerical Sensitivity (`bs_run` vs `bs=1` Reference)

*Frozen DEV slice (64 items per benchmark across ARC-C, MMLU-Pro, HellaSwag, and WinoGrande) comparing actual run batch sizes against `bs=1` on both unedited Instruct and the DEV-selected edit (`tv_asym_fa1.10_mlp0.75_dn0.80`).*

| Size | Model | Batch (MC/MMLU/WG) | ARC-C Flips (Max ΔScore) | MMLU-Pro Flips (Max ΔScore) | HellaSwag Flips (Max ΔScore) | WinoGrande Flips (Max ΔScore) | DEV ΔAcc Drift (pp) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| Qwen3.5-0.8B | `instruct` | 32/16/1 | 0/64 (0.095) | 4/64 (0.371) | 0/64 (0.036) | 0/64 (0.000) | +0.000 |
| Qwen3.5-0.8B | `tv_asym_fa1.10_mlp0.75_dn0.80` | 32/16/1 | 0/64 (0.180) | 3/64 (0.262) | 0/64 (0.072) | 0/64 (0.000) | +0.000 |
| Qwen3.5-2B | `instruct` | 32/16/1 | 0/64 (0.184) | 2/64 (0.416) | 1/64 (0.034) | 0/64 (0.000) | +0.781 |
| Qwen3.5-2B | `tv_asym_fa1.10_mlp0.75_dn0.80` | 32/16/1 | 1/64 (0.199) | 3/64 (0.533) | 0/64 (0.058) | 0/64 (0.000) | +0.391 |
| Qwen3.5-4B | `instruct` | 24/12/1 | 1/64 (0.259) | 1/64 (0.232) | 0/64 (0.031) | 0/64 (0.000) | -0.391 |
| Qwen3.5-4B | `tv_asym_fa1.10_mlp0.75_dn0.80` | 24/12/1 | 0/64 (0.311) | 2/64 (0.331) | 0/64 (0.035) | 0/64 (0.000) | +0.391 |
| Qwen3.5-9B | `instruct` | 16/8/1 | 0/64 (0.134) | 0/64 (0.311) | 0/64 (0.035) | 0/64 (0.000) | +0.000 |
| Qwen3.5-9B | `tv_asym_fa1.10_mlp0.75_dn0.80` | 16/8/1 | 0/64 (0.230) | 1/64 (0.327) | 1/64 (0.029) | 0/64 (0.000) | +0.000 |

### Paired DEV Edit-Benefit Drift (`Δ(edit − instruct)` at `bs_run` minus `bs=1`)

| Size | DEV Δ(edit−inst) @ `bs=1` | DEV Δ(edit−inst) @ `bs_run` | Edit-Benefit Drift (`bs_run − bs=1`) | Per-Benchmark Drift (ARC / MMLU / HS / WG, pp) |
| :--- | ---: | ---: | ---: | :---: |
| Qwen3.5-0.8B | +0.391 pp | +0.391 pp | **+0.000 pp** | +0.00 / +0.00 / +0.00 / +0.00 |
| Qwen3.5-2B | +1.562 pp | +1.172 pp | **-0.391 pp** | +1.56 / -1.56 / -1.56 / +0.00 |
| Qwen3.5-4B | +0.781 pp | +1.562 pp | **+0.781 pp** | +0.00 / +3.12 / +0.00 / +0.00 |
| Qwen3.5-9B | +0.391 pp | +0.391 pp | **+0.000 pp** | +0.00 / -1.56 / +1.56 / +0.00 |

*Interpretation: Real BF16 batching differences occur on batched MC/MMLU paths (most notably MMLU-Pro near-ties/ties, producing a `+0.781 pp` DEV edit-benefit drift at 4B and `−0.391 pp` at 2B). These DEV figures cannot be applied as corrections to TEST outcomes and prevent claiming full-benchmark numerical invariance without direct `bs=1` TEST verification.*


## 7. Frozen-Edit Full 3-Path `bs=1` TEST Verification (Original Batched vs Exact `bs=1`)

*Frozen unedited Instruct and DEV-selected edit (`tv_asym_fa1.10_mlp0.75_dn0.80`; no new DEV selection) evaluated at exact `bs=1` on all three previously batched TEST paths (ARC-C [1,172], MMLU-Pro [700], HellaSwag [600]), combined with provenance-verified reused single-item WinoGrande (`wg_bs=1`, 1,000), GSM8K (100), and WikiText-2 (100 chunks) from `v2_uniform`.*

| Size | Orig Batched ΔAcc (95% CI, Holm $p$) | Exact `bs=1` ΔAcc (95% CI, Holm $p$) | Drift (`orig − bs=1`) | Flag Flips (Inst / Edit) | Per-Bench Drift (ARC / MMLU / HS, pp) |
| :--- | :---: | :---: | ---: | :---: | :---: |
| Qwen3.5-0.8B | **+1.43%** [+0.67, +2.18] ($p_H=0.0011$) | **+1.37%** [+0.62, +2.13] ($p_H=0.0013$) | +0.056 pp | 29 / 25 | +0.085 / -0.286 / +0.500 |
| Qwen3.5-2B | **+1.29%** [+0.59, +1.99] ($p_H=0.0011$) | **+1.51%** [+0.81, +2.24] ($p_H=0.0001$) | -0.224 pp | 18 / 18 | -0.427 / -0.714 / +0.333 |
| Qwen3.5-4B | **+0.78%** [+0.14, +1.40] ($p_H=0.0351$) | **+0.92%** [+0.31, +1.54] ($p_H=0.0069$) | -0.140 pp | 14 / 25 | +0.171 / -1.286 / +0.333 |
| Qwen3.5-9B | **+0.17%** [-0.42, +0.76] ($p_H=0.6427$) | **+0.22%** [-0.36, +0.81] ($p_H=0.5123$) | -0.056 pp | 13 / 19 | +0.427 / -0.429 / -0.667 |

- **Original batched paired slope (5,000 draws; seed 42):** `-1.224 pp/10×`, 95% CI `[-2.108, -0.354]` (SE `0.450`)
- **Exact `bs=1` paired slope (5,000 draws; seed 42):** `-1.140 pp/10×`, 95% CI `[-1.997, -0.299]` (SE `0.444`)
- **Slope difference (`orig − bs=1`):** `-0.0840 pp/10×`

