# Qwen3.5 Weight-Space Programming Scaling Study (Untouched TEST Results)

## 1. Pre-Edit Structural & Spectral Predictors

| Model | Layers (Lin/FA) | Hidden | $d/L$ | MLP `down_proj` erank/d | DeltaNet `out_proj` erank/d | FullAttn `o_proj` erank/d | Late Plateau Cos | TEST Base Micro Acc | TEST Base WT2 PPL |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B (base) | 24 (18/6) | 1024 | 42.7 | 0.7475 | 0.642 | 0.5613 | 0.8894 | 45.61% | 17.691 |
| Qwen3.5-0.8B (inst) | 24 (18/6) | 1024 | 42.7 | 0.7476 | 0.6415 | 0.5609 | 0.8953 | 42.83% | 23.194 |
| Qwen3.5-2B (base) | 24 (18/6) | 2048 | 85.3 | 0.7586 | 0.5236 | 0.4208 | 0.8891 | 53.30% | 13.293 |
| Qwen3.5-2B (inst) | 24 (18/6) | 2048 | 85.3 | 0.7583 | 0.5228 | 0.4203 | 0.8947 | 49.58% | 15.760 |
| Qwen3.5-4B (base) | 32 (24/8) | 2560 | 80.0 | 0.7865 | 0.6075 | 0.5705 | 0.9132 | 62.21% | 10.514 |
| Qwen3.5-4B (inst) | 32 (24/8) | 2560 | 80.0 | 0.7864 | 0.6072 | 0.5703 | 0.9175 | 60.67% | 12.537 |
| Qwen3.5-9B (base) | 32 (24/8) | 4096 | 128.0 | 0.7698 | 0.4909 | 0.4576 | 0.9336 | 65.26% | 8.884 |
| Qwen3.5-9B (inst) | 32 (24/8) | 4096 | 128.0 | 0.7696 | 0.4907 | 0.4576 | 0.9369 | 64.47% | 10.421 |

## 2. Out-of-Sample TEST Impact by Intervention Family (Selected Strictly on DEV)

*Note: `Deployable?` indicates whether a selector with an explicit `no_edit` option and hard `ΔWT2 ≤ +0.50` guard would deploy the edit vs retain the original model.*

| Model | Family | Selected Edit | Deployable? | TEST Δ Acc | 95% CI | ERR (%) | McNemar $p$ (Holm) | Flips (+/−) | TEST Δ WT2 PPL (z) |
| :--- | :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | ---: |
| Qwen3.5-0.8B (base) | `residual_gain` | `mlp_all_x0.94` | Yes | -0.25% | [-0.87, +0.34] | -0.46% | 0.4635 (1.000) | +55/−64 | +0.1071 (+8.5) |
| Qwen3.5-0.8B (base) | `attn_decay` | `q_norm_all_x1.15` | Yes | -0.11% | [-0.73, +0.48] | -0.21% | 0.7770 (1.000) | +54/−58 | +0.0464 (+4.0) |
| Qwen3.5-0.8B (base) | `spectral` | `SPEC_deltanet_Q4_p0.94` | No (`no_edit`) | -0.34% | [-0.78, +0.08] | -0.62% | 0.1686 (1.000) | +26/−38 | +0.0134 (+4.1) |
| Qwen3.5-0.8B (base) | `rys` | `RYS_blk2_L8_11` | No (`no_edit`) | -0.98% | [-2.02, +0.11] | -1.80% | 0.0702 (1.000) | +159/−194 | +0.8563 (+22.3) |
| Qwen3.5-0.8B (inst) | `residual_gain` | `deltanet_all_x0.90` | Yes | -0.42% | [-1.23, +0.39] | -0.73% | 0.3442 (1.000) | +102/−117 | +0.0401 (+1.0) |
| Qwen3.5-0.8B (inst) | `attn_decay` | `deltanet_Alog_all_-0.25` | Yes | +0.08% | [-0.56, +0.70] | +0.15% | 0.8581 (1.000) | +64/−61 | +0.0850 (+4.3) |
| Qwen3.5-0.8B (inst) | `spectral` | `SPEC_deltanet_Q4_p0.94` | Yes | +0.11% | [-0.31, +0.53] | +0.20% | 0.6940 (1.000) | +31/−27 | +0.0371 (+8.4) |
| Qwen3.5-0.8B (inst) | `rys` | `RYS_blk3_L12_15` | No (`no_edit`) | -1.76%* | [-2.91, -0.62] | -3.08% | 0.0032 (0.102) | +190/−253 | +3.6078 (+44.7) |
| Qwen3.5-2B (base) | `residual_gain` | `full_attn_late_x1.10` | Yes | -0.08% | [-0.50, +0.34] | -0.18% | 0.7982 (1.000) | +29/−32 | +0.0206 (+5.0) |
| Qwen3.5-2B (base) | `attn_decay` | `deltanet_Alog_all_-0.10` | Yes | -0.17% | [-0.62, +0.28] | -0.36% | 0.5560 (1.000) | +33/−39 | -0.0049 (-1.4) |
| Qwen3.5-2B (base) | `spectral` | `SPEC_mlp_Q4_p0.94` | Yes | -0.25% | [-0.67, +0.17] | -0.54% | 0.2976 (1.000) | +25/−34 | +0.0228 (+6.7) |
| Qwen3.5-2B (base) | `rys` | `RYS_blk2_L8_11` | No (`no_edit`) | -0.78% | [-1.82, +0.25] | -1.68% | 0.1442 (1.000) | +157/−185 | +0.6697 (+25.4) |
| Qwen3.5-2B (inst) | `residual_gain` | `full_attn_all_x0.90` | Yes | -0.03% | [-0.62, +0.53] | -0.06% | 1.0000 (1.000) | +57/−58 | -0.0444 (-3.0) |
| Qwen3.5-2B (inst) | `attn_decay` | `deltanet_Alog_all_-0.25` | Yes | +0.17% | [-0.36, +0.70] | +0.33% | 0.6101 (1.000) | +51/−45 | -0.0719 (-7.4) |
| Qwen3.5-2B (inst) | `spectral` | `SPEC_mlp_Q4_p0.94` | Yes | +0.00% | [-0.39, +0.39] | +0.00% | 1.0000 (1.000) | +26/−26 | +0.0857 (+14.3) |
| Qwen3.5-2B (inst) | `rys` | `RYS_blk2_L8_11` | No (`no_edit`) | -1.65%* | [-2.72, -0.59] | -3.28% | 0.0036 (0.110) | +169/−228 | +2.1775 (+20.4) |
| Qwen3.5-4B (base) | `residual_gain` | `full_attn_late_x1.10` | Yes | +0.08% | [-0.31, +0.48] | +0.22% | 0.7798 (1.000) | +27/−24 | +0.0046 (+1.6) |
| Qwen3.5-4B (base) | `attn_decay` | `q_norm_all_x1.15` | Yes | -0.06% | [-0.50, +0.39] | -0.15% | 0.9036 (1.000) | +33/−35 | +0.0207 (+4.6) |
| Qwen3.5-4B (base) | `spectral` | `SPEC_mlp_Q4_p0.94` | Yes | -0.22% | [-0.62, +0.14] | -0.59% | 0.3020 (1.000) | +19/−27 | +0.0209 (+6.3) |
| Qwen3.5-4B (base) | `rys` | `RYS_blk3_L12_15` | No (`no_edit`) | -0.50% | [-1.34, +0.34] | -1.33% | 0.2684 (1.000) | +109/−127 | +0.3024 (+20.7) |
| Qwen3.5-4B (inst) | `residual_gain` | `final_norm_x0.92` | Yes | -0.06% | [-0.39, +0.28] | -0.14% | 0.8746 (1.000) | +19/−21 | -0.1068 (-7.6) |
| Qwen3.5-4B (inst) | `attn_decay` | `deltanet_Alog_all_-0.25` | Yes | +0.08% | [-0.45, +0.62] | +0.21% | 0.8341 (1.000) | +47/−44 | -0.0325 (-2.5) |
| Qwen3.5-4B (inst) | `spectral` | `LASER_deltanet_Q4_k0.80` | Yes | +0.14% | [-0.28, +0.59] | +0.36% | 0.6029 (1.000) | +32/−27 | +0.0082 (+1.2) |
| Qwen3.5-4B (inst) | `rys` | `RYS_blk3_4_L12_19` | No (`no_edit`) | -1.88%* | [-2.83, -0.95] | -4.77% | 0.0001 (0.003) | +107/−174 | +0.9830 (+19.0) |
| Qwen3.5-9B (base) | `residual_gain` | `deltanet_late_x1.10` | No (`no_edit`) | -0.17% | [-0.56, +0.22] | -0.48% | 0.4885 (1.000) | +23/−29 | +0.0165 (+5.6) |
| Qwen3.5-9B (base) | `attn_decay` | `q_norm_all_x0.92` | No (`no_edit`) | -0.34% | [-0.76, +0.08] | -0.97% | 0.1409 (1.000) | +22/−34 | +0.0158 (+5.6) |
| Qwen3.5-9B (base) | `spectral` | `SPEC_deltanet_Q4_p0.94` | No (`no_edit`) | -0.11% | [-0.45, +0.20] | -0.32% | 0.6177 (1.000) | +16/−20 | +0.0038 (+2.4) |
| Qwen3.5-9B (base) | `rys` | `RYS_blk3_L12_15` | No (`no_edit`) | -1.40%* | [-2.35, -0.45] | -4.03% | 0.0038 (0.114) | +119/−169 | +0.3146 (+17.4) |
| Qwen3.5-9B (inst) | `residual_gain` | `full_attn_all_x1.10` | Yes | +0.17% | [-0.31, +0.64] | +0.47% | 0.5666 (1.000) | +41/−35 | -0.0326 (-2.8) |
| Qwen3.5-9B (inst) | `attn_decay` | `q_norm_all_x0.92` | Yes | -0.28% | [-0.70, +0.11] | -0.79% | 0.2203 (1.000) | +22/−32 | -0.0369 (-6.3) |
| Qwen3.5-9B (inst) | `spectral` | `SPEC_mlp_Q4_p1.06` | Yes | -0.08% | [-0.48, +0.28] | -0.24% | 0.7660 (1.000) | +21/−24 | -0.0248 (-7.2) |
| Qwen3.5-9B (inst) | `rys` | `RYS_blk4_L16_19` | No (`no_edit`) | -1.57%* | [-2.46, -0.70] | -4.41% | 0.0005 (0.016) | +97/−153 | +1.2452 (+22.3) |

## 3. Family 5: Base → Instruct Weight Diff & Task-Vector Scaling (with Explicit Base Control)

| Size | Rel `||dW||/||W||` (DN / FA / MLP) | Base Acc | Inst Acc | Edited Inst Acc (`Edit`) | Δ vs Inst (95% CI) | McNemar $p$ (Fam Holm / Global) | TEST Δ WT2 PPL |
| :--- | :---: | ---: | ---: | :--- | :---: | :---: | ---: |
| Qwen3.5-0.8B | 0.0336 / 0.0377 / 0.0835 | 45.61% | 42.83% | **44.04%** (`tv_global_0.85`) | **+1.20%** [+0.53, +1.88] | 0.0006 (0.0019 / 0.021) | -2.3372 (-10.1%) |
| Qwen3.5-2B | 0.0388 / 0.0398 / 0.0894 | 53.30% | 49.58% | **50.87%** (`tv_asym_fa1.10_mlp0.75_dn0.80`) | **+1.29%** [+0.62, +1.99] | 0.0003 (0.0014 / 0.012) | -1.2248 (-7.8%) |
| Qwen3.5-4B | 0.0326 / 0.0350 / 0.0754 | 62.21% | 60.67% | **61.34%** (`tv_mlp_0.75`) | **+0.67%** [+0.14, +1.20] | 0.0160 (0.0320 / 0.465) | -0.9587 (-7.6%) |
| Qwen3.5-9B | 0.0275 / 0.0273 / 0.0597 | 65.26% | 64.47% | **64.53%** (`tv_asym_fa1.10_mlp0.75_dn0.80`) | **+0.06%** [-0.50, +0.64] | 0.9241 (0.9241 / 1.000) | -0.9683 (-9.3%) |

## 4. Log-Scale Scaling Trends (Descriptive OLS Regression-Residual Intervals; Slope per 10× Params)

*Note: OLS SE & 95% $t$-CI are descriptive regression-residual intervals and do not model cross-size question pairing or DEV-selection variability. When paired raw flags exist in `artifacts/`, a question-paired stratified bootstrap CI is reported below.*

| Scaling Quantity | Data Points (0.8B → 9B) | Slope ± SE | Descriptive 95% $t$-CI | Pearson $r$ |
| :--- | :--- | ---: | :---: | ---: |
| Base RYS TEST ΔWT2 PPL | +0.856, +0.670, +0.302, +0.315 | -0.572 ± 0.154 | [-1.233, +0.089] | -0.935 |
| Base Late Plateau Cosine | 0.8894, 0.8891, 0.9132, 0.9336 | +0.0445 ± 0.0126 | [-0.0097, +0.0987] | +0.928 |
| Instruct RYS TEST ΔWT2 PPL | +3.608, +2.178, +0.983, +1.245 | -2.408 ± 0.792 | [-5.816, +0.999] | -0.907 |
| Task-Vector TEST ΔAcc (pp) | +1.20%, +1.29%, +0.67%, +0.06% | -1.15 pp ± 0.39 | [-2.82, +0.52] | -0.903 |
| Base→Inst MLP `||dW||/||W||` (%) | 8.35%, 8.94%, 7.54%, 5.97% | -2.40% ± 1.13 | [-7.27, +2.47] | -0.832 |

Paired task-vector bootstrap unavailable: missing raw artifact for 0.8B. Rerun with matching raw artifacts and manifests.

