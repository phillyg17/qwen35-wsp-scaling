# Fresh Evaluation Results Under the Locally Preregistered Protocol (`v3_preregistered`)

- **Preregistration:** `PREREGISTRATION.md` (SHA256 `0a0c3bff2a916d7c...`)
- **Frozen intervention:** `tv_asym_fa1.10_mlp0.75_dn0.80` (`alphas=[0.8, 1.1, 0.75, 0.85]`, zero DEV selection, `bs=1` reference across all paths)
- **Fresh zero-overlap suite:** `n = 2498` items (OpenBookQA, MMLU-Pro Fresh, HellaSwag Fresh, CommonsenseQA, GSM8K Fresh) + 100 WikiText-2 chunks new to this project's evaluation (`100..199`)

## 1. Per-Size Fresh Confirmation Outcomes (`bs=1` Reference)

| Size | Instruct Acc | `tv_asym` Acc | Δ Acc (95% Boot CI / Wilson CI) | McNemar $p$ (Holm $p$) | Flips (+/−) | WT2 Fresh Δ PPL (Chunks, $z$) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| Qwen3.5-0.8B | 33.19% | **34.87%** | **+1.68%** ([+0.84, +2.56] / [+0.82, +2.54]) | 0.000158 (0.000474) | +81/−39 | -2.591 (-11.8%, 100/100, $z=-34.9$) |
| Qwen3.5-2B | 40.47% | **42.47%** | **+2.00%** ([+1.20, +2.84] / [+1.16, +2.84]) | 3e-06 (1.2e-05) | +82/−32 | -1.332 (-8.6%, 100/100, $z=-29.0$) |
| Qwen3.5-4B | 52.96% | **53.92%** | **+0.96%** ([+0.20, +1.72] / [+0.20, +1.72]) | 0.0172 (0.0344) | +59/−35 | -1.186 (-9.7%, 100/100, $z=-23.8$) |
| Qwen3.5-9B | 56.65% | **56.41%** | **-0.24%** ([-0.92, +0.40] / [-0.92, +0.44]) | 0.561 (0.561) | +34/−40 | -0.976 (-9.6%, 100/100, $z=-20.6$) |

## 2. Preregistered Scaling Slope & Hypothesis Verdicts

- **H1 (Paired stratified scaling slope, 5,000 draws, seed 42):** `-1.921 pp/10×`, 95% CI `[-2.942, -0.909]` (SE `0.521`) → **CRITERION MET**
- **H2 (Holm-significant positive aggregate gain at 0.8B & 2B):** **CRITERION MET**
- **H3 (WT2 PPL improvement at all 4 scales; operational criterion, $z < -5$, >80/100 chunks):** **CRITERION MET**

*Descriptive benchmark slopes (pp/10×): openbookqa_fresh -3.485; mmlu_pro_fresh -0.898; hellaswag_fresh -0.248; commonsenseqa_fresh -3.899; gsm8k_fresh +0.541. Equal-weight macro slope: -1.598 pp/10×.*


## Interpretation and provenance limits


All three written operational criteria are met. H3 tests PPL improvement at each size, not scale-invariant effect magnitude. The locked preregistration is preserved unchanged.

No statistically significant 9B accuracy gain was detected. This is not evidence of an exactly zero effect or equivalence.

Fresh means no normalized prompt/question overlap with this project's earlier cached evaluations. It does not establish absence from model pretraining or semantic independence. The WikiText segment comes from the same corpus as the earlier evaluation.

The local file timeline is consistent with registration before split construction and evaluation; local timestamps and hashes do not provide independent timestamp authentication.

Historical runner/provenance caveat: the runner hash changed before 9B. The current implementation uses CPU-stream blending for the large model and permits baseline reuse. The earlier runner snapshot and any reused baseline's original execution provenance have not been recovered. This does not invalidate the verified arithmetic, but it limits execution reproducibility. See [PROVENANCE_FOLLOWUP.md](PROVENANCE_FOLLOWUP.md).