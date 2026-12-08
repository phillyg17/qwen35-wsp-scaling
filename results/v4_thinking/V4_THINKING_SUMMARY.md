# Part 2 — first batch: math, instruction following and coding

> **Corrected primary scores (December 7, 2026).** Capped or unclosed responses count as incorrect. All statistics below were recomputed from the unchanged generations. See [the correction record](PRESENTATION_REVIEW.md#scoring-correction) and [archived grader-score summaries](recorded_scores/README.md).

- **Protocol:** v2.0 (Option A full pools, 32K standard budget, vLLM BF16) (`results/v4_thinking/PROTOCOL.md`, committed prior to Option A inference at commit `9017111`)
- **Hardware / Backend:** `NVIDIA A100-SXM4-80GB`, `vLLM 0.34.0`, `PyTorch 2.14.0+cu130`, native `bfloat16`, `--language-model-only`, `max_model_len=36864`, `max_tokens=32768`, `temp=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=42`
- **Frozen Edit (Zero DEV Search):** `tv_asym_fa1.10_mlp0.75_dn0.80` (`DeltaNet=0.80`, `FullAttn=1.10`, `MLP=0.75`, `Other LM=0.85`; vision/MTP untouched)
- **Benchmarks (100% of disjoint Option A final pools = `1,151` items/size × `4` sizes × `4` conditions = `18,416` generations):** `480` MATH-500 (`math-verify 0.9.0`), `521` Official Google IFEval (strict prompt-level primary), `150` EvalPlus HumanEval+ (`base+plus` Pass@1)

---

## 1. Primary 2×2 Results & 24-Test Holm-Bonferroni Family

Primary family (`24` tests, family-wise `α = 0.05`): all `12` `(size × benchmark)` tests of `edit_gain_on` (exact McNemar) and all `12` tests of `mode_interaction = edit_gain_on - edit_gain_off` (paired sign-flip permutation, `50,000` resamples). `95%` CIs are nominal, not multiplicity-adjusted, paired item-bootstrap (`10,000` resamples); `*` marks `p_holm < 0.05`.

| Size | Benchmark (`n`) | `off`: Inst → Edit | `gain_off` [95% CI] | `on`: Inst → Edit | **`gain_on` [95% CI]** (`p_holm`) | **`interaction (on - off)` [95% CI]** (`p_holm`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | MATH-500 (`480`) | `51.9% → 48.8%` | `-3.12` `[-7.71, +1.25]` | `18.5% → 31.0%` | **`+12.50*`** `[+9.17, +16.04]` (`3.177e-11`) | **`+15.62*`** `[+10.21, +21.25]` (`0.00044`) |
| **0.8B** | Official IFEval (`521`) | `48.2% → 50.1%` | `+1.92` `[-2.11, +5.95]` | `56.0% → 59.7%` | **`+3.65`** `[-0.96, +8.45]` (`1`) | **`+1.73`** `[-4.41, +7.87]` (`1`) |
| **0.8B** | HumanEval+ (`150`) | `16.0% → 17.3%` | `+1.33` `[-3.33, +6.00]` | `14.0% → 22.7%` | **`+8.67`** `[+2.00, +16.00]` (`0.4824`) | **`+7.33`** `[-0.67, +15.33]` (`1`) |
| **2B** | MATH-500 (`480`) | `80.4% → 81.2%` | `+0.83` `[-2.92, +4.58]` | `63.3% → 75.6%` | **`+12.29*`** `[+8.96, +15.62]` (`9.228e-12`) | **`+11.46*`** `[+6.46, +16.25]` (`0.00084`) |
| **2B** | Official IFEval (`521`) | `63.3% → 62.8%` | `-0.58` `[-4.41, +3.26]` | `80.8% → 79.1%` | **`-1.73`** `[-5.37, +1.92]` (`1`) | **`-1.15`** `[-6.33, +4.03]` (`1`) |
| **2B** | HumanEval+ (`150`) | `41.3% → 41.3%` | `+0.00` `[-6.00, +6.00]` | `55.3% → 59.3%` | **`+4.00`** `[-4.67, +13.33]` (`1`) | **`+4.00`** `[-6.67, +14.67]` (`1`) |
| **4B** | MATH-500 (`480`) | `96.2% → 95.4%` | `-0.83` `[-2.71, +1.04]` | `94.6% → 95.6%` | **`+1.04`** `[-0.42, +2.71]` (`1`) | **`+1.88`** `[-0.62, +4.38]` (`1`) |
| **4B** | Official IFEval (`521`) | `78.1% → 79.7%` | `+1.54` `[-1.92, +4.99]` | `89.6% → 89.4%` | **`-0.19`** `[-2.69, +2.30]` (`1`) | **`-1.73`** `[-5.95, +2.50]` (`1`) |
| **4B** | HumanEval+ (`150`) | `76.7% → 74.0%` | `-2.67` `[-8.67, +3.33]` | `82.7% → 88.0%` | **`+5.33`** `[+0.00, +10.67]` (`1`) | **`+8.00`** `[+0.00, +16.00]` (`1`) |
| **9B** | MATH-500 (`480`) | `97.7% → 97.9%` | `+0.21` `[-1.46, +1.88]` | `97.5% → 97.3%` | **`-0.21`** `[-1.46, +1.25]` (`1`) | **`-0.42`** `[-2.50, +1.67]` (`1`) |
| **9B** | Official IFEval (`521`) | `82.0% → 83.5%` | `+1.54` `[-1.54, +4.41]` | `90.8% → 91.9%` | **`+1.15`** `[-1.15, +3.45]` (`1`) | **`-0.38`** `[-3.84, +3.07]` (`1`) |
| **9B** | HumanEval+ (`150`) | `83.3% → 79.3%` | `-4.00` `[-9.33, +1.33]` | `85.3% → 90.7%` | **`+5.33`** `[+0.00, +10.67]` (`1`) | **`+9.33`** `[+1.33, +18.00]` (`0.7334`) |

### Equal-Benchmark-Weight (`1/3` each) & Item-Weighted Composite Gains

| Size | Composite `gain_off` (Eq-Wt) | Composite `gain_on` (Eq-Wt) | Composite `interaction` (Eq-Wt) | Composite `gain_on` (Item-Wt) |
| :--- | :---: | :---: | :---: | :---: |
| **0.8B** | `+0.04 pp` `[-2.47, +2.59]` | **`+8.27 pp`** `[+5.24, +11.30]` | **`+8.23 pp`** `[+4.26, +12.15]` | `+7.99 pp` `[+5.21, +10.69]` |
| **2B** | `+0.09 pp` `[-2.73, +2.79]` | **`+4.85 pp`** `[+1.38, +8.32]` | **`+4.77 pp`** `[+0.45, +9.16]` | `+4.87 pp` `[+2.35, +7.30]` |
| **4B** | `-0.65 pp` `[-2.95, +1.69]` | **`+2.06 pp`** `[-0.01, +4.19]` | **`+2.72 pp`** `[-0.48, +5.95]` | `+1.04 pp` `[-0.43, +2.61]` |
| **9B** | `-0.75 pp` `[-2.81, +1.27]` | **`+2.09 pp`** `[+0.11, +4.09]` | **`+2.84 pp`** `[-0.08, +5.81]` | `+1.13 pp` `[-0.26, +2.52]` |

---

## 2. Scaling Slopes (`pp / 10×` Parameters, Question-Paired Benchmark-Stratified Bootstrap)

| Target | `thinking=off` Slope `[95% CI]` | `thinking=on` Slope `[95% CI]` | `mode_interaction` Slope `[95% CI]` |
| :--- | :---: | :---: | :---: |
| **MATH-500** | `+2.56` `[-1.84, +7.05]` | `-13.97` `[-17.33, -10.65]` | `-16.54` `[-22.08, -11.12]` |
| **Official IFEval** | `+0.15` `[-4.47, +4.86]` | `-1.93` `[-6.40, +2.56]` | `-2.08` `[-8.70, +4.39]` |
| **HumanEval+** | `-5.36` `[-11.62, +1.11]` | `-2.68` `[-11.22, +5.53]` | `+2.67` `[-8.51, +13.57]` |
| **Equal-Benchmark-Weight Composite** | `-0.88` `[-3.93, +2.17]` | `-6.20` `[-9.55, -2.81]` | `-5.32` `[-10.10, -0.62]` |
| Item-Weighted Composite (sensitivity) | `+0.44` `[-2.48, +3.38]` | `-7.05` `[-9.75, -4.29]` | `-7.49` `[-11.54, -3.52]` |

---

## 3. Official IFEval Non-Inferiority Check (Prespecified Margin: `-4.0 pp`) & Secondary Metrics

| Size | Mode | Strict Prompt `gain` | Paired 95% CI (Boot / Newcombe) | NI `> -4.0 pp`? | Loose Prompt (Inst → Edit) | Strict Inst (Inst → Edit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | `off` | `+1.92 pp` | `[-2.11, +5.95]` / `[-2.24, +6.07]` | **PASS** | `53.2% → 54.5%` | `59.4% → 60.0%` |
| **0.8B** | `on` | `+3.65 pp` | `[-0.96, +8.45]` / `[-1.13, +8.39]` | **PASS** | `58.5% → 62.8%` | `60.6% → 64.1%` |
| **2B** | `off` | `-0.58 pp` | `[-4.41, +3.26]` / `[-4.36, +3.22]` | INCONCLUSIVE | `67.6% → 66.4%` | `71.7% → 72.4%` |
| **2B** | `on` | `-1.73 pp` | `[-5.37, +1.92]` / `[-5.46, +2.00]` | INCONCLUSIVE | `83.9% → 81.2%` | `85.7% → 83.0%` |
| **4B** | `off` | `+1.54 pp` | `[-1.92, +4.99]` / `[-1.90, +4.98]` | **PASS** | `81.8% → 83.5%` | `84.6% → 85.4%` |
| **4B** | `on` | `-0.19 pp` | `[-2.69, +2.30]` / `[-2.86, +2.47]` | **PASS** | `92.1% → 91.7%` | `91.6% → 92.2%` |
| **9B** | `off` | `+1.54 pp` | `[-1.54, +4.41]` / `[-1.47, +4.55]` | **PASS** | `86.8% → 86.6%` | `87.4% → 88.5%` |
| **9B** | `on` | `+1.15 pp` | `[-1.15, +3.45]` / `[-1.24, +3.59]` | **PASS** | `93.1% → 94.6%` | `93.3% → 94.2%` |

---

## 4. Descriptive completion and output-length breakdown (`thinking=on`)

Separates total `gain_on` into: (a) items where **both** models terminated cleanly (`thinking_closed=True` and `hit_cap=False`), vs. (b) items rescued from or pushed into 32K cap / unclosed-thinking failures, alongside token-usage and repetition telemetry. The final contribution covers items incomplete in both conditions. These four contributions sum to the primary-score gain (up to rounding); this is an outcome-defined description, not a causal mechanism.

| Size | Benchmark | 32K Cutoffs (Inst → Edit) | Unclosed `<think>` | Rep Flags | Mean Total Output Tokens (Inst → Edit, `%Δ`) | Jointly Clean `n` | Cond. Acc on Clean (Inst → Edit, `Δ`) | Contrib: Both Clean / Newly Clean / Newly Incomplete / Both Incomplete |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | MATH-500 | `391 → 327` | `383 → 323` | `423 → 366` | `29472 → 26674` (`-9.5%`) | `81/480` | `100.0% → 98.8%` (`-1.23 pp`) | `-0.21 / +14.37 / -1.67 / +0.00 pp` |
| **0.8B** | Official IFEval | `87 → 60` | `82 → 56` | `286 → 252` | `9221 → 7623` (`-17.3%`) | `406/521` | `68.7% → 68.7%` (`+0.00 pp`) | `+0.00 / +6.14 / -2.50 / +0.00 pp` |
| **0.8B** | HumanEval+ | `42 → 55` | `42 → 55` | `68 → 102` | `11307 → 16950` (`+49.9%`) | `74/150` | `24.3% → 32.4%` (`+8.11 pp`) | `+4.00 / +6.67 / -2.00 / +0.00 pp` |
| **2B** | MATH-500 | `174 → 111` | `168 → 105` | `239 → 195` | `19412 → 15932` (`-17.9%`) | `300/480` | `99.3% → 99.0%` (`-0.33 pp`) | `-0.21 / +13.75 / -1.25 / +0.00 pp` |
| **2B** | Official IFEval | `21 → 29` | `21 → 28` | `226 → 194` | `6154 → 5935` (`-3.6%`) | `480/521` | `84.8% → 83.3%` (`-1.46 pp`) | `-1.34 / +2.30 / -2.69 / +0.00 pp` |
| **2B** | HumanEval+ | `6 → 7` | `6 → 7` | `45 → 50` | `4775 → 5868` (`+22.9%`) | `139/150` | `59.0% → 61.9%` (`+2.88 pp`) | `+2.67 / +2.00 / -0.67 / +0.00 pp` |
| **4B** | MATH-500 | `22 → 18` | `21 → 15` | `105 → 74` | `10232 → 8555` (`-16.4%`) | `453/480` | `99.3% → 99.6%` (`+0.22 pp`) | `+0.21 / +1.67 / -0.83 / +0.00 pp` |
| **4B** | Official IFEval | `14 → 10` | `14 → 10` | `214 → 171` | `5237 → 4344` (`-17.1%`) | `502/521` | `92.0% → 91.4%` (`-0.60 pp`) | `-0.58 / +1.34 / -0.96 / +0.00 pp` |
| **4B** | HumanEval+ | `0 → 0` | `0 → 0` | `77 → 96` | `4834 → 5706` (`+18.0%`) | `150/150` | `82.7% → 88.0%` (`+5.33 pp`) | `+5.33 / +0.00 / +0.00 / +0.00 pp` |
| **9B** | MATH-500 | `11 → 11` | `11 → 10` | `96 → 66` | `9285 → 7655` (`-17.6%`) | `464/480` | `99.8% → 99.6%` (`-0.22 pp`) | `-0.21 / +1.04 / -1.04 / +0.00 pp` |
| **9B** | Official IFEval | `9 → 4` | `9 → 4` | `199 → 168` | `4618 → 3854` (`-16.5%`) | `512/521` | `92.4% → 92.6%` (`+0.20 pp`) | `+0.19 / +0.96 / +0.00 / +0.00 pp` |
| **9B** | HumanEval+ | `0 → 0` | `0 → 0` | `14 → 8` | `1414 → 1190` (`-15.8%`) | `150/150` | `85.3% → 90.7%` (`+5.33 pp`) | `+5.33 / +0.00 / +0.00 / +0.00 pp` |

### HumanEval+ Base-Only vs. Augmented Base+Plus Pass@1 (`thinking=on`)

| Size | Base Pass@1 (Inst → Edit) | Augmented Base+Plus Pass@1 (Inst → Edit) |
| :--- | :---: | :---: |
| **0.8B** | `16.0% → 26.0%` (`+10.0 pp`) | `14.0% → 22.7%` (`+8.7 pp`) |
| **2B** | `61.3% → 64.0%` (`+2.7 pp`) | `55.3% → 59.3%` (`+4.0 pp`) |
| **4B** | `90.0% → 96.0%` (`+6.0 pp`) | `82.7% → 88.0%` (`+5.3 pp`) |
| **9B** | `92.0% → 94.7%` (`+2.7 pp`) | `85.3% → 90.7%` (`+5.3 pp`) |

---

## 5. How to read these results

This is the first batch of **Part 2**: math, instruction following and coding with thinking off and on. The [extension and combined results](V4_PART2_SUMMARY.md) add MMLU-Pro and GPQA. Part 1 of the study is the earlier completion evaluation culminating in v3.

1. **The strongest corrected gains are on small-model math.** The 0.8B and 2B MATH thinking-on gains and their on-minus-off interactions survive the 24-test Holm correction. Positive averages or unadjusted intervals elsewhere do not establish that every benchmark or size improves.
2. **Finishing an answer matters.** Small-model math gains coincide with fewer token-limit hits and unclosed thinking blocks. These are distinct from repetition flags. The clean-answer subset is defined by the outcomes, so its accuracy is descriptive, not evidence that the edit causes a particular reasoning mechanism.
3. **Coding is promising but uncertain.** HumanEval+ thinking-on gains are +8.67, +4.00, +5.33 and +5.33 pp. None survives the primary Holm correction. At 4B/9B neither checkpoint hits the cap, so those point estimates cannot be explained by changing cap-hit counts alone.
4. **Instruction following is not uniformly settled.** The per-cell −4 pp non-inferiority check passes at 0.8B, 4B and 9B in both modes. Both 2B comparisons remain inconclusive. Passing allows a bounded loss; it does not prove unchanged capability.
5. **The scaling result is descriptive.** The thinking-on three-benchmark slope is −6.20 pp per tenfold increase in size, with a nominal interval of [−9.55, −2.81]. Four checkpoints, one sampling seed and near-ceiling larger-model math scores do not establish a general scaling law.

The primary score requires a correct grader outcome, no token-cap hit and closed thinking. This correction removes credit from 23 first-batch outputs; all intervals, tests, non-inferiority decisions and summaries above were recomputed. Secondary IFEval and HumanEval metrics use the same completion eligibility. Raw grader outcomes remain preserved. The [review](PRESENTATION_REVIEW.md) documents verification scope and the limited batching check (8/10 item grades matched).
