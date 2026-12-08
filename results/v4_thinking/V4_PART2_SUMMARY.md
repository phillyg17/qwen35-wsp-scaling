# Part 2 — extension and combined five-benchmark results

> **Corrected primary scores (December 7, 2026).** Capped or unclosed responses count as incorrect. All statistics below were recomputed from the unchanged generations. See [the correction record](PRESENTATION_REVIEW.md#scoring-correction) and [archived grader-score summaries](recorded_scores/README.md).

- **Protocol:** v4_thinking Part 2 Extension (MMLU-Pro Fresh 500 + GPQA Diamond 198, 32K standard, vLLM BF16) (`results/v4_thinking/PROTOCOL_PART2.md`, committed prior to extension inference at commit `2d3165d`)
- **Hardware / Software Stack:** `vLLM 0.34.0`, `PyTorch 2.14.0+cu130`, native `bfloat16`, `--language-model-only`, `max_model_len=36864`, `max_tokens=32768`, `temp=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=42`. `0.8B` (both checkpoints) and `2B | instruct` ran on `NVIDIA H100 NVL`; `2B | tv_asym`, `4B` (both), and `9B` (both) ran on `NVIDIA A100-SXM4-80GB` under identical software versions and protocol binding hashes.
- **Frozen Edit (Zero DEV Search):** `tv_asym_fa1.10_mlp0.75_dn0.80` (`DeltaNet=0.80`, `FullAttn=1.10`, `MLP=0.75`, `Other LM=0.85`; vision/MTP untouched)
- **Extension pools (`698` items/size × `4` sizes × `4` conditions = `11,168` generations):** `500` Fresh MMLU-Pro (`0` overlap with all `1,684` prior MMLU-Pro items, proportional across all 14 disciplines) + `198` GPQA Diamond (full benchmark, deterministic option shuffle `seed=20261206`). Combined with the first batch (`1,151` items/size, `18,416` gens): **`1,849` items/size = `29,584` total generations** across 5 benchmarks.

---

## 1. Extension Primary 2×2 Results & 16-Test Holm-Bonferroni Family

Primary extension family (`16` tests, family-wise `α = 0.05`; the first batch’s 24-test family remains unaltered): all `8` `(size × benchmark)` tests of `edit_gain_on` (exact two-sided McNemar) and all `8` tests of `mode_interaction = edit_gain_on - edit_gain_off` (paired sign-flip permutation, `50,000` resamples). `95%` CIs are nominal, not multiplicity-adjusted, paired item-bootstrap (`10,000` resamples); `*` marks `p_holm < 0.05`.

| Size | Benchmark (`n`) | `off`: Inst → Edit | `gain_off` [95% CI] | `on`: Inst → Edit | **`gain_on` [95% CI]** (`p_raw` / `p_holm`) | **`interaction (on - off)` [95% CI]** (`p_raw` / `p_holm`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | MMLU-Pro Fresh (`500`) | `34.8% → 37.4%` | `+2.60` `[-2.00, +7.20]` | `19.8% → 26.0%` | **`+6.20*`** `[+2.60, +10.20]` (`0.00215` / `0.0301`) | **`+3.60`** `[-2.40, +9.60]` (`0.267` / `1`) |
| **0.8B** | GPQA Diamond (`198`) | `29.3% → 28.8%` | `-0.51` `[-9.09, +8.08]` | `4.5% → 10.6%` | **`+6.06`** `[+1.52, +10.61]` (`0.0169` / `0.203`) | **`+6.57`** `[-3.03, +15.66]` (`0.21` / `1`) |
| **2B** | MMLU-Pro Fresh (`500`) | `57.0% → 58.6%` | `+1.60` `[-2.40, +5.80]` | `50.2% → 56.4%` | **`+6.20*`** `[+2.40, +10.00]` (`0.00192` / `0.0289`) | **`+4.60`** `[-1.00, +10.20]` (`0.125` / `1`) |
| **2B** | GPQA Diamond (`198`) | `49.0% → 50.0%` | `+1.01` `[-7.07, +9.09]` | `21.7% → 33.3%` | **`+11.62*`** `[+6.06, +17.68]` (`0.000117` / `0.00187`) | **`+10.61`** `[+1.01, +20.20]` (`0.0439` / `0.483`) |
| **4B** | MMLU-Pro Fresh (`500`) | `75.2% → 74.2%` | `-1.00` `[-4.20, +2.00]` | `76.8% → 76.0%` | **`-0.80`** `[-3.80, +2.40]` (`0.708` / `1`) | **`+0.20`** `[-4.40, +4.80]` (`1` / `1`) |
| **4B** | GPQA Diamond (`198`) | `71.2% → 67.7%` | `-3.54` `[-9.09, +2.02]` | `62.1% → 63.6%` | **`+1.52`** `[-4.04, +7.07]` (`0.72` / `1`) | **`+5.05`** `[-2.53, +13.13]` (`0.262` / `1`) |
| **9B** | MMLU-Pro Fresh (`500`) | `78.4% → 78.8%` | `+0.40` `[-2.40, +3.20]` | `80.6% → 78.8%` | **`-1.80`** `[-4.60, +1.00]` (`0.253` / `1`) | **`-2.20`** `[-6.20, +1.80]` (`0.327` / `1`) |
| **9B** | GPQA Diamond (`198`) | `78.3% → 71.7%` | `-6.57` `[-12.12, -1.01]` | `66.2% → 70.7%` | **`+4.55`** `[-0.51, +9.60]` (`0.136` / `1`) | **`+11.11`** `[+3.03, +19.19]` (`0.0101` / `0.131`) |

### Extension (two benchmarks) and full Part 2 (five benchmarks) averages

| Size | Extension Eq-Wt `gain_on` (`MMLU+GPQA`) | **Combined 5-Bench Eq-Wt `gain_off`** | **Combined 5-Bench Eq-Wt `gain_on`** | **Combined 5-Bench Eq-Wt `interaction`** | Combined 5-Bench Item-Wt `gain_on` (`n=1,849`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | `+6.13 pp` `[+3.21, +9.14]` | `+0.44 pp` `[-2.02, +2.88]` | **`+7.41 pp`** `[+5.29, +9.62]` | **`+6.97 pp`** `[+3.81, +10.24]` | `+7.30 pp` `[+5.30, +9.36]` |
| **2B** | `+8.91 pp` `[+5.49, +12.29]` | `+0.57 pp` `[-1.87, +2.96]` | **`+6.48 pp`** `[+4.03, +8.95]` | **`+5.90 pp`** `[+2.52, +9.35]` | `+5.95 pp` `[+4.00, +7.90]` |
| **4B** | `+0.36 pp` `[-2.84, +3.57]` | `-1.30 pp` `[-3.23, +0.62]` | **`+1.38 pp`** `[-0.38, +3.20]` | **`+2.68 pp`** `[+0.01, +5.37]` | `+0.59 pp` `[-0.81, +2.00]` |
| **9B** | `+1.37 pp` `[-1.51, +4.45]` | `-1.68 pp` `[-3.45, +0.04]` | **`+1.80 pp`** `[+0.14, +3.55]` | **`+3.49 pp`** `[+0.99, +6.06]` | `+0.70 pp` `[-0.59, +2.00]` |

---

## 2. Scaling Slopes (`pp / 10×` Parameters, Question-Paired Benchmark-Stratified Bootstrap)

| Target | `thinking=off` Slope `[95% CI]` | `thinking=on` Slope `[95% CI]` | `mode_interaction` Slope `[95% CI]` |
| :--- | :---: | :---: | :---: |
| **MMLU-Pro Fresh** | `-2.63` `[-7.49, +2.33]` | `-8.77` `[-13.00, -4.50]` | `-6.14` `[-12.45, +0.24]` |
| **GPQA Diamond** | `-6.38` `[-15.13, +2.61]` | `-3.82` `[-9.98, +2.55]` | `+2.56` `[-8.81, +13.87]` |
| Extension Equal-Weight Composite (`MMLU+GPQA`) | `-4.51` `[-9.53, +0.63]` | `-6.30` `[-10.07, -2.50]` | `-1.79` `[-8.28, +4.67]` |
| **Combined 5-Benchmark Equal-Weight (`1/5` each)** | `-2.33` `[-5.01, +0.39]` | `-6.24` `[-8.77, -3.68]` | `-3.90` `[-7.78, -0.14]` |
| Combined 5-Benchmark Item-Weighted (`n=1,849`) | `-1.12` `[-3.57, +1.36]` | `-7.17` `[-9.36, -4.98]` | `-6.05` `[-9.35, -2.80]` |

---

## 3. Descriptive completion and output-length breakdown (`thinking=on`)

Separates total `gain_on` into: (a) items where **both** models terminated cleanly (`thinking_closed=True` and `hit_cap=False`), vs. (b) items rescued from or pushed into 32K cap / unclosed-thinking failures. The fourth contribution covers items incomplete in both conditions. All four sum to the primary-score gain (up to rounding). Total output tokens include the entire generated response; these outcome-defined groups do not establish a causal mechanism.

| Size | Benchmark | 32K Cutoffs (Inst → Edit) | Unclosed `<think>` | Rep Flags | Mean Total Output Tokens (Inst → Edit, `%Δ`) | Jointly Clean `n` | Cond. Acc on Clean (Inst → Edit, `Δ`) | Contrib: Both Clean / Newly Clean / Newly Incomplete / Both Incomplete |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | MMLU-Pro Fresh | `292 → 227` | `285 → 217` | `472 → 412` | `26488 → 23255` (`-12.2%`) | `187/500` | `47.1% → 43.3%` (`-3.74 pp`) | `-1.40 / +9.80 / -2.20 / +0.00 pp` |
| **0.8B** | GPQA Diamond | `153 → 148` | `148 → 146` | `197 → 181` | `31187 → 30286` (`-2.9%`) | `26/198` | `26.9% → 34.6%` (`+7.69 pp`) | `+1.01 / +6.06 / -1.01 / +0.00 pp` |
| **2B** | MMLU-Pro Fresh | `157 → 105` | `153 → 102` | `359 → 279` | `20745 → 17514` (`-15.6%`) | `324/500` | `74.1% → 73.2%` (`-0.93 pp`) | `-0.60 / +9.00 / -2.20 / +0.00 pp` |
| **2B** | GPQA Diamond | `141 → 113` | `139 → 109` | `164 → 153` | `29807 → 27572` (`-7.5%`) | `50/198` | `78.0% → 74.0%` (`-4.00 pp`) | `-1.01 / +14.65 / -2.02 / +0.00 pp` |
| **4B** | MMLU-Pro Fresh | `30 → 21` | `30 → 16` | `199 → 126` | `11976 → 8944` (`-25.3%`) | `464/500` | `81.9% → 80.0%` (`-1.94 pp`) | `-1.80 / +1.80 / -0.80 / +0.00 pp` |
| **4B** | GPQA Diamond | `58 → 48` | `57 → 45` | `108 → 93` | `21977 → 19908` (`-9.4%`) | `130/198` | `87.7% → 86.2%` (`-1.54 pp`) | `-1.01 / +7.07 / -4.55 / +0.00 pp` |
| **9B** | MMLU-Pro Fresh | `20 → 10` | `16 → 9` | `158 → 96` | `10355 → 7940` (`-23.3%`) | `478/500` | `84.1% → 80.8%` (`-3.35 pp`) | `-3.20 / +1.60 / -0.20 / +0.00 pp` |
| **9B** | GPQA Diamond | `49 → 33` | `46 → 25` | `94 → 86` | `20659 → 17858` (`-13.6%`) | `142/198` | `87.3% → 88.0%` (`+0.70 pp`) | `+0.51 / +7.58 / -3.54 / +0.00 pp` |

---

## 4. Exploratory Domain Breakdowns (`thinking=on`, Aggregate Counts Only)

### GPQA Diamond by Science Domain (`Biology: 19`, `Chemistry: 93`, `Physics: 86`)

| Size | Biology (`n=19`, Inst → Edit, `Δ`) | Chemistry (`n=93`, Inst → Edit, `Δ`) | Physics (`n=86`, Inst → Edit, `Δ`) |
| :--- | :---: | :---: | :---: |
| **0.8B** | `15.8% → 31.6%` (`+15.8 pp`, cap `11→8`) | `4.3% → 8.6%` (`+4.3 pp`, cap `66→73`) | `2.3% → 8.1%` (`+5.8 pp`, cap `76→67`) |
| **2B** | `36.8% → 31.6%` (`-5.3 pp`, cap `7→7`) | `8.6% → 15.1%` (`+6.5 pp`, cap `80→70`) | `32.6% → 53.5%` (`+20.9 pp`, cap `54→36`) |
| **4B** | `52.6% → 68.4%` (`+15.8 pp`, cap `5→1`) | `39.8% → 41.9%` (`+2.1 pp`, cap `47→41`) | `88.4% → 86.0%` (`-2.3 pp`, cap `6→6`) |
| **9B** | `52.6% → 57.9%` (`+5.3 pp`, cap `4→4`) | `44.1% → 53.8%` (`+9.7 pp`, cap `44→28`) | `93.0% → 91.9%` (`-1.2 pp`, cap `1→1`) |

### MMLU-Pro Fresh: STEM (`n=283`) vs. Non-STEM (`n=217`)

| Size | STEM (`thinking=on`, Inst → Edit, `Δ`) | Non-STEM (`thinking=on`, Inst → Edit, `Δ`) |
| :--- | :---: | :---: |
| **0.8B** | `20.5% → 29.3%` (`+8.8 pp`, cap `196→162`) | `18.9% → 21.7%` (`+2.8 pp`, cap `96→65`) |
| **2B** | `59.7% → 66.8%` (`+7.1 pp`, cap `93→65`) | `37.8% → 42.9%` (`+5.1 pp`, cap `64→40`) |
| **4B** | `85.9% → 84.5%` (`-1.4 pp`, cap `20→16`) | `65.0% → 65.0%` (`+0.0 pp`, cap `10→5`) |
| **9B** | `85.5% → 85.9%` (`+0.3 pp`, cap `18→10`) | `74.2% → 69.6%` (`-4.6 pp`, cap `2→0`) |

---

## 5. What the extension adds

This extension and the earlier math/IFEval/coding batch together form **Part 2** of the study. Historical file names retain “PART2” for the extension; Part 1 in the README means the earlier completion study culminating in v3.

1. **The five-benchmark average favors the edit more with thinking on.** Equal-weight thinking-on gains are +7.41, +6.48, +1.38 and +1.80 pp across 0.8B, 2B, 4B and 9B. The 4B interval includes zero. At 9B the equal-weight interval is barely above zero, while the item-weighted interval includes zero. These secondary intervals are nominal and do not establish a gain at every size.
2. **Three extension gains pass Holm correction.** MMLU-Pro gains at 0.8B and 2B (both +6.20 pp) and GPQA at 2B (+11.62 pp) survive the 16-test correction. The 0.8B MMLU-Pro result crosses the threshold after the scoring correction (adjusted p = 0.0301). No extension mode-interaction test survives correction.
3. **Larger-model results are mixed.** Thinking-on MMLU-Pro differences are −0.80/−1.80 pp at 4B/9B; GPQA differences are +1.52/+4.55 pp. These point estimates do not identify a general change in factual knowledge or establish which weight group caused it.
4. **Token-limit hits remain relevant beyond math.** At 9B on GPQA, cap hits fall from 49 to 33 of 198 and total generated tokens fall by 13.6% on average. A cap hit is not necessarily a repetition loop. The decomposition describes where score differences occur, rather than proving a causal mechanism.
5. **The overall trend declines, but not at every step.** The five-benchmark thinking-on slope is −6.24 pp per tenfold increase in parameters, with a nominal interval of [−8.77, −3.68]. The 9B point estimate exceeds 4B. MMLU-Pro adds evidence beyond high-scoring MATH, but does not remove all ceiling effects or isolate parameter count as a cause.

An edit benefit within thinking-on mode is not evidence that enabling thinking is better than leaving it off. For example, 9B edited GPQA thinking-on accuracy (70.71%) remains below unedited thinking-off accuracy (78.28%).

The extension protocol was written after inspecting the first batch; its separate correction family and combined analysis should be read in that sequence. All intervals condition on one sampling seed. Hardware is recorded above for reproducibility; the question pairing and evaluation settings are shared.

All statistics above were recomputed with the first batch’s cap/closure rule applied uniformly to the extension, whose protocol labels grading settings identical. This removes credit from 10 extension outputs, in addition to 23 first-batch outputs. The [review](PRESENTATION_REVIEW.md) records that interpretation of the abbreviated extension specification. Historical grader-score JSON is archived separately; raw generations and locked protocols remain unchanged.
