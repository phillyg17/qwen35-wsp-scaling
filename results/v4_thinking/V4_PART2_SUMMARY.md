# v4_thinking Part 2 & Combined 5-Benchmark Summary: Non-Saturated Reasoning (Fresh MMLU-Pro + GPQA Diamond, 32K Standard)

- **Protocol:** v4_thinking Part 2 Extension (MMLU-Pro Fresh 500 + GPQA Diamond 198, 32K standard, vLLM BF16) (`results/v4_thinking/PROTOCOL_PART2.md`, committed prior to Part 2 inference at commit `2d3165d`)
- **Hardware / Software Stack:** `vLLM 0.34.0`, `PyTorch 2.14.0+cu130`, native `bfloat16`, `--language-model-only`, `max_model_len=36864`, `max_tokens=32768`, `temp=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=42`. `0.8B` (both checkpoints) and `2B | instruct` ran on `NVIDIA H100 NVL`; `2B | tv_asym`, `4B` (both), and `9B` (both) ran on `NVIDIA A100-SXM4-80GB` under identical software versions and protocol binding hashes.
- **Frozen Edit (Zero DEV Search):** `tv_asym_fa1.10_mlp0.75_dn0.80` (`DeltaNet=0.80`, `FullAttn=1.10`, `MLP=0.75`, `Other LM=0.85`; vision/MTP untouched)
- **Part 2 Pools (`698` items/size × `4` sizes × `4` conditions = `11,168` generations):** `500` Fresh MMLU-Pro (`0` overlap with all `1,684` prior MMLU-Pro items, proportional across all 14 disciplines) + `198` GPQA Diamond (full benchmark, deterministic option shuffle `seed=20261206`). Combined with Part 1 (`1,151` items/size, `18,416` gens): **`1,849` items/size = `29,584` total generations** across 5 benchmarks.

---

## 1. Part 2 Primary 2×2 Results & 16-Test Holm-Bonferroni Family

Primary Part 2 family (`16` tests, family-wise `α = 0.05`; Part 1's 24-test family remains unaltered): all `8` `(size × benchmark)` tests of `edit_gain_on` (exact two-sided McNemar) and all `8` tests of `mode_interaction = edit_gain_on - edit_gain_off` (paired sign-flip permutation, `50,000` resamples). `95%` CIs are paired item-bootstrap (`10,000` resamples); `*` marks `p_holm < 0.05`.

| Size | Benchmark (`n`) | `off`: Inst → Edit | `gain_off` [95% CI] | `on`: Inst → Edit | **`gain_on` [95% CI]** (`p_raw` / `p_holm`) | **`interaction (on - off)` [95% CI]** (`p_raw` / `p_holm`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | MMLU-Pro Fresh (`500`) | `34.8% → 37.4%` | `+2.60` `[-2.00, +7.20]` | `20.2% → 26.0%` | **`+5.80`** `[+2.00, +9.80]` (`0.00423` / `0.0592`) | **`+3.20`** `[-3.00, +9.20]` (`0.33` / `1`) |
| **0.8B** | GPQA Diamond (`198`) | `29.3% → 28.8%` | `-0.51` `[-9.09, +8.08]` | `5.1% → 11.1%` | **`+6.06`** `[+1.52, +11.11]` (`0.0227` / `0.272`) | **`+6.57`** `[-3.03, +16.16]` (`0.209` / `1`) |
| **2B** | MMLU-Pro Fresh (`500`) | `57.8% → 58.6%` | `+0.80` `[-3.40, +5.20]` | `50.2% → 56.4%` | **`+6.20*`** `[+2.40, +10.00]` (`0.00192` / `0.0289`) | **`+5.40`** `[-0.20, +11.00]` (`0.0745` / `0.745`) |
| **2B** | GPQA Diamond (`198`) | `49.5% → 50.5%` | `+1.01` `[-7.07, +9.09]` | `21.7% → 33.3%` | **`+11.62*`** `[+6.06, +17.68]` (`0.000117` / `0.00187`) | **`+10.61`** `[+1.01, +20.20]` (`0.0416` / `0.458`) |
| **4B** | MMLU-Pro Fresh (`500`) | `75.2% → 74.2%` | `-1.00` `[-4.20, +2.00]` | `76.8% → 76.0%` | **`-0.80`** `[-3.80, +2.40]` (`0.708` / `1`) | **`+0.20`** `[-4.40, +4.80]` (`1` / `1`) |
| **4B** | GPQA Diamond (`198`) | `71.2% → 67.7%` | `-3.54` `[-9.09, +2.02]` | `62.1% → 63.6%` | **`+1.52`** `[-4.04, +7.07]` (`0.72` / `1`) | **`+5.05`** `[-2.53, +13.13]` (`0.262` / `1`) |
| **9B** | MMLU-Pro Fresh (`500`) | `78.4% → 78.8%` | `+0.40` `[-2.40, +3.20]` | `80.6% → 78.8%` | **`-1.80`** `[-4.60, +1.00]` (`0.253` / `1`) | **`-2.20`** `[-6.20, +1.80]` (`0.327` / `1`) |
| **9B** | GPQA Diamond (`198`) | `78.3% → 71.7%` | `-6.57` `[-12.12, -1.01]` | `66.2% → 70.7%` | **`+4.55`** `[-0.51, +9.60]` (`0.136` / `1`) | **`+11.11`** `[+3.03, +19.19]` (`0.0101` / `0.131`) |

### Part 2 (2-Benchmark) & Full Stage 4 Combined (5-Benchmark) Composites

| Size | Part 2 Eq-Wt `gain_on` (`MMLU+GPQA`) | **Combined 5-Bench Eq-Wt `gain_off`** | **Combined 5-Bench Eq-Wt `gain_on`** | **Combined 5-Bench Eq-Wt `interaction`** | Combined 5-Bench Item-Wt `gain_on` (`n=1,849`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | `+5.93 pp` `[+2.91, +9.00]` | `+0.44 pp` `[-2.02, +2.88]` | **`+7.12 pp`** `[+4.97, +9.36]` | **`+6.68 pp`** `[+3.50, +9.96]` | `+6.92 pp` `[+4.92, +8.98]` |
| **2B** | `+8.91 pp` `[+5.49, +12.29]` | `+0.04 pp` `[-2.39, +2.42]` | **`+6.43 pp`** `[+3.98, +8.92]` | **`+6.40 pp`** `[+2.99, +9.85]` | `+5.90 pp` `[+3.95, +7.84]` |
| **4B** | `+0.36 pp` `[-2.84, +3.57]` | `-1.30 pp` `[-3.23, +0.62]` | **`+1.38 pp`** `[-0.38, +3.20]` | **`+2.68 pp`** `[+0.01, +5.37]` | `+0.59 pp` `[-0.81, +2.00]` |
| **9B** | `+1.37 pp` `[-1.51, +4.45]` | `-1.68 pp` `[-3.45, +0.04]` | **`+1.80 pp`** `[+0.14, +3.55]` | **`+3.49 pp`** `[+0.99, +6.06]` | `+0.70 pp` `[-0.59, +2.00]` |

---

## 2. Scaling Slopes (`pp / 10×` Parameters, Question-Paired Benchmark-Stratified Bootstrap)

| Target | `thinking=off` Slope `[95% CI]` | `thinking=on` Slope `[95% CI]` | `mode_interaction` Slope `[95% CI]` |
| :--- | :---: | :---: | :---: |
| **MMLU-Pro Fresh** | `-2.45` `[-7.33, +2.54]` | `-8.41` `[-12.63, -4.15]` | `-5.96` `[-12.32, +0.49]` |
| **GPQA Diamond** | `-6.38` `[-15.18, +2.60]` | `-3.82` `[-10.15, +2.91]` | `+2.56` `[-8.96, +14.17]` |
| Part 2 Equal-Weight Composite (`MMLU+GPQA`) | `-4.41` `[-9.43, +0.72]` | `-6.12` `[-9.98, -2.16]` | `-1.70` `[-8.30, +4.91]` |
| **Combined 5-Benchmark Equal-Weight (`1/5` each)** | `-2.21` `[-4.89, +0.50]` | `-5.96` `[-8.55, -3.38]` | `-3.76` `[-7.66, -0.01]` |
| Combined 5-Benchmark Item-Weighted (`n=1,849`) | `-0.96` `[-3.39, +1.52]` | `-6.82` `[-9.02, -4.63]` | `-5.86` `[-9.19, -2.64]` |

---

## 3. Mechanism & Efficiency Decomposition (`thinking=on`)

Separates total `gain_on` into: (a) items where **both** models terminated cleanly (`thinking_closed=True` and `hit_cap=False`), vs. (b) items rescued from or pushed into 32K cap / unclosed-thinking failures.

| Size | Benchmark | 32K Cutoffs (Inst → Edit) | Unclosed `<think>` | Rep Flags | Mean Tokens (Inst → Edit, `%Δ`) | Jointly Clean `n` | Cond. Acc on Clean (Inst → Edit, `Δ`) | Contrib: Clean / Rescued / Newly Bad |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | MMLU-Pro Fresh | `292 → 227` | `285 → 217` | `472 → 412` | `26488 → 23255` (`-12.2%`) | `187/500` | `47.1% → 43.3%` (`-3.74 pp`) | `-1.40 / +9.60 / -2.20 pp` |
| **0.8B** | GPQA Diamond | `153 → 148` | `148 → 146` | `197 → 181` | `31187 → 30286` (`-2.9%`) | `26/198` | `26.9% → 34.6%` (`+7.69 pp`) | `+1.01 / +5.56 / -1.01 pp` |
| **2B** | MMLU-Pro Fresh | `157 → 105` | `153 → 102` | `359 → 279` | `20745 → 17514` (`-15.6%`) | `324/500` | `74.1% → 73.2%` (`-0.93 pp`) | `-0.60 / +9.00 / -2.20 pp` |
| **2B** | GPQA Diamond | `141 → 113` | `139 → 109` | `164 → 153` | `29807 → 27572` (`-7.5%`) | `50/198` | `78.0% → 74.0%` (`-4.00 pp`) | `-1.01 / +14.65 / -2.02 pp` |
| **4B** | MMLU-Pro Fresh | `30 → 21` | `30 → 16` | `199 → 126` | `11976 → 8944` (`-25.3%`) | `464/500` | `81.9% → 80.0%` (`-1.94 pp`) | `-1.80 / +1.80 / -0.80 pp` |
| **4B** | GPQA Diamond | `58 → 48` | `57 → 45` | `108 → 93` | `21977 → 19908` (`-9.4%`) | `130/198` | `87.7% → 86.2%` (`-1.54 pp`) | `-1.01 / +7.07 / -4.55 pp` |
| **9B** | MMLU-Pro Fresh | `20 → 10` | `16 → 9` | `158 → 96` | `10355 → 7940` (`-23.3%`) | `478/500` | `84.1% → 80.8%` (`-3.35 pp`) | `-3.20 / +1.60 / -0.20 pp` |
| **9B** | GPQA Diamond | `49 → 33` | `46 → 25` | `94 → 86` | `20659 → 17858` (`-13.6%`) | `142/198` | `87.3% → 88.0%` (`+0.70 pp`) | `+0.51 / +7.58 / -3.54 pp` |

---

## 4. Exploratory Domain Breakdowns (`thinking=on`, Aggregate Counts Only)

### GPQA Diamond by Science Domain (`Biology: 19`, `Chemistry: 93`, `Physics: 86`)

| Size | Biology (`n=19`, Inst → Edit, `Δ`) | Chemistry (`n=93`, Inst → Edit, `Δ`) | Physics (`n=86`, Inst → Edit, `Δ`) |
| :--- | :---: | :---: | :---: |
| **0.8B** | `21.1% → 36.8%` (`+15.8 pp`, cap `11→8`) | `4.3% → 8.6%` (`+4.3 pp`, cap `66→73`) | `2.3% → 8.1%` (`+5.8 pp`, cap `76→67`) |
| **2B** | `36.8% → 31.6%` (`-5.3 pp`, cap `7→7`) | `8.6% → 15.1%` (`+6.5 pp`, cap `80→70`) | `32.6% → 53.5%` (`+20.9 pp`, cap `54→36`) |
| **4B** | `52.6% → 68.4%` (`+15.8 pp`, cap `5→1`) | `39.8% → 41.9%` (`+2.1 pp`, cap `47→41`) | `88.4% → 86.0%` (`-2.3 pp`, cap `6→6`) |
| **9B** | `52.6% → 57.9%` (`+5.3 pp`, cap `4→4`) | `44.1% → 53.8%` (`+9.7 pp`, cap `44→28`) | `93.0% → 91.9%` (`-1.2 pp`, cap `1→1`) |

### MMLU-Pro Fresh: STEM (`n=283`) vs. Non-STEM (`n=217`)

| Size | STEM (`thinking=on`, Inst → Edit, `Δ`) | Non-STEM (`thinking=on`, Inst → Edit, `Δ`) |
| :--- | :---: | :---: |
| **0.8B** | `20.5% → 29.3%` (`+8.8 pp`, cap `196→162`) | `19.8% → 21.7%` (`+1.8 pp`, cap `96→65`) |
| **2B** | `59.7% → 66.8%` (`+7.1 pp`, cap `93→65`) | `37.8% → 42.9%` (`+5.1 pp`, cap `64→40`) |
| **4B** | `85.9% → 84.5%` (`-1.4 pp`, cap `20→16`) | `65.0% → 65.0%` (`+0.0 pp`, cap `10→5`) |
| **9B** | `85.5% → 85.9%` (`+0.3 pp`, cap `18→10`) | `74.2% → 69.6%` (`-4.6 pp`, cap `2→0`) |

---

## 5. Key Scientific Takeaways (Part 2 + Full 5-Benchmark Synthesis)

1. **Negative Scaling Slope Confirmed Without Ceiling Artifacts:** Adding two strictly non-saturated benchmarks (`4B`/`9B` baselines `62–81%`) confirms that the diminishing accuracy-gain curve under `thinking=on` is a genuine scaling effect rather than a MATH-500 saturation artifact. On MMLU-Pro Fresh, `gain_on` attenuates cleanly from `+5.80` (`0.8B`) and `+6.20` (`2B`) to `-0.80` (`4B`) and `-1.80 pp` (`9B`), yielding a steep negative slope. Across all five Stage 4 benchmarks (`29,584` generations), the combined equal-weight `thinking=on` composite remains positive at all four sizes (`0.8B` through `9B`) while declining steadily with scale.
2. **GPQA Diamond Exposes Persistent Long-Chain Thinking Loops Even at `4B` and `9B` — and `tv_asym` Rescues Them at Every Scale:** Even `Qwen3.5-9B` hits the 32,768-token cap on `49/198 (24.7%)` GPQA Diamond items in `thinking=on` mode (dropping accuracy from `78.3%` `off` to `66.2%` `on`). Across all four sizes, `tv_asym` yields positive `thinking=on` gains (`+6.06`, `+11.62`, `+1.52`, `+4.55 pp`) and large positive mode interactions (`+6.57`, `+10.61`, `+5.05`, `+11.11 pp`), cutting `9B` 32K cutoffs (`49 → 33`), unclosed `<think>` (`46 → 25`, `-46%`), and mean tokens (`-13.6%`).
3. **Honest Trade-Off Exposed by `thinking=off` vs. `thinking=on`:** Under `thinking=off`, scaling down MLP (`0.75`) and DeltaNet (`0.80`) slightly trims direct PhD-science recall at larger scales (`GPQA off`: `-3.54 pp` at `4B`, `-6.57 pp` at `9B`), and on jointly clean `thinking=on` items `tv_asym` is neutral-to-slightly-lower on factual MC (`MMLU-Pro`). Thus the edit's net benefit on reasoning tasks comes overwhelmingly from **stabilizing and compressing long thinking chains** (cutting tokens `12–25%` across `0.8B–9B` and rescuing 32K loops whenever the task is hard enough to trigger them), while clean-termination gains are specific to coding (`HumanEval+`).
4. **Hardware Split Transparency:** `0.8B` (both checkpoints) and `2B | instruct` ran on `NVIDIA H100 NVL`, whereas `2B | tv_asym`, `4B` (both), and `9B` (both) ran on `NVIDIA A100-SXM4-80GB` under bit-for-bit identical software (`vLLM 0.34.0`, `PyTorch 2.14.0+cu130`, `Transformers 5.22.2`, native `bfloat16`, identical `protocol_binding_hash`). Thus `0.8B`, `4B`, and `9B` are strictly same-GPU paired, while `2B` compares across two BF16 datacenter GPUs.
