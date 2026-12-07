# v4_thinking Confirmatory Summary: Frozen Task-Vector Edit Under Thinking Off vs. On (Option A, 32K Standard)

- **Protocol:** v2.0 (Option A full pools, 32K standard budget, vLLM BF16) (`results/v4_thinking/PROTOCOL.md`, committed prior to Option A inference at commit `9017111`)
- **Hardware / Backend:** `NVIDIA A100-SXM4-80GB`, `vLLM 0.34.0`, `PyTorch 2.14.0+cu130`, native `bfloat16`, `--language-model-only`, `max_model_len=36864`, `max_tokens=32768`, `temp=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=42`
- **Frozen Edit (Zero DEV Search):** `tv_asym_fa1.10_mlp0.75_dn0.80` (`DeltaNet=0.80`, `FullAttn=1.10`, `MLP=0.75`, `Other LM=0.85`; vision/MTP untouched)
- **Benchmarks (100% of disjoint Option A final pools = `1,151` items/size × `4` sizes × `4` conditions = `18,416` generations):** `480` MATH-500 (`math-verify 0.9.0`), `521` Official Google IFEval (strict prompt-level primary), `150` EvalPlus HumanEval+ (`base+plus` Pass@1)

---

## 1. Primary 2×2 Results & 24-Test Holm-Bonferroni Family

Primary family (`24` tests, family-wise `α = 0.05`): all `12` `(size × benchmark)` tests of `edit_gain_on` (exact McNemar) and all `12` tests of `mode_interaction = edit_gain_on - edit_gain_off` (paired sign-flip permutation, `50,000` resamples). `95%` CIs are paired item-bootstrap (`10,000` resamples); `*` marks `p_holm < 0.05`.

| Size | Benchmark (`n`) | `off`: Inst → Edit | `gain_off` [95% CI] | `on`: Inst → Edit | **`gain_on` [95% CI]** (`p_holm`) | **`interaction (on - off)` [95% CI]** (`p_holm`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | MATH-500 (`480`) | `51.9% → 48.8%` | `-3.12` `[-7.71, +1.25]` | `20.0% → 31.2%` | **`+11.25*`** `[+7.71, +14.79]` (`8.017e-09`) | **`+14.37*`** `[+8.75, +20.21]` (`0.00044`) |
| **0.8B** | Official IFEval (`521`) | `48.2% → 50.1%` | `+1.92` `[-2.11, +5.95]` | `56.2% → 60.1%` | **`+3.84`** `[-0.77, +8.64]` (`1`) | **`+1.92`** `[-4.22, +8.06]` (`1`) |
| **0.8B** | HumanEval+ (`150`) | `16.0% → 17.3%` | `+1.33` `[-3.33, +6.00]` | `14.0% → 22.7%` | **`+8.67`** `[+2.00, +16.00]` (`0.4824`) | **`+7.33`** `[-0.67, +15.33]` (`1`) |
| **2B** | MATH-500 (`480`) | `82.5% → 81.2%` | `-1.25` `[-4.79, +2.50]` | `63.5% → 75.6%` | **`+12.08*`** `[+8.75, +15.42]` (`1.671e-11`) | **`+13.33*`** `[+8.33, +18.33]` (`0.00044`) |
| **2B** | Official IFEval (`521`) | `63.3% → 63.0%` | `-0.38` `[-4.22, +3.45]` | `80.8% → 79.1%` | **`-1.73`** `[-5.37, +1.92]` (`1`) | **`-1.34`** `[-6.53, +3.84]` (`1`) |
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
| **0.8B** | `+0.04 pp` `[-2.47, +2.59]` | **`+7.92 pp`** `[+4.85, +10.98]` | **`+7.88 pp`** `[+3.90, +11.83]` | `+7.56 pp` `[+4.78, +10.34]` |
| **2B** | `-0.54 pp` `[-3.33, +2.14]` | **`+4.79 pp`** `[+1.32, +8.26]` | **`+5.33 pp`** `[+1.03, +9.67]` | `+4.78 pp` `[+2.26, +7.21]` |
| **4B** | `-0.65 pp` `[-2.95, +1.69]` | **`+2.06 pp`** `[-0.01, +4.19]` | **`+2.72 pp`** `[-0.48, +5.95]` | `+1.04 pp` `[-0.43, +2.61]` |
| **9B** | `-0.75 pp` `[-2.81, +1.27]` | **`+2.09 pp`** `[+0.11, +4.09]` | **`+2.84 pp`** `[-0.08, +5.81]` | `+1.13 pp` `[-0.26, +2.52]` |

---

## 2. Scaling Slopes (`pp / 10×` Parameters, Question-Paired Benchmark-Stratified Bootstrap)

| Target | `thinking=off` Slope `[95% CI]` | `thinking=on` Slope `[95% CI]` | `mode_interaction` Slope `[95% CI]` |
| :--- | :---: | :---: | :---: |
| **MATH-500** | `+3.05` `[-1.36, +7.52]` | `-12.80` `[-16.21, -9.46]` | `-15.85` `[-21.39, -10.34]` |
| **Official IFEval** | `+0.10` `[-4.50, +4.83]` | `-2.11` `[-6.57, +2.36]` | `-2.21` `[-8.74, +4.23]` |
| **HumanEval+** | `-5.36` `[-11.62, +1.11]` | `-2.68` `[-11.22, +5.53]` | `+2.67` `[-8.51, +13.57]` |
| **Equal-Benchmark-Weight Composite** | `-0.73` `[-3.79, +2.31]` | `-5.86` `[-9.22, -2.50]` | `-5.13` `[-9.90, -0.49]` |
| Item-Weighted Composite (sensitivity) | `+0.62` `[-2.28, +3.56]` | `-6.64` `[-9.34, -3.89]` | `-7.26` `[-11.31, -3.29]` |

---

## 3. Official IFEval Non-Inferiority Check (Prespecified Margin: `-4.0 pp`) & Secondary Metrics

| Size | Mode | Strict Prompt `gain` | Paired 95% CI (Boot / Newcombe) | NI `> -4.0 pp`? | Loose Prompt (Inst → Edit) | Strict Inst (Inst → Edit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | `off` | `+1.92 pp` | `[-2.11, +5.95]` / `[-2.24, +6.07]` | **PASS** | `53.2% → 54.5%` | `59.4% → 60.0%` |
| **0.8B** | `on` | `+3.84 pp` | `[-0.77, +8.64]` / `[-0.95, +8.60]` | **PASS** | `58.9% → 63.1%` | `61.2% → 64.7%` |
| **2B** | `off` | `-0.38 pp` | `[-4.22, +3.45]` / `[-4.15, +3.39]` | INCONCLUSIVE | `67.6% → 66.6%` | `72.0% → 72.5%` |
| **2B** | `on` | `-1.73 pp` | `[-5.37, +1.92]` / `[-5.46, +2.00]` | INCONCLUSIVE | `83.9% → 81.2%` | `85.7% → 83.3%` |
| **4B** | `off` | `+1.54 pp` | `[-1.92, +4.99]` / `[-1.90, +4.98]` | **PASS** | `81.8% → 83.5%` | `84.6% → 85.4%` |
| **4B** | `on` | `-0.19 pp` | `[-2.69, +2.30]` / `[-2.86, +2.47]` | **PASS** | `92.1% → 91.7%` | `91.6% → 92.2%` |
| **9B** | `off` | `+1.54 pp` | `[-1.54, +4.41]` / `[-1.47, +4.55]` | **PASS** | `86.8% → 86.6%` | `87.4% → 88.5%` |
| **9B** | `on` | `+1.15 pp` | `[-1.15, +3.45]` / `[-1.24, +3.59]` | **PASS** | `93.1% → 94.6%` | `93.3% → 94.2%` |

---

## 4. Mechanism & Efficiency Decomposition (`thinking=on`)

Separates total `gain_on` into: (a) items where **both** models terminated cleanly (`thinking_closed=True` and `hit_cap=False`), vs. (b) items rescued from or pushed into 32K cap / unclosed-thinking failures, alongside token-usage and repetition telemetry.

| Size | Benchmark | 32K Cutoffs (Inst → Edit) | Unclosed `<think>` | Rep Flags | Mean Tokens (Inst → Edit, `%Δ`) | Jointly Clean `n` | Cond. Acc on Clean (Inst → Edit, `Δ`) | Contrib: Clean / Rescued / Newly Bad |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.8B** | MATH-500 | `391 → 327` | `383 → 323` | `423 → 366` | `29472 → 26674` (`-9.5%`) | `81/480` | `100.0% → 98.8%` (`-1.23 pp`) | `-0.21 / +13.54 / -1.67 pp` |
| **0.8B** | Official IFEval | `87 → 60` | `82 → 56` | `286 → 252` | `9221 → 7623` (`-17.3%`) | `406/521` | `68.7% → 68.7%` (`+0.00 pp`) | `+0.00 / +5.95 / -2.30 pp` |
| **0.8B** | HumanEval+ | `42 → 55` | `42 → 55` | `68 → 102` | `11307 → 16950` (`+49.9%`) | `74/150` | `24.3% → 32.4%` (`+8.11 pp`) | `+4.00 / +6.67 / -2.00 pp` |
| **2B** | MATH-500 | `174 → 111` | `168 → 105` | `239 → 195` | `19412 → 15932` (`-17.9%`) | `300/480` | `99.3% → 99.0%` (`-0.33 pp`) | `-0.21 / +13.54 / -1.25 pp` |
| **2B** | Official IFEval | `21 → 29` | `21 → 28` | `226 → 194` | `6154 → 5935` (`-3.6%`) | `480/521` | `84.8% → 83.3%` (`-1.46 pp`) | `-1.34 / +2.30 / -2.69 pp` |
| **2B** | HumanEval+ | `6 → 7` | `6 → 7` | `45 → 50` | `4775 → 5868` (`+22.9%`) | `139/150` | `59.0% → 61.9%` (`+2.88 pp`) | `+2.67 / +2.00 / -0.67 pp` |
| **4B** | MATH-500 | `22 → 18` | `21 → 15` | `105 → 74` | `10232 → 8555` (`-16.4%`) | `453/480` | `99.3% → 99.6%` (`+0.22 pp`) | `+0.21 / +1.67 / -0.83 pp` |
| **4B** | Official IFEval | `14 → 10` | `14 → 10` | `214 → 171` | `5237 → 4344` (`-17.1%`) | `502/521` | `92.0% → 91.4%` (`-0.60 pp`) | `-0.58 / +1.34 / -0.96 pp` |
| **4B** | HumanEval+ | `0 → 0` | `0 → 0` | `77 → 96` | `4834 → 5706` (`+18.0%`) | `150/150` | `82.7% → 88.0%` (`+5.33 pp`) | `+5.33 / +0.00 / +0.00 pp` |
| **9B** | MATH-500 | `11 → 11` | `11 → 10` | `96 → 66` | `9285 → 7655` (`-17.6%`) | `464/480` | `99.8% → 99.6%` (`-0.22 pp`) | `-0.21 / +1.04 / -1.04 pp` |
| **9B** | Official IFEval | `9 → 4` | `9 → 4` | `199 → 168` | `4618 → 3854` (`-16.5%`) | `512/521` | `92.4% → 92.6%` (`+0.20 pp`) | `+0.19 / +0.96 / +0.00 pp` |
| **9B** | HumanEval+ | `0 → 0` | `0 → 0` | `14 → 8` | `1414 → 1190` (`-15.8%`) | `150/150` | `85.3% → 90.7%` (`+5.33 pp`) | `+5.33 / +0.00 / +0.00 pp` |

### HumanEval+ Base-Only vs. Augmented Base+Plus Pass@1 (`thinking=on`)

| Size | Base Pass@1 (Inst → Edit) | Augmented Base+Plus Pass@1 (Inst → Edit) |
| :--- | :---: | :---: |
| **0.8B** | `16.0% → 26.0%` (`+10.0 pp`) | `14.0% → 22.7%` (`+8.7 pp`) |
| **2B** | `61.3% → 64.0%` (`+2.7 pp`) | `55.3% → 59.3%` (`+4.0 pp`) |
| **4B** | `90.0% → 96.0%` (`+6.0 pp`) | `82.7% → 88.0%` (`+5.3 pp`) |
| **9B** | `92.0% → 94.7%` (`+2.7 pp`) | `85.3% → 90.7%` (`+5.3 pp`) |

---

## 5. Calibrated Scientific Interpretation & Limitations

1. **Strong Positive Thinking-Mode Interaction (`edit_gain_on > edit_gain_off`) Confirmed at `0.8B` & `2B`, Positive Across All Four Sizes:** Under native `thinking=on` generation, the frozen Stage 1–3 edit yields positive equal-benchmark-weight composite gains at every size (`0.8B +7.92`, `2B +4.79`, `4B +2.06`, `9B +2.09 pp`), while `thinking=off` composite gains are near zero (`+0.04` to `-0.75 pp`). Four of the 24 primary tests survive Holm-Bonferroni correction at `α = 0.05`: `0.8B` and `2B` MATH-500 `edit_gain_on` (`+11.25 pp, p_holm=8.0e-9`; `+12.08 pp, p_holm=1.7e-11`) and `mode_interaction` (`+14.37 pp` and `+13.33 pp`, both `p_holm=4.4e-4`).
2. **Two Distinct Mechanisms Revealed by Decomposition:**
   - **Loop/Truncation Rescue & Thinking-Token Compression (MATH-500 & IFEval):** On jointly clean MATH-500 items (where neither model hits 32K), accuracy is already `98.8–100.0%` at every size; virtually all of the `+11.25 pp` (`0.8B`) and `+12.08 pp` (`2B`) MATH-500 gains come from rescuing derivations from 32K unclosed-thinking loops (`+13.54 pp` rescued at both `0.8B` and `2B`). At `4B` and `9B` (near ceiling at `95.6–97.3%`), the edit preserves accuracy while reducing mean thinking tokens by `16.4–17.6%` on MATH-500 and `16.5–17.1%` on IFEval.
   - **Clean-Termination Coding Gains (HumanEval+):** On HumanEval+ (`thinking=on`), `tv_asym` shows consistent positive point estimates at every size (`+8.67, +4.00, +5.33, +5.33 pp`; `mode_interaction` `+7.33, +4.00, +8.00, +9.33 pp`), including `4B` and `9B` where both models have `0/150` 32K cutoffs—meaning those coding gains are not driven by truncation or loop suppression. Because `n=150` per size leaves individual-cell intervals wide, none of the four single-size HumanEval+ cells survive 24-test Holm correction individually (`p_holm = 0.48–1.0`) and should be read as consistent suggestive evidence across sizes rather than standalone Holm-significant per-size claims.
3. **Scaling Trend Under Thinking Enabled:** The negative scaling slope persists and steepens under `thinking=on` (`-5.86 pp/10×`, 95% CI `[-9.22, -2.50]` equal-weight; `-6.64 pp/10×`, `[-9.34, -3.89]` item-weight), driven primarily by MATH-500 loop rescue diminishing as larger models rarely loop (`-12.80 pp/10×`, `[-16.21, -9.46]`).
4. **Instruction Following Non-Inferiority (`-4.0 pp` margin):** Six of eight `(size × mode)` IFEval cells establish strict non-inferiority (`0.8B`, `4B`, `9B` in both `off` and `on`); `2B` (`off`: `[-4.22, +3.45]`; `on`: `[-5.37, +1.92]`) crosses `-4.0 pp` and is reported as **inconclusive** rather than preserved.
5. **Documented Scope & Limitations:** Single sampling seed (`seed=42`) under `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5`; continuous batching in `vLLM 0.34.0` BF16 on `NVIDIA A100-SXM4-80GB` (`0.8B` greedy `bs=1` vs. batched parity check saved in `h100_vllm_batch_parity_0.8B.json`: `8/10` grade match); four dense sizes within one model family (`Qwen3.5`) do not establish a universal law of weight-space programming.
