# v4_thinking Part 2 Preregistered Extension: Non-Saturated Reasoning (Fresh MMLU-Pro + GPQA Diamond)

- **Status:** **LOCKED BEFORE PART 2 INFERENCE**
- **Lock Timestamp (UTC):** `2026-12-07T01:33:00Z`
- **Author:** the author
- **Part 1 Artifacts Preserved:** Part 1 (`results/v4_thinking/PROTOCOL.md`, `V4_THINKING_SUMMARY.{md,json}`, `option_a_h100/`, commit `b00ef56`) and all earlier `v1`/`v2`/`v3` artifacts remain strictly unmodified. All Part 2 outputs are written exclusively under `results/v4_thinking/part2_a100/`.
- **Anti-Contamination Notice:** Local GPQA Diamond CSV/JSON files (`data_v4/GPQA/`, `data_v4/gpqa_diamond_final_pool.json`) and fresh MMLU-Pro question text (`data_v4/mmlu_pro_v4_final_pool.json`) are strictly excluded from public Git via `.gitignore` to respect GPQA's gated anti-contamination terms; only ordered item IDs and SHA256 fingerprints are committed in `results/v4_thinking/part2_manifest.json`.
- **External Timestamping:** This protocol, `part2_manifest.json`, `setup_v4_part2_benchmarks.py`, `v4_graders.py`, and `run_v4_thinking_vllm.py` are committed and pushed to GitHub **prior to booting the cloud GPU or executing any Part 2 inference**.

---

## 1. Motivation & Experimental Design

In Part 1 (`MATH-500`, `Official IFEval`, `HumanEval+`), `Qwen3.5-4B` (`95.6%`) and `Qwen3.5-9B` (`97.3%`; `99.8%` on non-capped items) operated near the ceiling of MATH-500, leaving minimal headroom to distinguish whether the frozen edit (`tv_asym_fa1.10_mlp0.75_dn0.80`) improves **non-saturated general/scientific reasoning** at `4B` and `9B` or primarily compresses thinking traces (`-16–18%`) and boosts coding (`HumanEval+`).

Part 2 evaluates the **exact same frozen edit** (`DeltaNet=0.80`, `FullAttn=1.10`, `MLP=0.75`, `Other LM=0.85`; vision/MTP untouched; zero search) across the **exact same 2 × 2 factorial design** (`Instruct` vs. `tv_asym` × `enable_thinking=False` vs. `True`) and all four sizes (`0.8B`, `2B`, `4B`, `9B`; `16` cells × `698` items = **`11,168` total generations**) on two strictly non-saturated reasoning benchmarks:

| Benchmark | Source | Size (`n`) | Coverage & Disjointness | Grader | Ordered IDs SHA256 (`part2_manifest.json`) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **MMLU-Pro (Fresh)** | `TIGER-Lab/MMLU-Pro` (`test`) | **500** | Proportional across all 14 disciplines; excludes all `1,684` prior project MMLU-Pro items (`0` overlap) | `mc_letter_strict-1.0` (final text `\boxed{A-J}` primary + strict fallbacks) | `7e9bf0685493658781b1885120d5e4f17f587eee8441c9020ab39415c09849ee` |
| **GPQA Diamond** | `Idavidrein/gpqa` (`gpqa_diamond.csv`) | **198** | All 198 items (`Biology: 19, Chemistry: 93, Physics: 86`); deterministic per-item option shuffle (`seed=20261206`; `A:58, B:39, C:44, D:57`); `0` overlap | `mc_letter_strict-1.0` (final text `\boxed{A-D}` primary + strict fallbacks) | `0d283303421f40d1cec3472cca779730c22b5f1a1337f5d1ab7d28228c7b0191` |

- **Manifest File:** `results/v4_thinking/part2_manifest.json` (`SHA256: b931b2e54f58ace4da9f9d7a21b68ac296be400e04499ac45558572ce8c35ac5`)
- **Local Pool File SHA256s (verified on cloud pod prior to inference):**
  - `mmlu_pro_v4_final_pool.json`: `3e05847aab39324d69f6a3ebb96f5eb7439542040f03b769e6f3a50b71b45055`
  - `gpqa_diamond_final_pool.json`: `25e054d0b82dda4c0b9aedf041b4cd9871ccbbbe20052666822c79c82788b6b8` (`gpqa_diamond.csv`: `41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305`)

---

## 2. Generation & Grading Settings (Identical to Part 1)

- **Backend:** `vLLM >= 0.17.0` native `bfloat16`, `--language-model-only`, `max_model_len = 36864`, continuous batching (`--chunk-size 500`, full benchmark queued asynchronously).
- **Decoding (Identical Across Both Modes, Both Benchmarks, and All 4 Sizes):**
  - `max_tokens = 32768` (standard 32K budget across `thinking=off` and `thinking=on`)
  - `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `presence_penalty = 1.5`, `repetition_penalty = 1.0`, `seed = 42`
- **Strict Delimiter Splitting & Grading (`v4_graders.py`):**
  - `enable_thinking=True`: split strictly on first `</think>`; unclosed `<think>` yields `final_text = ""` → `ok = 0, has_final_answer = False`.
  - `grade_mc_letter` grades `final_text` only (never `reasoning_text`), accepting valid option letters strictly (`A–J` for MMLU-Pro, `A–D` for GPQA Diamond) in priority order: last `\boxed{...}`, last explicit `"answer is X"` phrase, or standalone final line.

---

## 3. Pre-Specified Statistical Analysis Plan

1. **Part 2 Primary Family (16 paired tests, Holm-Bonferroni corrected at family-wise `α = 0.05`):**
   - All `8` `(size × benchmark)` tests of `edit_gain_on` (exact two-sided McNemar) plus all `8` tests of `mode_interaction = edit_gain_on - edit_gain_off` (two-sided paired sign-flip permutation, `50,000` resamples).
   - Report 95% paired item-bootstrap CIs (`10,000` resamples) and Newcombe-Wilson Method 10 paired CIs alongside unadjusted and Holm-adjusted p-values.
2. **Part 2 Scaling Slopes & Combined 5-Benchmark Synthesis (Secondary / Integrated):**
   - Estimate question-paired benchmark-stratified scaling slopes (`pp / 10×`) separately for `MMLU-Pro Fresh` and `GPQA Diamond` (`off`, `on`, and `mode_interaction`), plus a **combined 5-benchmark equal-weight composite** (`1/5` each across `MATH-500`, `Official IFEval`, `HumanEval+`, `MMLU-Pro Fresh`, `GPQA Diamond`) and item-weighted composite (`n = 1,849`/size) while preserving Part 1's original 24-test Holm family unaltered.
3. **Failure-Mode & Efficiency Decomposition:**
   - Report 32K cap-hit rates, unclosed-thinking rates, missing-answer rates, repetition rates, mean/median/p90/max tokens, paired token `%Δ`, and conditional accuracy on jointly clean (`thinking_closed=True` & `hit_cap=False`) items.

---

## 4. Locked Code SHA256s

- `run_v4_thinking_vllm.py`: `6d475a4af17b6ead9f10511792a30a3db4f88c26ba6577c61d09c4c7897ad766`
- `v4_graders.py`: `a2aef906639d6459dc779c41ffee220a842eac696e4518cbf9691dfd01fb28a8`
- `setup_v4_part2_benchmarks.py`: `6c42ae979e81098afdf4fc5d3bc21fabfb1e99aec8e5655d0a6c8e91a72a014e`
- `results/v4_thinking/part2_manifest.json`: `b931b2e54f58ace4da9f9d7a21b68ac296be400e04499ac45558572ce8c35ac5`
