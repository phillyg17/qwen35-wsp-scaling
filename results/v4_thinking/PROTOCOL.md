# v4_thinking Preregistered Protocol: Frozen Task-Vector Edit Under Thinking Off vs. Thinking On

- **Status:** **LOCKED BEFORE FINAL-TEST INFERENCE**
- **Lock Timestamp (UTC):** `2026-12-06T05:37:00Z`
- **Author:** the author
- **Prior Frozen Artifacts Preserved:** All prior `results/`, `results/v2_uniform/`, `results/v3_preregistered/`, `data/`, and `data_fresh/` artifacts remain strictly unmodified. All new outputs are written exclusively under `results/v4_thinking/`.
- **External Timestamping:** This protocol, `option_c_manifest.json`, `data_v4/v4_split_manifest.json`, and the exact runner/grader code are committed and pushed to GitHub (`phillyg17/qwen35-wsp-scaling`) **prior to executing any final-test inference**.

---

## 1. Research Question & Experimental Design

Does the frozen module-asymmetric Task-Vector weight edit (`tv_asym_fa1.10_mlp0.75_dn0.80`, carried forward with zero DEV search from Stages 1–3) improve performance when Qwen3.5 Instruct models generate free-form answers with **thinking enabled (`enable_thinking=True`)** versus **thinking disabled (`enable_thinking=False`)**, and does the edit's effect vary by model size (`0.8B`, `2B`, `4B`, `9B`) or thinking mode?

For each of the 4 sizes (`0.8B`, `2B`, `4B`, `9B`), we evaluate a **2 × 2 factorial design** (`16` model-condition cells total):

| Checkpoint | `thinking=off` (`enable_thinking=False`) | `thinking=on` (`enable_thinking=True`) |
| :--- | :--- | :--- |
| **Unedited Instruct** | Baseline (`off`) | Baseline (`on`) |
| **Frozen `tv_asym_fa1.10_mlp0.75_dn0.80`** | Edited (`off`) | Edited (`on`) |

### Frozen Weight Edit & Parity Verification
- Formula: `W_edited = W_base + alpha * (W_instruct - W_base)` computed in `float32` and cast back to checkpoint `bfloat16`.
- Frozen module-type multipliers (zero search on pilot or final sets):
  - `linear_attn.` (GatedDeltaNet): **`0.80`**
  - `self_attn.` (Full Attention): **`1.10`**
  - `.mlp.` (MLP / FFN): **`0.75`**
  - All other matching parameters: **`0.85`**
- **Unified Implementation:** A single chunked CPU-stream `float32 -> bfloat16` implementation (`_apply_tv_unified_cpu` in `run_v4_thinking.py`) is used identically across all four sizes (`0.8B`, `2B`, `4B`, `9B`).
- **Verified CPU vs. GPU Parity (`0.8B`):** Saved to `results/v4_thinking/pilot/cpu_gpu_edit_parity_0.8B.json` — **`320/320` tensors bitwise identical (`max_abs_diff = 0.00e+00`)**.

---

## 2. Pilot Calibration Findings (Strictly Separate Pilot Split)

Three diagnostic pilot checks were run exclusively on disjoint pilot items (`data_v4/*_pilot.json`) before locking this protocol:

1. **Greedy Decoding (`temperature=0.0`) Fails Qwen3.5 Thinking Mode (`results/v4_thinking/pilot/`):**
   - Under `temp=0.0`, unedited `0.8B | think=on` entered severe repetition loops on `28/30` pilot items (`29/30` unclosed `<think>`, `0/10` MATH-500, `0/10` IFEval, `0/10` HumanEval+), even after deriving correct intermediate answers early in `<think>`.
   - Inspecting the local official Qwen3.5 model cards (`models/Qwen3.5-0.8B/README.md` & `models/Qwen3.5-9B/README.md`) confirms that Qwen3.5 explicitly requires non-greedy sampling with `presence_penalty=1.5` (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `repetition_penalty=1.0`) for both thinking and non-thinking reasoning tasks.
2. **Small Output Caps (`2,048` / `4,096`) Artificially Clip Valid Derivations (`results/v4_thinking/pilot_sampled/`):**
   - Even with `presence_penalty=1.5`, capping at `2,048` / `4,096` cut off valid long derivations before `</think>` closed.
3. **Standard `32,768`-Token Budget Pilot (`results/v4_thinking/pilot_32k/`, `3` items/benchmark × `4` conditions on `9B` and `0.8B`):**
   - **`Qwen3.5-9B` (`36/36` items):** **`0/36` cutoffs at 32K**, **`0/36` unclosed `<think>`**, **`0/36` repetition loops**. Notably, `9B | instruct | think=on` cleanly solved a MATH-500 item in `14,919` tokens (`closed=1, ok=1`), confirming that `32,768` (matching Hu et al. and Qwen3.5's README) is necessary to avoid artificial truncation.
   - **`Qwen3.5-0.8B` (`36/36` items):**
     - `thinking=off`: **`0/18` cutoffs**, **`0/18` repetition flags** (including a valid `10,217`-token `tv_asym` MATH solution).
     - `thinking=on`: **`4/18` hit the `32,768` cutoff** (`2/9` Instruct: `math500:test/number_theory/357.json` and `humaneval_plus:HumanEval/149`; `2/9` `tv_asym`: `math500:test/number_theory/357.json` and `humaneval_plus:HumanEval/40`), **all 4 with `repetition_flag=True` and `thinking_closed=False`**. This reproduces Alibaba's explicit warning in `models/Qwen3.5-0.8B/README.md` (lines 855–858) that `0.8B` specifically is prone to non-terminating thinking loops even under recommended sampling parameters.
   - **Decision:** Standardize **`max_tokens = 32,768`** across all benchmarks, both thinking modes, and all four sizes; retain `0.8B` in the full 4-size design; score any 32K cutoff / unclosed thinking block as `ok = 0` under the primary metric; and report cap-hit, unclosed-thinking, missing-answer, and repetition rates separately for every condition.

---

## 3. Benchmarks, Deterministic Option C Subsets & Contamination Control

All items are drawn deterministically (`seed=20261205`) from `data_v4/*_final_pool.json` using **Option C** (`300` total final-test items, clearly labeled as deterministic benchmark subsets rather than full benchmark pools). Zero overlap exists with `data_v4/*_pilot.json` or any of the `5,999` prior project prompts (`data/` and `data_fresh/`), verified in `data_v4/v4_split_manifest.json`. "Freshness" denotes zero prior project exposure, not absence from pretraining corpora.

| Benchmark | Source & License | Subset Size (`n`) | Primary Metric | Secondary Retained Metrics | Ordered IDs SHA256 (`option_c_manifest.json`) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **MATH-500** | `HuggingFaceH4/MATH-500` | **100** (`L1:5, L2:30, L3:23, L4:18, L5:24`) | Exact final-answer math equivalence (`math-verify 0.9.0`) | Extraction method, missing-answer rate | `6f750fefe7f066550bd8fa99ab75646dd015847349fac031b7e6c575e8b2a48f` |
| **Official IFEval** | `google/IFEval` (Apache-2.0) | **120** | Official strict prompt-level accuracy (`instruction_following_eval`) | Loose prompt-level, strict/loose instruction-level | `6ea3ffcefeceef8b41aff4b6a203ed362f1b58b9eb63ebd9cef0dae69e3d2bac` |
| **HumanEval+** | `evalplus 0.3.1` (MIT) | **80** | Pass@1 on augmented `base + plus` tests (isolated OS subprocess, fixed timeout) | Base-only Pass@1, execution status | `a33bf4a471a7133cf7d2bb46b0df49f3dedcaeca466aaa1896e5d117486e8a45` |

- **Manifest File:** `results/v4_thinking/option_c_manifest.json` (`SHA256: 6b2915506f380b07b7dec2a2615d1f859552e439b1adcdd3278f86f405e56c5c`)
- **Final Pool SHA256s:**
  - `math500_final_pool.json`: `da74e797c05c839840453f3d25951b2b0fcfa62d5cbcbb02cce95bbd0bf1f772`
  - `ifeval_final_pool.json`: `eb76f8431be196aab59e53e6c11f35617499fdaaa509d9ca82e509cf1856720f`
  - `humaneval_plus_final_pool.json`: `b1ad35cc52e5836711cf8eca172e84f0b51bef5ac9fab153f83fd122aa8b7dd8`

### Precision & Power Assessment for Option C (`n = 100 / 120 / 80`)
- Under paired item comparisons (assuming discordant pair rate `p_disc ≈ 0.15–0.25`):
  - **MATH-500 (`n=100`):** SE of paired gain `≈ 3.9–5.0 pp` (95% CI half-width `≈ ±7.6–9.8 pp`); 80% power to detect paired shifts `≥ 11–14 pp`.
  - **Official IFEval (`n=120`):** SE `≈ 3.5–4.6 pp` (95% CI half-width `≈ ±6.9–8.9 pp`); paired non-inferiority margin is prespecified at **`-5.0 pp`** (strict prompt-level lower 95% CI bound `> -5.0 pp` required to claim preservation; if the CI crosses `-5.0 pp`, preservation is NOT claimed).
  - **HumanEval+ (`n=80`):** SE `≈ 4.3–5.6 pp` (95% CI half-width `≈ ±8.5–11.0 pp`).
  - **Equal-Benchmark-Weight Composite (`300` items/size):** SE `≈ 2.3–2.9 pp` (95% CI half-width `≈ ±4.5–5.7 pp`).
- Any wide confidence interval spanning zero is reported honestly as **inconclusive**, never as evidence of zero effect or preserved capability.

---

## 4. Generation, Prompting, Delimiter Splitting & Grading Rules

- **Batch Size:** Exact `bs = 1` for every item and condition.
- **Official Chat Template Verification:** `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True, enable_thinking=bool)` is asserted before every inference run:
  - `enable_thinking=False` MUST end with `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
  - `enable_thinking=True` MUST end with `<|im_start|>assistant\n<think>\n`.
- **Decoding Policy (Identical Across Both Modes, All Benchmarks, and All 4 Sizes):**
  - `max_tokens = 32768` (matched budget across `thinking=off` and `thinking=on`)
  - `temperature = 1.0`
  - `top_p = 0.95`
  - `top_k = 20`
  - `presence_penalty = 1.5`
  - `presence_context_size = 32768`
  - `repetition_penalty = 1.0`
  - `seed = 42` (`mx.random.seed(42)` reset before each item generation)
  - Holding sampling parameters identical across `thinking=off` and `thinking=on` cleanly isolates the `enable_thinking` switch without decoding-policy confounding. (Single-seed `seed=42` is locked for Option C given M1 Max 32K wall-clock cost; seed-level stochasticity is noted as an explicit limitation.)
- **Strict Delimiter Splitting (`v4_graders.split_thinking_response`):**
  - When `enable_thinking=True`: split on the first `</think>` tag. Everything before `</think>` is saved as `reasoning_text`; everything after `</think>` (stripping only leading `\r\n`) is saved as `final_text`. If `</think>` is absent (`thinking_closed=False`), `final_text = ""` and the item is scored `ok = 0` (`has_final_answer = False`).
  - When `enable_thinking=False`: `final_text = raw_generation` untouched (zero whitespace/format cleanup so IFEval formatting constraints are never artificially repaired).
- **Per-Item Telemetry Saved:** Every item writes an immutable provenance-bound JSONL record (`protocol_binding_hash` + `origin_run_id` + `origin_timestamp_utc`) containing benchmark/version, item ID, size, checkpoint fingerprint, edit alphas, thinking mode, seed, decoding settings, rendered prompt, raw generation, reasoning text, final text, extracted answer, grader result & version, `ok`, `n_tokens`, `stop_reason`, `hit_cap`, `has_final_answer`, `thinking_closed`, `spurious_think_tag`, `repetition_flag`, `max_char_ngram_repeats`, `max_word_ngram_repeats`, and `elapsed_s`.

---

## 5. Pre-Specified Statistical Analysis Plan

For every `(size, benchmark)` pair, define on identical paired items `i = 1..n`:
- `edit_gain_off = mean_i [ ok(edited, off, i) - ok(instruct, off, i) ]`
- `edit_gain_on  = mean_i [ ok(edited, on,  i) - ok(instruct, on,  i) ]`
- `mode_interaction = edit_gain_on - edit_gain_off = mean_i [ (ok(edited, on, i) - ok(instruct, on, i)) - (ok(edited, off, i) - ok(instruct, off, i)) ]`

### Primary Outcomes & Multiple-Comparison Correction Family
1. **Primary Family (24 paired tests, Holm-Bonferroni corrected at family-wise `alpha = 0.05`):**
   - All `12` `(size × benchmark)` tests of `edit_gain_on` (4 sizes × 3 benchmarks) plus all `12` `(size × benchmark)` tests of `mode_interaction` (4 sizes × 3 benchmarks).
   - Both unadjusted paired p-values and Holm-adjusted `p_holm` are reported alongside 95% paired bootstrap CIs (`10,000` item-level paired resamples) and Newcombe-Wilson paired CIs for `edit_gain_off` and `edit_gain_on`.
2. **Secondary Outcomes (Reported Explicitly as Secondary / Descriptive):**
   - All `12` `(size × benchmark)` paired `edit_gain_off` estimates with 95% paired CIs and exact McNemar p-values.
   - **IFEval Preservation Check:** Two-sided 95% paired CI on `edit_gain_off` and `edit_gain_on` against prespecified non-inferiority margin `-5.0 pp`.
   - **Separate Scaling Slopes (`thinking=off` and `thinking=on`):** Ordinary least squares slope of edit gain vs. `log10(N_params)` (`pp / 10x`), estimated via question-paired benchmark-stratified bootstrap (`10,000` resamples preserving item pairing across checkpoints, modes, and sizes):
     - Reported separately for each individual benchmark (`MATH-500`, `IFEval`, `HumanEval+`), AND
     - Reported as an **equal-benchmark-weight composite** (`1/3 MATH-500 + 1/3 IFEval + 1/3 HumanEval+`) plus item-weighted composite as sensitivity.
   - **Failure-Mode & Efficiency Decomposition:** Per-condition mean/median/p90/max tokens, 32K cap-hit rate, unclosed-thinking rate, missing-answer rate, repetition rate, and runtime (`s/item`, `tok/s`). Gains that track fewer truncations or loops are interpreted as generation-efficiency / failure-reduction benefits rather than automatically claiming stronger underlying reasoning.

---

## 6. Locked Provenance Manifest

- **Code SHA256s:**
  - `run_v4_thinking.py`: `5548073f98d65f62524e9c866dcdfb1e0b2a764b7e087524205406a54b8e97e9`
  - `v4_graders.py`: `1b9f7d6565b193c2bea4ba765b87cac4c8a6d228c706108f36d814ea2aa56193`
  - `setup_v4_benchmarks.py`: `d364e8b7e1575e97d956e6e5562f47e0ec16eb17f525af9bcc6585c31d25ca39`
  - `provenance.py`: `7772bb1a424ae41890497d151b6c25d7ac4a5789d031a0c5bfcb8bfa38f32da2`
  - `interventions.py`: `6581913807d93e054e003e184e9dfa78e3dfe793008106bbd349fb62781f9e22`
- **Packages:** `mlx 0.31.2`, `mlx-lm 0.31.3`, `transformers 5.5.0`, `math-verify 0.9.0`, `evalplus 0.3.1`, `nltk 3.10.4`, `scipy 1.17.1`
- **Checkpoint Fingerprints:**
  - `0.8B`: Base `54419a6d07b7f707a47b2dac` | Instruct `6ae2776d61bd6de2f1c1ed59`
  - `2B`: Base `923b5ea5a5db9c855807ea43` | Instruct `b1174878f88f7a233ba61ea1`
  - `4B`: Base `8b4a4622e9e96804098f0b42` | Instruct `26710481b8adacaa409cff27`
  - `9B`: Base `36dd205beea2a7ec7036c848` | Instruct `4d7b096aaa0879be0f8e9864`
