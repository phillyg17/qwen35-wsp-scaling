# v4_thinking Preregistered Protocol: Frozen Task-Vector Edit Under Thinking Off vs. Thinking On

- **Protocol Version:** **v2.0 — Pre-Run Amendment (Full Option A on RunPod H100 80GB SXM via vLLM BF16)**
- **Status:** **LOCKED BEFORE OPTION A FINAL-TEST INFERENCE**
- **v1.0 Lock Commit:** `10189f0` (`2026-12-06T05:37:00Z`, Option C local MLX protocol)
- **v2.0 Amendment Timestamp (UTC):** `2026-12-06T15:45:00Z`
- **Author:** the author
- **Prior Frozen Artifacts Preserved:** All prior `results/`, `results/v2_uniform/`, `results/v3_preregistered/`, `data/`, and `data_fresh/` artifacts remain strictly unmodified. All new Option A outputs are written exclusively under `results/v4_thinking/option_a_h100/`.
- **Why v2.0 Was Amended Before Completing Inference:** During the first hour of Option C on local Apple Silicon M1 Max (`bs=1`), `Qwen3.5-0.8B | instruct | think=off | math500` completed `50/100` items (`mean = 8,495` tok, `71.4s/item`, `1/50` 32K cutoff on `test/number_theory/483.json`), projecting `~3–4 days` for Option C on M1 Max. That partial 50-item MLX file was archived to `results/v4_thinking/archive_m1_partial/` (never mixed with final Option A data). Moving all four sizes (`0.8B`, `2B`, `4B`, `9B`) onto a single **RunPod NVIDIA H100 80GB SXM** (`vLLM >= 0.17.0` BF16) preserves 100% backend uniformity across sizes while upgrading from Option C (`300` items) to **Option A (ALL `1,151` non-pilot final-pool items)** for substantially higher statistical power.
- **External Timestamping:** This amended protocol, `option_a_manifest.json`, `run_v4_thinking_vllm.py`, and `cloud_setup.sh` are committed and pushed to GitHub (`phillyg17/qwen35-wsp-scaling`) **prior to starting the RunPod H100 pod or executing any Option A inference**.

---

## 1. Research Question & Experimental Design

Does the frozen module-asymmetric Task-Vector weight edit (`tv_asym_fa1.10_mlp0.75_dn0.80`, carried forward with zero DEV search from Stages 1–3) improve performance when Qwen3.5 Instruct models generate free-form answers with **thinking enabled (`enable_thinking=True`)** versus **thinking disabled (`enable_thinking=False`)**, and does the edit's effect vary by model size (`0.8B`, `2B`, `4B`, `9B`) or thinking mode?

For each of the 4 sizes (`0.8B`, `2B`, `4B`, `9B`), we evaluate a **2 × 2 factorial design** (`16` model-condition cells total, `18,416` total generations):

| Checkpoint | `thinking=off` (`enable_thinking=False`) | `thinking=on` (`enable_thinking=True`) |
| :--- | :--- | :--- |
| **Unedited Instruct** | Baseline (`off`) | Baseline (`on`) |
| **Frozen `tv_asym_fa1.10_mlp0.75_dn0.80`** | Edited (`off`) | Edited (`on`) |

### Frozen Weight Edit & Parity Verification
- Formula: `W_edited = W_base + alpha * (W_instruct - W_base)` computed in `float32` on CPU and cast back to checkpoint `bfloat16`.
- Frozen module-type multipliers (zero search on pilot or final sets):
  - `linear_attn.` (GatedDeltaNet): **`0.80`**
  - `self_attn.` (Full Attention): **`1.10`**
  - `.mlp.` (MLP / FFN): **`0.75`**
  - All other matching language-model / `lm_head` weights: **`0.85`**
  - Vision (`model.visual.*`) and MTP (`mtp.*`) tensors are copied untouched (`--language-model-only` text evaluation).
- **Unified Implementation Across All 4 Sizes:** Shard-by-shard CPU `safetensors.safe_open` `float32 -> bfloat16` blending (`build_edited_hf_checkpoint` in `run_v4_thinking_vllm.py`), matching the verified MLX CPU blend semantics (`320/320` tensors bitwise identical to GPU blend on `0.8B`, `max_abs_diff = 0.00e+00`, saved in `results/v4_thinking/pilot/cpu_gpu_edit_parity_0.8B.json`).

---

## 2. Pilot Calibration Findings (Strictly Separate Pilot Split)

Three diagnostic pilot checks were run exclusively on disjoint pilot items (`data_v4/*_pilot.json`) before locking this protocol:

1. **Greedy Decoding (`temperature=0.0`) Fails Qwen3.5 Thinking Mode (`results/v4_thinking/pilot/`):**
   - Under `temp=0.0`, unedited `0.8B | think=on` entered severe repetition loops on `28/30` pilot items (`29/30` unclosed `<think>`, `0/10` MATH-500, `0/10` IFEval, `0/10` HumanEval+).
   - Official Qwen3.5 model cards (`models/Qwen3.5-0.8B/README.md` & `models/Qwen3.5-9B/README.md`) confirm Qwen3.5 requires non-greedy sampling with `presence_penalty=1.5` (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `repetition_penalty=1.0`) for both thinking and non-thinking reasoning tasks.
2. **Small Output Caps (`2,048` / `4,096`) Artificially Clip Valid Derivations (`results/v4_thinking/pilot_sampled/`):**
   - Capping at `2,048` / `4,096` truncated valid derivations before `</think>` closed.
3. **Standard `32,768`-Token Budget Pilot (`results/v4_thinking/pilot_32k/`, `3` items/benchmark × `4` conditions on `9B` and `0.8B`):**
   - **`Qwen3.5-9B` (`36/36` items):** **`0/36` cutoffs at 32K**, **`0/36` unclosed `<think>`**, **`0/36` repetition loops** (including a valid `14,919`-token MATH-500 derivation that closed cleanly and scored `ok=1`).
   - **`Qwen3.5-0.8B` (`36/36` items):** `0/18` cutoffs with `thinking=off`; **`4/18` hit 32K with `thinking=on`** (`2/9` Instruct, `2/9` `tv_asym`, all 4 with `repetition_flag=True` and `thinking_closed=False`), reproducing Alibaba's explicit `0.8B` model-card warning (`models/Qwen3.5-0.8B/README.md`, lines 855–858).
   - **Decision:** Standardize **`max_tokens = 32,768`** (with `max_model_len = 36,864` so full prompts never clip generation) across all benchmarks, both thinking modes, and all four sizes; retain `0.8B`; score any 32K cutoff / unclosed thinking block as `ok = 0` under the primary metric; and report cap-hit, unclosed-thinking, missing-answer, and repetition rates separately.

---

## 3. Benchmarks, Full-Pool Option A Manifest & Contamination Control

**Option A** evaluates **100% of the disjoint final-test pools** (`1,151` total items per size/condition; pilot items excluded). Zero overlap exists with `data_v4/*_pilot.json` or any of the `5,999` prior project prompts (`data/` and `data_fresh/`), verified in `data_v4/v4_split_manifest.json`. "Freshness" denotes zero prior project exposure, not absence from pretraining corpora.

| Benchmark | Source & License | Option A Size (`n`) | Primary Metric | Secondary Retained Metrics | Ordered IDs SHA256 (`option_a_manifest.json`) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **MATH-500** | `HuggingFaceH4/MATH-500` | **480** (all non-pilot items) | Exact final-answer math equivalence (`math-verify 0.9.0`) | Extraction method, missing-answer rate | `91432da28221f4e202efc9b0dfc6afa61a8338bc6f1f36fe978067b6bba63777` |
| **Official IFEval** | `google/IFEval` (Apache-2.0) | **521** (all non-pilot items) | Official strict prompt-level accuracy (`instruction_following_eval`) | Loose prompt-level, strict/loose instruction-level | `62413396a2a47a9b5af92eba83ed0694a5b7cb3d2c609000ec30123750952066` |
| **HumanEval+** | `evalplus 0.3.1` (MIT) | **150** (all non-pilot items) | Pass@1 on augmented `base + plus` tests (isolated OS subprocess, fixed timeout) | Base-only Pass@1, execution status | `27dad3a049a5b78a7469b210a34bbeac790059970ac1f837f0bea6636431929c` |

- **Manifest File:** `results/v4_thinking/option_a_manifest.json` (`SHA256: b100c5b9e6b4875e009330b6168a8b5799256935c0a9a212d8d9fae0d686e392`)
- **Final Pool SHA256s:**
  - `math500_final_pool.json`: `da74e797c05c839840453f3d25951b2b0fcfa62d5cbcbb02cce95bbd0bf1f772`
  - `ifeval_final_pool.json`: `eb76f8431be196aab59e53e6c11f35617499fdaaa509d9ca82e509cf1856720f`
  - `humaneval_plus_final_pool.json`: `b1ad35cc52e5836711cf8eca172e84f0b51bef5ac9fab153f83fd122aa8b7dd8`

### Precision & Power Assessment for Option A (`n = 480 / 521 / 150`)
- Under paired item comparisons (assuming discordant pair rate `p_disc ≈ 0.15–0.25`):
  - **MATH-500 (`n=480`):** SE `≈ 1.8–2.3 pp` (95% CI half-width `≈ ±3.5–4.5 pp`); 80% power to detect paired shifts `≥ 5.0–6.4 pp`.
  - **Official IFEval (`n=521`):** SE `≈ 1.7–2.2 pp` (95% CI half-width `≈ ±3.3–4.3 pp`); prespecified paired non-inferiority margin **`-4.0 pp`** (strict prompt-level lower 95% CI bound `> -4.0 pp` required to claim preservation; otherwise preservation is NOT claimed).
  - **HumanEval+ (`n=150`):** SE `≈ 3.2–4.1 pp` (95% CI half-width `≈ ±6.2–8.0 pp`).
  - **Equal-Benchmark-Weight Composite (`1,151` items/size):** SE `≈ 1.3–1.7 pp` (95% CI half-width `≈ ±2.6–3.3 pp`).
- Any confidence interval spanning zero or crossing the non-inferiority bound is reported honestly as **inconclusive**, never as evidence of zero effect or preserved capability.

---

## 4. Generation, Prompting, Delimiter Splitting & Grading Rules

- **Hardware & Backend (Identical Across All 4 Sizes & All 16 Conditions):** Single **NVIDIA H100 80GB SXM** running `vLLM >= 0.17.0` in native **`bfloat16`** with `--language-model-only`, `max_model_len = 36864`, and continuous batching (`chunk_size = 64`). A pre-run `bs=1` (`max_num_seqs=1`) vs. batched (`max_num_seqs=32`) greedy parity check on `0.8B` (`10` pilot MATH-500 items) is recorded to `results/v4_thinking/option_a_h100/h100_vllm_batch_parity_0.8B.json`.
- **Official Chat Template & Exact Tokenization Verification:**
  - `enable_thinking=False` MUST end with `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
  - `enable_thinking=True` MUST end with `<|im_start|>assistant\n<think>\n`.
  - Exact `prompt_token_ids` (`add_special_tokens=False`) are passed to vLLM; `skip_special_tokens=True` strips `<|im_end|>` (`248046`) and `<|endoftext|>` (`248044`) while preserving non-special `<think>` (`248068`) and `</think>` (`248069`) verbatim (asserted before GPU allocation).
- **Decoding Policy (Held Constant Across Both Modes, All Benchmarks, and All 4 Sizes):**
  - `max_tokens = 32768` (matched budget across `thinking=off` and `thinking=on`)
  - `temperature = 1.0`
  - `top_p = 0.95`
  - `top_k = 20`
  - `presence_penalty = 1.5` (full-sequence OpenAI/vLLM presence penalty)
  - `repetition_penalty = 1.0`
  - `seed = 42`
  - Holding sampling parameters identical across `thinking=off` and `thinking=on` isolates the `enable_thinking` switch without decoding-policy confounding. (Single-seed `seed=42` is locked for Option A; seed-level stochasticity is noted as a documented limitation.)
- **Strict Delimiter Splitting (`v4_graders.split_thinking_response`):**
  - `enable_thinking=True`: split on the first `</think>` tag; if absent (`thinking_closed=False`), `final_text = ""` and `ok = 0` (`has_final_answer = False`).
  - `enable_thinking=False`: `final_text = raw_generation` untouched (zero whitespace/format cleanup so IFEval formatting violations are never repaired).
- **Per-Item Provenance & Telemetry:** Every item writes a provenance-bound JSONL record (`protocol_binding_hash` + `origin_run_id` + `origin_timestamp_utc`) with full text, reasoning text, final text, extracted answer, grader result/version, `ok`, `n_tokens`, `stop_reason`, `hit_cap`, `has_final_answer`, `thinking_closed`, `spurious_think_tag`, `repetition_flag`, `max_char_ngram_repeats`, `max_word_ngram_repeats`, and `elapsed_s`.

---

## 5. Pre-Specified Statistical Analysis Plan

For every `(size, benchmark)` pair, define on identical paired items `i = 1..n`:
- `edit_gain_off = mean_i [ ok(edited, off, i) - ok(instruct, off, i) ]`
- `edit_gain_on  = mean_i [ ok(edited, on,  i) - ok(instruct, on,  i) ]`
- `mode_interaction = edit_gain_on - edit_gain_off`

### Primary Outcomes & Multiple-Comparison Correction Family
1. **Primary Family (24 paired tests, Holm-Bonferroni corrected at family-wise `alpha = 0.05`):**
   - All `12` `(size × benchmark)` tests of `edit_gain_on` plus all `12` `(size × benchmark)` tests of `mode_interaction`.
   - Report unadjusted paired p-values, Holm-adjusted `p_holm`, 95% paired item-bootstrap CIs (`10,000` resamples), and Newcombe-Wilson paired CIs.
2. **Secondary Outcomes:**
   - All `12` `(size × benchmark)` paired `edit_gain_off` estimates with 95% paired CIs and exact McNemar p-values.
   - **IFEval Preservation Check:** Two-sided 95% paired CI on `edit_gain_off` and `edit_gain_on` against prespecified non-inferiority margin **`-4.0 pp`**.
   - **Separate Scaling Slopes (`thinking=off` and `thinking=on`):** OLS slope of edit gain vs. `log10(N_params)` (`pp / 10x`) via question-paired benchmark-stratified bootstrap (`10,000` resamples), reported separately for each benchmark AND as an **equal-benchmark-weight composite** (`1/3 MATH-500 + 1/3 IFEval + 1/3 HumanEval+`) plus item-weighted composite sensitivity.
   - **Failure-Mode & Efficiency Decomposition:** Per-condition mean/median/p90/max tokens, 32K cap-hit rate, unclosed-thinking rate, missing-answer rate, repetition rate, and runtime (`tok/s`, wall time). Gains tracking fewer truncations or loops are interpreted as failure-reduction / generation-efficiency effects rather than automatically claiming stronger underlying reasoning.

---

## 6. Locked Provenance Manifest

- **Code SHA256s:**
  - `run_v4_thinking_vllm.py`: `5cbf03641440bfbbbc87a917614a5660eaf68a5a148b3a0b77c95a58d6a4b90f`
  - `cloud_setup.sh`: `c92c9a0bdbc5d6cb0a29f497d1411215d2a9e1942381a0788f900d43e86255ed`
  - `v4_graders.py`: `1b9f7d6565b193c2bea4ba765b87cac4c8a6d228c706108f36d814ea2aa56193`
  - `setup_v4_benchmarks.py`: `d364e8b7e1575e97d956e6e5562f47e0ec16eb17f525af9bcc6585c31d25ca39`
  - `provenance.py`: `7772bb1a424ae41890497d151b6c25d7ac4a5789d031a0c5bfcb8bfa38f32da2`
- **Checkpoint Fingerprints (HuggingFace Official BF16):**
  - `0.8B`: Base `54419a6d07b7f707a47b2dac` | Instruct `6ae2776d61bd6de2f1c1ed59`
  - `2B`: Base `923b5ea5a5db9c855807ea43` | Instruct `b1174878f88f7a233ba61ea1`
  - `4B`: Base `8b4a4622e9e96804098f0b42` | Instruct `26710481b8adacaa409cff27`
  - `9B`: Base `36dd205beea2a7ec7036c848` | Instruct `4d7b096aaa0879be0f8e9864`
