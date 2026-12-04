# Preregistered Fresh Out-of-Sample Confirmation Protocol (`v3_preregistered`)

- **Timestamp (UTC):** 2026-12-03T23:46:00Z
- **Status:** LOCKED BEFORE FRESH SPLIT CONSTRUCTION OR MODEL EVALUATION
- **Scope:** Fresh, zero-overlap out-of-sample confirmation of the frozen module-asymmetric Task-Vector intervention identified in the prior exploratory (`results/`) and harmonized (`results/v2_uniform/`) studies across the four dense Qwen3.5 scales (`0.8B`, `2B`, `4B`, `9B`).

---

## 1. Frozen Intervention & Zero Selection Policy

- **No DEV sweep or candidate selection is permitted.**
- **Models evaluated per size (`0.8B`, `2B`, `4B`, `9B`):**
  1. Frozen unedited **`Qwen3.5-{size}` (Instruct)** — paired baseline reference.
  2. Frozen **`tv_asym_fa1.10_mlp0.75_dn0.80`** applied to Base→Instruct weights (`W_base + alpha_m * (W_inst - W_base)`):
     - `linear_deltanet` (`linear_attn.*`): `alpha = 0.80`
     - `full_attn` (`self_attn.*`): `alpha = 1.10`
     - `mlp` (`mlp.*`): `alpha = 0.75`
     - `other` (embeddings, norms, lm_head): `alpha = 0.85`
- **Batching & numerical policy:** **Exact `bs=1` across ALL scoring paths** (`mc_bs=1`, `mmlu_bs=1`, single-item greedy GSM8K `temp=0.0, max_tokens=220`, single-chunk WikiText-2 `chunk_len=512`), eliminating BF16 batch-padding drift completely.

---

## 2. Fresh Zero-Overlap Evaluation Suite (`n = 2,500` items + `51,100` WT2 tokens)

All items are programmatically verified to have **zero exact or whitespace/case-normalized prompt overlap** with every cached DEV and TEST split in `wsp_scaling/data/` (deterministic seed `2026` where subsampling is used):

1. **OpenBookQA (`openbookqa_fresh`, `n = 500`):** Full official `allenai/openbookqa` (`main`) `test` split (4-choice length-normalized MC; brand-new benchmark never evaluated previously).
2. **MMLU-Pro Fresh (`mmlu_pro_fresh`, `n = 700`):** 50 unused items per category × 14 categories from `TIGER-Lab/MMLU-Pro` `test`, strictly disjoint from `mmlu_pro_dev.json` and `mmlu_pro_test.json` (10-way single-token letter log-prob).
3. **HellaSwag Fresh (`hellaswag_fresh`, `n = 600`):** 600 unused items from `Rowan/hellaswag` `validation`, strictly disjoint from `hellaswag_dev.json` and `hellaswag_test.json` (4-choice length-normalized MC).
4. **CommonsenseQA (`commonsenseqa_fresh`, `n = 600`):** 600 items from official `tau/commonsense_qa` `validation` (5-choice length-normalized MC; brand-new benchmark never evaluated previously).
5. **GSM8K Fresh (`gsm8k_fresh`, `n = 100`):** 100 unused problems from `openai/gsm8k` (`main`) `test`, strictly disjoint from `gsm8k_splits.json["dev"]` and `gsm8k_splits.json["test"]` (same 4-shot prompt, greedy `temp=0.0, max_tokens=220`).
6. **WikiText-2 Fresh (`wikitext2_fresh`, `100` chunks × `512` tokens = `51,100` scored tokens):** Chunks `100..199` (strictly disjoint token offset after chunks `0..99` used in prior studies) of `Salesforce/wikitext` (`wikitext-2-raw-v1`) `test`.

*(If any upstream benchmark has fewer than the target count after deduplication, the exact realized count will be logged before any model evaluation begins; no benchmark substitution or cherry-picking is permitted after inference starts.)*

---

## 3. Preregistered Hypotheses & Statistical Analysis Plan

- **Primary Endpoint 1 (Diminishing Accuracy-Gain Scaling Slope — H1):**
  - Question-paired, benchmark-stratified bootstrap (`n_boot = 5,000`, `seed = 42`) of the OLS slope of micro-averaged accuracy difference `Δ(tv_asym − Instruct)` (in percentage points) on $\log_{10}(\text{params})$ across `0.8B`, `2B`, `4B`, `9B` (`n = 2,500` paired items).
  - **Confirmation criterion for H1:** Observed slope `< 0` and 95% bootstrap percentile CI upper bound `< 0`.
  - Equal-benchmark-weight macro slope and per-benchmark slopes will be reported alongside as secondary descriptive sensitivity checks.

- **Primary Endpoint 2 (Per-Size Aggregate Accuracy Gain — H2):**
  - Exact two-sided McNemar test on aggregate discordant pairs (`n = 2,500`) per size, with Holm-Bonferroni correction across the 4 scales (`m = 4`) and both paired bootstrap and Newcombe-Wilson 95% CIs.
  - **Confirmation criterion for H2:** Significant positive aggregate accuracy recovery at `0.8B` and `2B` (`Holm p < 0.05`); `4B` and `9B` reported transparently regardless of significance.

- **Primary Endpoint 3 (Scale-Invariant Perplexity Recovery — H3):**
  - Paired chunk-level NLL/PPL comparison on the 100 unseen WikiText-2 chunks (`100..199`) at all 4 scales (paired $z$-score, sign test, chunks improved / 100).
  - **Confirmation criterion for H3:** Lower perplexity (`ΔPPL < 0`, paired $z < -5.0$, and `> 80/100` chunks improved) across all 4 scales (`0.8B`, `2B`, `4B`, `9B`).

---

## 4. Artifact & Provenance Commitments

- All outputs saved strictly under `wsp_scaling/results/v3_preregistered/` without modifying any files in `results/` or `results/v2_uniform/`.
- Every per-size artifact records pre-run checkpoint shard SHA256s, fresh dataset file SHA256s, exact ordered item IDs, `PREREGISTRATION.md` SHA256, runner script SHA256, and full per-item predictions, flags, margins, option scores, and WT2 chunk NLLs.
- All results (whether positive, null, or negative relative to H1–H3) will be reported in full in the paper and public repository.
