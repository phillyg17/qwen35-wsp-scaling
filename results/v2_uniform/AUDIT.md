# Audit of v2_uniform — December 3, 2026

Verdict: the saved four-scale Task-Vector results and paired scaling calculation pass the artifact/statistical audit. Proceed with analysis, subject to the reporting and validation qualifications below. This is not an independent reproduction of model inference.

## Verified

- Four complete report/raw pairs, with matching run IDs, selected edits and full provenance.
- Identical inference/selection source hashes across all four runs; the current source matches those hashes except `summarize_scaling.py`, which was subsequently updated. Package metadata agree (MLX itself is recorded as `unknown`).
- Identical ordered DEV/TEST manifests and dataset content hashes, matching the current cached data. MMLU DEV uses the revised stratified sampler. No exact full-content overlap was found between cached DEV and TEST records in the four multiple-choice benchmarks. This check does not establish absence of semantic duplicates or pretraining contamination.
- Identical 11-candidate grids and alpha values. Independently recomputed guarded DEV scores select `tv_asym_fa1.10_mlp0.75_dn0.80` at every size; it also passes the deployable selector at every size. Alphas are [DeltaNet .80, full attention 1.10, MLP .75, other .85].
- All 24 binary comparisons (five benchmarks plus aggregate at each size), including paired confidence intervals and flip counts, reproduce exactly from raw flags. Exact McNemar p-values were additionally verified using an independent integer-binomial calculation. All four WikiText comparisons reproduce from the saved chunk NLLs.
- The paired slope bootstrap reproduces exactly, including an independent implementation that first projects each question's cross-size differences onto centered log model size. Same question indices are resampled across sizes within benchmark strata.
- HellaSwag has two collisions in upstream IDs. The summary's content-hash resolution verifies the underlying dataset file and resolves these to distinct full-content keys. WinoGrande's derived content IDs are unique. Neither issue currently breaks pairing.
- The existing Markdown summary reproduces exactly when regenerated in a temporary directory; original results were not overwritten.
- All 1,800 saved chat generations were regraded with the current graders/answer extractor; no stored grade or parsed-answer mismatches. All saved chat comparisons versus Instruct and Base and stored non-inferiority decisions also reproduce.
- Seven CPU regression tests pass. No model inference or full checkpoint rehashing was performed in this audit.

## Result

| Size | Instruct correct / 3,572 | Edited correct | Gain (percentage points) | Holm p | Relative error reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 1,534 | 1,585 | +1.428 | .001100 | 2.502% |
| 2B | 1,767 | 1,813 | +1.288 | .001125 | 2.548% |
| 4B | 2,173 | 2,201 | +0.784 | .035084 | 2.001% |
| 9B | 2,303 | 2,309 | +0.168 | .642667 | 0.473% |

Primary paired slope: **−1.224 percentage points per 10× parameters**, 95% percentile interval **[−2.108, −0.354]**, bootstrap SE 0.450, 5,000 draws, seed 42. This supports diminishing absolute gains for this selected Task-Vector procedure on this benchmark mixture over 0.8B–9B. It does not establish a general WSP scaling law or predict 27B performance.

Benchmark-specific descriptive slopes (pp/10×): ARC −1.217; MMLU-Pro +0.326; HellaSwag −2.251; WinoGrande −1.789; GSM8K −0.356. The decline is not uniform across tasks. An equal-benchmark-weight point estimate is also negative (−1.057); this is a sensitivity calculation, not an additional preregistered result. Micro weighting is dominated by the larger benchmark samples; GSM8K contributes only 100/3,572 items. The primary interval is conditional on these trained checkpoints, benchmark sample, and selected edits; it excludes independent discovery/training variability.

## Resolve before publication or stronger claims

1. **Describe this as a corrected, harmonized rerun, not fresh independent confirmation.** These TEST questions were examined during the earlier exploratory series. DEV-only candidate selection within v2 is supported by the code, but it does not erase prior TEST exposure or protocol revisions. Replace the blanket “Untouched TEST Results” title and distinguish held-out-from-selection from never-before-examined data. Fresh independent confirmation would require a frozen protocol evaluated on new held-out data. No timestamped preregistration was identified in the inspected project files.

2. **Disclose batch differences and narrow the numerical validation claim.** MC/MMLU batch sizes are 32/16 at 0.8B and 2B, 24/12 at 4B, and 16/8 at 9B. WinoGrande uses 1 throughout. Each recorded preflight passes with zero option flips, but it covers only 16 DEV items per scoring path on unedited Instruct. HellaSwag itself and edited models are not checked. Maximum MMLU per-option score drift reaches .29605 at 9B against the .30 threshold. This is not evidence of an observed result error, but the check cannot certify full-benchmark invariance. Before claiming numerical robustness, use a frozen larger DEV validation sample including HellaSwag on both Instruct and the selected edit; compare actual run batches with a common reference setting. Investigate disagreements before deciding whether affected evaluations need rerunning. Do not tune tolerances against TEST outcomes.

3. **Correct the missing Base-control presentation.** The Task-Vector table says “with Explicit Base Control,” but every Base accuracy is `nan%`: this directory contains no harmonized Base benchmark reports. The paired reference actually audited here is Instruct. Rename the section/column or provide separately identified compatible Base evaluations. Chat Base evaluations do not fill this missing standard-benchmark control. Do not silently insert historical Base numbers from a different protocol.

4. **Do not claim chat preservation at every size.** All current chat runs use GSM maximum **5,000**, IF maximum 256, and thinking disabled—not 384 or 768. Document the cap change and retain the archived shorter-cap runs as a separate protocol. For the selected asymmetric edit, combined non-inferiority passes only at 2B. On separate tasks at 2B, IF passes the −5 pp margin, but chat GSM's lower bound is −5.066 pp, narrowly failing. The 0.8B IF point estimate drops 7.5 pp; this does not by itself prove harm, but preservation is unestablished. At 4B/9B a zero combined point difference is also insufficient for non-inferiority. These are small, task-specific controls, not broad assurances of chat quality.

5. **Report cap hits as well as accuracy.** Instruct/selected-edit chat GSM cap-hit counts are 7/5 at 0.8B, 2/2 at 2B, 1/0 at 4B, and 0/1 at 9B (50 questions each). Selected-edit IF cap hits are 2, 0, 0, 1 (40 prompts each). A cap hit does not necessarily imply a missing answer; inspect full generations and distinguish resource-budget behavior from correctness. Do not silently remove capped cases or further change caps based on TEST results.

No statistical mismatch found here requires automatically rerunning all four models. Preserve this result set and its analysis code before the next stage. The most valuable immediate work is accurate reporting and the bounded numerical sensitivity check, rather than another unfocused search over edits.
