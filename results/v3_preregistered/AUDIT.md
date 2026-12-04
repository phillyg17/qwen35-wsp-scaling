# Fresh-confirmation audit — December 4, 2026

**Verdict: numerical/artifact checks pass; all three written decision rules are met. Interpretation needs correction, and the 9B implementation/resume provenance needs a documented follow-up before an unqualified reproducibility claim.**

## Verified results

| Size | Instruct correct / 2,498 | Edited correct | Gain (pp) | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 829 | 871 | +1.681 | 0.0001580340 |
| 2B | 1,011 | 1,061 | +2.002 | 0.0000031385 |
| 4B | 1,323 | 1,347 | +0.961 | 0.0172095956 |
| 9B | 1,415 | 1,409 | −0.240 | 0.5613807443 |

The independent question-paired, benchmark-stratified bootstrap reproduces the reported slope **−1.921 pp/10×**, 95% percentile interval **[−2.942, −0.909]**, SE **0.521**, using 5,000 draws and seed 42. This supports the specified negative size/gain association on the fresh suite. It does not imply every benchmark has a negative slope or that gains decrease monotonically at every adjacent size.

H1 passes its negative-slope/upper-CI-below-zero rule. H2 passes its Holm-significant-positive-gain rule at 0.8B and 2B; 4B also passes its size-specific Holm test. H3 passes its written rule of reduced PPL, paired z < −5, and >80 improved chunks at every size; all 100 chunks improve at each size.

## Checks performed

- Report/raw run IDs, full provenance, frozen edit definitions, checkpoint manifests against v2, and fresh file hashes match. The preregistration SHA256 matches all four runs and the fresh manifest: `0a0c3bff2a916d7cf464b28ae25d492f38698c006dc6398addc3e1c94f112102`.
- Realized counts are OpenBookQA 498, MMLU-Pro 700, HellaSwag 600, CommonsenseQA 600, GSM8K 100. MMLU has exactly 50 questions per category. The preregistration explicitly permits reduced counts after deduplication. The 2,498 count is recorded in the fresh manifest, rather than inferred after inspecting results.
- Independently checked all fresh prompts/questions against earlier cached DEV/TEST/few-shot records, with whitespace/case normalization and an additional question-stem check removing wrappers/options. No overlaps found. No within-fresh duplicate stems found. Exact ordered item IDs and cross-size manifests match.
- All 19,184 multiple-choice records have consistent scores, argmax predictions, gold-derived flags, margins, array lengths and totals, allowing for six-decimal serialization. All 800 GSM generations were reparsed and regraded; stored predictions and flags reproduce.
- All 24 paired binary comparisons and four WikiText comparisons reproduce from raw outcomes. McNemar p-values were additionally checked using an independent integer-binomial calculation; stored rounded p-values and Holm adjustments match. The independent slope computation projects each question's cross-size effect onto centered log model size before resampling.
- Both JSON and Markdown summaries regenerate identically in a temporary directory. All seven existing CPU regression tests pass; these are not a complete test suite for the new runner.
- WikiText source hash matches the earlier source. The inspected evaluator uses chunks 100–199, while the earlier evaluator used 0–99; both use the same tokenizer/chunking convention. All new raw arrays contain 100 finite chunk NLLs. Actual token offsets are established by code/configuration inspection, not a new inference run or saved per-token chunk-ID reconstruction.

No model inference was repeated, and large weight files were not rehashed during this audit. This verifies saved outputs and their recorded provenance, not an independent execution of the experiment or upstream benchmark-label reconstruction.

## Required reporting corrections

1. **H3 does not demonstrate scale invariance.** Its registered acceptance criterion tests improvement at every size, not equality/equivalence of effect magnitudes across sizes. Report “PPL improvement at all four scales; H3's prespecified operational criterion met.” Keep the original preregistration unchanged and explain the narrower interpretation in the results. Observed relative PPL reductions are 11.817%, 8.620%, 9.720%, and 9.648%; no equivalence margin or scale-invariance test was specified. Contiguous WikiText chunks may be dependent; treat the chunk z statistic as the registered descriptive statistic, not proof of independent-document generalization.

2. **Replace “9B null replicated” with “no statistically significant 9B accuracy gain detected.”** The point estimate is negative and the interval spans zero. Neither this result nor the earlier nonsignificant result establishes equivalence or an exactly zero effect. This was not required by H2's acceptance rule.

3. **Qualify “completely unseen.”** The overlap check supports “new to this project's cached evaluation items,” not “unseen during model pretraining” or semantic independence from public benchmark material. The WikiText segment is new to this evaluation, within the same corpus and potentially related articles.

4. **Describe the preregistration evidence accurately.** Local filesystem times place the preregistration at 2026-12-03 23:46:28 UTC, the fresh manifest at 23:49:55, and the first recorded run at 2026-12-04 01:40:08. This is consistent with prospective local registration. A local timestamp/hash is not independently timestamped proof of when the plan was fixed; no external registration record was found in the inspected artifacts. Preserve any contemporaneous commit, public registration, or immutable log if available. Do not retroactively alter the locked document.

5. Render small p-values using scientific notation or bounds rather than `0.0000`. For 2B, raw p ≈ 3.14e−6 (Holm ≈ 1.26e−5 using unrounded p); tiny differences from correcting already-rounded p-values do not affect any verdict.

## Implementation/provenance follow-up

The runner changed between the first three sizes and 9B:

- 0.8B/2B/4B recorded `run_fresh_confirmation.py` SHA256 `062b0ee715b2d000f34df4af440a521da145c9baecf0a927af756f489e8186ab`.
- 9B recorded the current SHA256 `92f6d4b9d1a01bf124a0ea930cc1508c8cd033bdd683a586358f6a4ff0149fd7`.
- The current script contains a CPU-stream task-vector blending path for 9B and an Instruct-result resume cache. I did not locate the earlier source snapshot or an attributable execution log in the inspected project files, so an exact source diff and actual cache-reuse history remain unverified.

Preserve the earlier source snapshot and document the reason/change before publication. Validate that the CPU blending path realizes the intended frozen edit, preferably by comparing resulting edited tensor hashes with the original path where feasible. The formula is the same in the inspected source, but CPU/GPU bitwise equivalence should not be assumed.

The resume cache checks only the Instruct checkpoint fingerprint and fresh dataset hashes. It does **not** bind cached outcomes to evaluator/script hashes, decoding settings, preregistration hash, or the original baseline run metadata; the cache is deleted after completion. If a baseline was reused, the final file can attribute it to the later run's provenance without preserving its original provenance. For future runs, store and verify these fields and preserve the baseline's original run ID/provenance in the final artifact. For this completed series, recover the baseline log/snapshot if it was resumed and document it. This is a provenance limitation, not evidence that the reported predictions are wrong; the numerical audit alone does not justify an automatic full rerun.

A small additional guard is warranted in `summarize_v3`: require exactly the planned four sizes before emitting the all-size hypothesis verdicts. Currently H2 skips missing target sizes and H3 checks only available sizes. The completed dataset contains all four, so this does not affect the present verdicts.

## Appropriate conclusion

The frozen asymmetric Task-Vector edit improves fresh-suite accuracy significantly at the smaller tested sizes, with a negative size/gain association and no detected accuracy gain at 9B. It reduces WikiText perplexity at all four sizes. The recorded outcomes meet the local protocol's operational confirmation criteria. Claims of scale-invariant effect magnitude, a replicated zero effect, or externally authenticated preregistration exceed what these artifacts establish.
