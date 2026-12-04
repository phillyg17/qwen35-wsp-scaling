# Base bs=1 control audit

Verdict: PASS for the completed four-scale artifacts and arithmetic. All four Base evaluations are complete, not just the initial 0.8B ARC stage. No discrepancy requiring an inference rerun was found.

## Verified

- Matching Base checkpoint manifests, dataset hashes, ordered item manifests, package metadata, and original/sensitivity run references across all four sizes.
- Evaluator/statistics/benchmark source hashes match the previously audited sensitivity runs and current source. Each Base artifact includes the current Base-control script hash. Source calls explicitly use bs=1 for ARC, MMLU, HellaSwag and WinoGrande; GSM uses single-item generation, the same 220-token cap and few-shot format as the original standard benchmark; WikiText uses 100 chunks of length 512.
- All 13,888 multiple-choice item records have consistent predictions, correctness flags, option-score maxima and margins, allowing for six-decimal serialization. All 400 GSM parsed-answer records reproduce their correctness flags against cached gold answers. GSM full generations are not retained by this evaluator, so parsing from the original generated text cannot be independently audited here.
- All 72 binary comparisons (three pairings × five benchmarks plus aggregate × four sizes) reproduce from the saved outcomes. All 12 paired WikiText comparisons reproduce from the saved NLLs. Base PPL values reproduce from 100 chunk NLLs and 51,100 scored tokens.
- All four 3,572-item Base totals and the combined three-way JSON summary reproduce. The seven existing CPU regression tests pass. No model inference or fresh hashing of large checkpoint weight files was performed during this audit.

## Verified results

| Size | Base accuracy | Instruct accuracy | Edited Instruct accuracy | Edited minus Base (pp) |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 45.35% | 42.97% | 44.34% | −1.008 |
| 2B | 53.42% | 49.30% | 50.81% | −2.604 |
| 4B | 62.12% | 60.78% | 61.70% | −0.420 |
| 9B | 65.48% | 64.45% | 64.67% | −0.812 |

The cited 0.8B ARC-C result is correct: Base 477/1,172 = 40.6997%; Instruct 430/1,172 = 36.6894%.

Across this benchmark mixture, the edit partially recovers the observed Base-to-Instruct accuracy gap, but does not exceed Base in point-estimate accuracy at any size. Differences from Base are not all statistically established; a nonsignificant difference does not establish equality. These controls do not alter the previously audited negative edit-gain-versus-size slope.

## Interpretation and reporting notes

- Call the recovery statistic the fraction of the observed Base–Instruct benchmark gap recovered. “Alignment tax” is shorthand, not proof that alignment alone caused the gap or that Base is a better chat model.
- Base and Instruct tokenizer JSON hashes differ. Inspection finds identical underlying vocabulary, merges, normalization, pretokenizer and postprocessor; differences are four added tool/thinking tags and an explicit `ignore_merges=false` field. None of these added tags occurs in the cached datasets. Both configs have no BOS token and disable automatic BOS addition. Tokenizer hashes are consistent within each variant across the four sizes. This was a configuration inspection, not a runtime token-ID equivalence test.
- Native EOS differs: Base uses `<|endoftext|>`, Instruct uses `<|im_end|>`. Disclose native checkpoint tokenizers/stopping behavior for generation; the comparisons use the same prompt/scorer/budget, not an assertion of identical EOS policies.
- Recovery percentages are descriptive point estimates computed from rounded summary differences, without ratio confidence intervals. For example the exact count-based 2B accuracy-gap recovery is 54/147 = 36.7347% (36.73% rounded), while the stored rounded-input calculation reports 36.74%. This tiny rounding discrepancy does not affect the findings; use counts for final publication ratios.
- New three-way summary p-values are unadjusted. Label them accordingly, apply an explicitly defined multiplicity family for inferential claims, and render rounded zero p-values as a bound rather than literal zero.
- The master `SCALING_SUMMARY.md` has not yet incorporated these new three-way Base results at audit time. These controls are presently reported in `base_bs1_three_way_summary.json`.
