# Full bs=1 sensitivity audit

Verdict: PASS for the saved artifacts, reconstruction, statistics, and report. No discrepancy found that requires another inference run for this frozen-edit batching sensitivity check.

## Checks completed

- All four original Task-Vector report/raw file SHA256 values match the hashes recorded before their bs=1 evaluations. Frozen edit definitions, original run IDs, checkpoint manifests, dataset manifests, and package metadata match.
- Evaluator, intervention, benchmark, and statistics source hashes match between original and sensitivity runs and the current files. The sensitivity script's own recorded hash also matches its current source.
- Saved settings specify bs=1 and no new DEV selection; source inspection confirms these settings are used for all three previously batched paths.
- Exact ordered item manifests match the hash-verified datasets. All 19,776 new item records (2,472 questions × two model states × four sizes) have consistent array lengths, predictions, gold-derived correctness flags, finite option scores, and margins. Predicted options maximize the saved scores, allowing for six-decimal score serialization.
- WinoGrande and GSM8K reused flags match their original slices exactly. Reused WikiText statistics reproduce from original chunk NLL arrays. Each reconstructed aggregate contains 3,572 items in the original benchmark order.
- All 24 bs=1 binary comparisons reproduce from flags; per-benchmark correctness-flip counts and edit-benefit drift also reproduce. Original and bs=1 Holm adjustments match the combined summary.
- An independent implementation of the paired, benchmark-stratified slope bootstrap reproduces both reported slope estimates, confidence intervals, and standard errors (5,000 draws; seed 42).
- The Markdown summary regenerates identically in a temporary directory. Seven existing CPU regression tests pass. This audit did not load models or repeat inference; checkpoint identity was checked through recorded content-hash manifests, without rehashing the large weight files again.

## Verified result

| Size | bs=1 Instruct correct | bs=1 Edited correct | Gain (pp) | Holm p |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 1,535 | 1,584 | +1.372 | .001254 |
| 2B | 1,761 | 1,815 | +1.512 | .000120 |
| 4B | 2,171 | 2,204 | +0.924 | .006902 |
| 9B | 2,302 | 2,310 | +0.224 | .512255 |

Original slope: −1.224 pp/10× parameters, 95% interval [−2.108, −0.354].

bs=1 slope: −1.140 pp/10× parameters, 95% interval [−1.997, −0.299].

The negative overall size/gain association survives this fixed-edit batch-size sensitivity analysis. Gains are not strictly monotonic: 2B exceeds 0.8B at bs=1. The 9B gain remains statistically inconclusive. The conclusion remains conditional on these checkpoints, selected edits, and benchmark mixture.

## Scope and wording

This resolves the requested TEST batching sensitivity for the frozen edits. It does not test whether rerunning the complete DEV candidate search at bs=1 would choose the same edits, establish general floating-point invariance, supply fresh independent confirmation, or resolve the separate chat-preservation limitations.

Minor wording polish: use “bs=1 reference” instead of “exact bs=1” where readers might interpret “exact” as exact arithmetic. The inference still uses finite precision. No further mandatory rerun is indicated by this audit.
