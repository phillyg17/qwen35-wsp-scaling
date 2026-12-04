# Reporting and provenance follow-up — December 4, 2026

The completed numerical results are unchanged. The locked `PREREGISTRATION.md` and all per-size report/raw files retain their original bytes. Updated summary wording distinguishes the prespecified acceptance rules from broader interpretations.

## Four reporting updates

1. H3 is described as **PPL improvement at all four tested sizes**. The original title “scale-invariant recovery” remains in the locked protocol, but its operational rule did not test equality or equivalence of effects. The regenerated JSON uses `H3_wt2_improvement_all_4_operational_criterion` instead of the misleading older H3 key; consumers must use the new key.
2. The 9B result is described as **no statistically significant accuracy gain detected**, without claiming a replicated zero effect or equivalence.
3. Freshness means **no normalized prompt/question overlap with the project's earlier cached evaluations**. It does not establish absence from pretraining or semantic independence. Local times are consistent with registration before fresh split construction and inference, but do not supply external timestamp authentication. The summary now makes these qualifications explicit.
4. The implementation change and resume-cache limitation are documented below. Current code is hardened for future runs; historical metadata are not rewritten to imply checks that were never recorded.

## What can be established about the historical runner

The first three sizes recorded runner SHA256:
`062b0ee715b2d000f34df4af440a521da145c9baecf0a927af756f489e8186ab`.

The 9B run recorded:
`92f6d4b9d1a01bf124a0ea930cc1508c8cd033bdd683a586358f6a4ff0149fd7`.

Before editing, the latter source was preserved byte-for-byte at:
[source_snapshots/run_fresh_confirmation.92f6d4b9d1a01bf124a0ea930cc1508c8cd033bdd683a586358f6a4ff0149fd7.py](source_snapshots/run_fresh_confirmation.92f6d4b9d1a01bf124a0ea930cc1508c8cd033bdd683a586358f6a4ff0149fd7.py).

That version contains CPU-stream blending for chunked large models. Its stated purpose is avoiding Metal watchdog timeouts on large vocabulary tensors. The formula uses the same module alphas and float32-to-model-dtype conversion as the original intervention. This source evidence does not establish bitwise CPU/GPU equivalence; no edited-tensor equivalence experiment was performed in this update.

The earlier source snapshot and an attributable baseline-resume execution history were not found among the inspected project artifacts. The old resume cache checked only checkpoint identity and dataset files, omitted original execution provenance, and deleted the cache after completion. The final artifacts do not establish whether a baseline was resumed or its original code/settings if it was. These missing historical facts cannot be repaired by inventing metadata or applying today's hashes retrospectively.

Recover the earlier source and baseline execution logs from the researcher's session history or backups if available. Preserve them as supplemental evidence. Until then, the summary explicitly retains this limitation; it does not assert fully authenticated execution provenance.

## Implemented safeguards for future executions

- Baseline cache schema v2 binds checkpoint/tokenizer manifests, all recorded source hashes, package versions, effective settings, preregistration hash, fresh dataset hashes, and ordered item manifests.
- Legacy, incomplete, altered-result, or mismatched caches fail validation and are not reused. Rejected cache files are archived before replacement.
- Baseline results carry a digest and their original run ID/full provenance. Final report and raw artifacts include `baseline_origin`, indicating reuse and preserving that original provenance separately from the resumed run.
- Valid caches are retained after completion. Writes use a temporary file followed by replacement.
- The runner saves a content-addressed source snapshot before model loading and rejects a source change during provenance collection.
- Hypothesis summaries require exactly the four planned sizes; missing or duplicated sizes cannot yield a spurious all-size confirmation.

No new model inference was launched. The historical numerical audit remains valid within its stated scope. Future safeguards cannot retroactively establish the missing historical provenance or CPU/GPU equivalence.
