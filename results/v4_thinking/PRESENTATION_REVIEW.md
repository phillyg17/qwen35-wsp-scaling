# Part 2 presentation and results review

**Scoring correction completed December 7, 2026.** The primary scores, statistics, README and figures have been regenerated from the existing outputs. No model inference was rerun; the original generations and grader results remain intact.

## Reader-facing structure

**Part 1** is the original completion study, culminating in the frozen `v3_preregistered` confirmation. Candidate selection preceded v3; the fresh v3 questions did not select the edit.

**Part 2** tests the same frozen edit with thinking off and on across MATH-500, official IFEval, HumanEval+, 500 new MMLU-Pro questions and GPQA Diamond. It consists of a first batch (math, instruction following, coding) and an extension (MMLU-Pro, GPQA). Existing file names, protocol history and raw records retain their original names.

The README now leads with the question, the two-part design, the five-benchmark average and a benchmark-by-benchmark explanation. Technical setup and full score tables are collapsed. The original manuscript is explicitly labeled Part 1; it has not been rewritten as a full two-part paper.

## What the numerical checks establish

All **29,584** local generation records were read: 18,416 in the first batch and 11,168 in the extension. Across 16 size/checkpoint/mode conditions, the checks confirmed:

- Unique item IDs and complete pairing against each final item manifest, including across model sizes.
- Corrected primary-score counts, accuracies, edit differences, mode-interaction differences and discordant pairs. An independent pass applied the cap/closure rule directly to the original records and identified the same 33 changed scores.
- Token-cap, unclosed-thinking and repetition counts, plus mean total generated tokens.
- Exact two-sided McNemar p-values, independently calculated from discordant counts, and both Holm families (24 first-batch tests and 16 extension tests). The production analysis reran all 50,000-draw interaction tests. The separate independent aggregation check verified Holm adjustment using those regenerated p-values, rather than independently implementing another permutation engine.
- Five-benchmark equal-weight and item-weighted point estimates and their off/on scaling slopes.

An independent 10,000-draw paired, benchmark-stratified bootstrap preserved question pairing across all conditions and sizes. With a different random stream, thinking-on composite intervals were **[5.29, 9.61], [3.96, 8.97], [−0.39, 3.17], [0.13, 3.53] pp**. The slope interval was **[−8.72, −3.74] pp per tenfold increase in parameters**. These agree with the saved pattern within resampling variation; they are not claims of bit-for-bit reproduction of the saved intervals.

These checks validate aggregation of the **corrected primary scores**. They do not independently re-execute the content graders. The original grader flags and their corrected interpretation are kept separately.

## Scoring correction

The [first-batch protocol](PROTOCOL.md), Section 2, says: “score any 32K cutoff / unclosed thinking block as `ok = 0` under the primary metric.” The [extension protocol](PROTOCOL_PART2.md) labels its generation and grading settings “Identical to Part 1” (the historical first-batch name), but explicitly repeats only the unclosed-thinking rule. For this correction, “identical” is interpreted as carrying forward the first batch’s cap rule. That rule is now applied uniformly across all five benchmarks, and this interpretation is recorded here rather than retroactively editing the locked protocol.

The original vLLM runner copied `ok` directly from the grader while recording `hit_cap` separately. A correct final answer could therefore receive credit after reaching the limit. Both inference runners and both saved-record loaders now use [the shared scoring rule](../../v4_scoring.py): `primary_ok = grader_ok and not hit_cap and thinking_closed`. The analysis uses that primary score everywhere; `grader_ok`, `recorded_ok` and nested grader results are retained for audit. Future runs and resumed records follow the same rule, and the scoring module hash is included in new resume bindings.

In the original saved data, **33 outputs received `ok = 1` despite `hit_cap = true`**. Of these, 23 are in the first batch and directly conflict with its explicit cap rule; 10 are in the extension. No credited output had unclosed thinking. The affected cells are (counts are outputs, not unique questions across conditions):

| Size | Benchmark | Checkpoint | Thinking | Credited cap hits |
| --- | --- | --- | --- | ---: |
| 0.8B | MATH-500 | instruct | on | 7 |
| 0.8B | Official IFEval | instruct | on | 1 |
| 0.8B | MATH-500 | edited | on | 1 |
| 0.8B | Official IFEval | edited | on | 2 |
| 2B | MATH-500 | instruct | off | 10 |
| 2B | MATH-500 | instruct | on | 1 |
| 2B | Official IFEval | edited | off | 1 |
| 0.8B | MMLU-Pro | instruct | on | 2 |
| 0.8B | GPQA Diamond | instruct | on | 1 |
| 0.8B | GPQA Diamond | edited | on | 1 |
| 2B | MMLU-Pro | instruct | off | 4 |
| 2B | GPQA Diamond | instruct | off | 1 |
| 2B | GPQA Diamond | edited | off | 1 |

The full reanalysis applied this rule to every condition and recomputed 10,000-draw paired bootstrap intervals, 50,000-draw interaction tests, exact McNemar tests, Holm adjustments, non-inferiority checks, composites, scaling slopes, domain summaries and completion-status decompositions. Secondary IFEval and HumanEval scores also use completion eligibility; raw grader outcomes remain available. The equal-weight five-benchmark changes are:

| Size | Recorded off | Strict-rule off | Recorded on | Strict-rule on |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | +0.44 pp | +0.44 pp | +7.12 pp | +7.41 pp |
| 2B | +0.04 pp | +0.57 pp | +6.43 pp | +6.48 pp |
| 4B | -1.30 pp | -1.30 pp | +1.38 pp | +1.38 pp |
| 9B | -1.68 pp | -1.68 pp | +1.80 pp | +1.80 pp |

The overall pattern survives the full correction. Two findings deserve explicit mention:

- **2B MATH, thinking off:** edit benefit changes from −1.25 to **+0.83 pp**.
- **0.8B MMLU-Pro, thinking on:** edit benefit changes from +5.80 to **+6.20 pp**; its 16-test Holm-adjusted p-value changes from 0.0592 to **0.0301**, crossing the prespecified threshold. This is a consequence of applying the uniform scoring rule, not a newly selected test.

The corrected five-benchmark thinking-on slope is **−6.24 pp per tenfold increase in size**, with a nominal 95% interval of **[−8.77, −3.68]**. The 4B composite interval still includes zero; 9B still depends on weighting. IFEval non-inferiority remains established in six of eight cells, with both 2B cells inconclusive.

Historical summary JSON is preserved byte-for-byte in [recorded_scores/](recorded_scores/README.md). Current summary JSON/Markdown, README and figures report corrected primary scores. [SCORING_CORRECTION.json](SCORING_CORRECTION.json) records all 33 affected item IDs (without benchmark text), input/output SHA256 hashes, source hashes, the scoring policy and verification results.

To reproduce the corrected statistics using the local raw artifacts, write to a new directory:

```bash
mkdir -p /tmp/wsp-v4-corrected-reproduction
python3 analyze_v4_thinking.py --out-json /tmp/wsp-v4-corrected-reproduction/V4_THINKING_SUMMARY.json --out-md /tmp/wsp-v4-corrected-reproduction/V4_THINKING_SUMMARY.md
python3 analyze_v4_part2.py --out-json /tmp/wsp-v4-corrected-reproduction/V4_PART2_SUMMARY.json --out-md /tmp/wsp-v4-corrected-reproduction/V4_PART2_SUMMARY.md
python3 -m unittest discover -s tests -p test_v4_analysis.py -v
```

This correction is complete and required no GPU inference.

## Interpretation changes made

- **Positive estimates are not universal improvement.** At 4B, the thinking-on five-benchmark interval spans zero. At 9B, the conclusion depends on equal versus item weighting. The composites are secondary and their intervals are nominal.
- **An edit benefit is different from a thinking-mode benefit.** The README shows absolute scores as well as differences. Several thinking-on edited scores remain below unedited thinking-off scores.
- **Scaling is descriptive.** Benefits decline overall, but not monotonically. Adding MMLU-Pro and GPQA does not rule out all ceiling effects, isolate parameter count or establish a universal scaling law.
- **Completion behavior is not a proven internal mechanism.** Token-limit hits, unclosed thinking and repetition are separate measures. Restricting to jointly clean answers defines a subset by outcomes. Coding gains without cap hits do not establish that repetition played no role.
- **Token counts mean total generated output.** They are not separately measured reasoning-token counts. The reports now show all four completion-status contributions, including the previously omitted “both incomplete” term, so they sum to the corrected gain.
- **Inference families remain separate.** Holm-significant thinking-on gains occur on 0.8B/2B MATH in the first batch, 0.8B/2B MMLU-Pro and 2B GPQA in the extension. Only the small-model MATH interactions survive their family correction.

## Scope and remaining checks

One stochastic seed was run. Question-bootstrap intervals do not measure seed-to-seed variation. The small greedy batching check matched 8/10 item grades even though aggregate accuracy matched; it does not establish exact batch invariance. Neither point requires discarding the study, but both limit precision claims.

GPU models are retained in the reproducibility notes. The evaluation settings and question pairing are shared; different GPUs alone are not treated as a failed experiment. No hardware-level equivalence test was performed. The first batch ran on A100 despite the protocol naming H100; the extension used both A100 and H100 as recorded.

The extension was planned after inspecting the first batch. It is a later, prespecified extension, not evidence that all five benchmarks were locked before any Part 2 results existed. “Fresh” means no earlier project use; this review verified final-manifest pairing, not absence from training data or an independent semantic deduplication of every historical prompt.

The review did not independently execute the official graders, recheck edited-weight equality, reproduce checkpoint hashes from model files, independently implement a second permutation/non-inferiority engine, or verify external preregistration timing. Large raw JSONL files are local and Git-excluded, so the GitHub checkout alone is insufficient for a complete item-level audit.

Both full statistical analyses were rerun. All **9 analysis/scoring regression tests pass**, including correct-but-capped answers, unclosed thinking, unchanged clean answers, non-mutating/idempotent scoring, resume-cache binding rejection, secondary-score eligibility and exact McNemar agreement with all archived values. The sole SciPy call was replaced with the equivalent exact binomial-tail calculation using Python integer arithmetic; the existing NumPy/Matplotlib analysis environment is sufficient. Official grader/inference tests were not rerun because no answer parsing or generation behavior was changed. Python syntax, regenerated figures, local links and diff whitespace were checked. The manuscript’s LaTeX was not compiled.

## Preserved evidence

The original summary JSON is archived separately. Raw generation files, per-size historical run reports, manifests and locked protocols have matching SHA256 hashes before and after correction. The current JSON/Markdown reports and figures 5–8 use corrected scores. No benchmark text was copied into the public correction record.

Gemini 4 Neon performed the experiment implementation and analysis under the author's direction. GPT 6 Astra performed this saved-result and presentation review. Those roles do not imply an independent inference replication or peer review.
