# Next experiment: does the edit help when the model can think?

**Status (updated December 7, 2026):** The five-benchmark thinking-on/off evaluation is complete and presented as [Part 2 in the README](README.md#part-2-testing-the-same-edit-with-thinking-on-and-off). The original plan below is retained as history; its unchecked boxes are not a current completion tracker. The runs used one seed and continuous batching. The [review notes](results/v4_thinking/PRESENTATION_REVIEW.md) record verification scope, the completed scoring correction and remaining follow-up checks. Locked protocols live with the results; this planning document is not the preregistration.

## What the current study establishes

The study provides useful evidence about completion accuracy and text prediction across Qwen3.5 0.8B, 2B, 4B and 9B. Its strengths include a consistent edit search, development/test separation, Base controls, batching checks, and a later evaluation of the frozen edit on additional questions.

The main limitation is evaluation format. The benchmarks cover several subjects, but most questions are evaluated by directly scoring candidate answers. That does not measure the model's ability to generate a reasoning process before answering. Moving Instruct weights toward Base might improve compatibility with completion-style prompts without improving overall assistant performance. This is a possible explanation to investigate, not an established mechanism.

The completion GSM8K paths in `mlx_eval.py` and `run_fresh_confirmation.py` use a **220-token generation cap**. The separate chat control uses a 5,000-token GSM8K cap and disables thinking. These are different protocols. Equal caps make comparisons consistent but do not rule out unequal truncation effects between models.

The small chat control established combined non-inferiority only at 2B. Historical source/resume provenance gaps also remain; new tests cannot retroactively repair them. See [the provenance follow-up](results/v3_preregistered/PROVENANCE_FOLLOWUP.md).

## Main question

Does the frozen task-vector edit improve performance when Instruct models generate answers with thinking enabled, and does the edit's benefit change with model size or thinking mode?

Keep the existing completion and WikiText-2 results. Thinking-enabled generation is a separate evaluation, not a setting to apply to perplexity or direct answer scoring.

## Frozen comparison

Evaluate all four sizes: **0.8B, 2B, 4B and 9B**. Each size has four conditions:

| Checkpoint | Thinking off | Thinking on |
| --- | --- | --- |
| Unedited Instruct | Baseline | Baseline |
| Frozen edited Instruct | Compare with off baseline | Compare with on baseline |

Use `tv_asym_fa1.10_mlp0.75_dn0.80` without another DEV search:

- DeltaNet: 0.80
- Full attention: 1.10
- MLP: 0.75
- Other matching weights: 0.85

Apply `W_edited = W_base + alpha * (W_instruct - W_base)`. Base weights are needed to construct the edit, but another full Base evaluation is not required for this experiment. The primary comparison is edited versus unedited Instruct within each thinking mode.

## Benchmarks to prioritize

| Benchmark | What it adds | Scoring |
| --- | --- | --- |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | Harder generated math than the current GSM8K control; also overlaps the task family in Hu et al. | Final-answer correctness using a fixed math grader |
| [Official IFEval](https://arxiv.org/abs/2311.07911) | Broader, standardized instruction-following coverage than Custom-IF-40 | Official strict prompt-level accuracy as the primary metric; retain other official scores separately |
| [HumanEval+ through EvalPlus](https://github.com/evalplus/evalplus) | Executable code generation, a capability absent from the main completion suite | Pass@1 against the augmented tests, using an isolated execution environment with fixed timeouts |

These add diversity in both task and scoring format. Another similar multiple-choice benchmark is a lower priority. Testing generated answers on existing MMLU-Pro questions could be a useful secondary format comparison, but reused questions must not be called fresh confirmation.

Use identical final-test items in all conditions and sizes. Check overlap against earlier project evaluations and against the new pilot set; preserve any exclusions and reasons. Freshness refers to project use, not absence from pretraining.

## Pilot, then freeze the protocol

- [ ] Create a small pilot set separate from final-test questions. Use it to check the implementation, output parsing, token needs, memory and runtime—not to select a better weight edit.
- [ ] Verify the official chat template actually enables/disables thinking. Save rendered prompts and confirm behavior in raw outputs; passing a flag alone is not sufficient evidence.
- [ ] Estimate the cost on the M1 Max before choosing final sample counts. There are **16 conditions per item per seed**: four sizes × two checkpoints × two modes. Smaller benchmark subsets are acceptable if selected deterministically in advance and clearly labeled as subsets.
- [ ] Set final sample counts using a declared effect of interest and precision/power assessment. A small pilot or an inconclusive confidence interval cannot establish no effect.
- [ ] Freeze the item manifests, graders, prompts, sampling settings, token budgets, seeds, statistical comparisons and exclusions before final inference. Save a dated protocol, its hash and a Git commit; an externally recorded commit provides stronger timing evidence than local timestamps alone.

## Generation settings and grading

Use exact bs=1 for continuity with the numerical checks. Within each mode, edited and unedited models must receive identical prompts, decoding parameters and output budgets. Keep these settings consistent across sizes for each benchmark.

Qwen describes thinking as the default chat mode and recommends generous output budgets. Hu et al. used thinking-enabled generation with a 32,768-token limit. Treat those as references, not proof that any particular cap is adequate for this setup. Use the separate pilot to select a practical budget, then freeze it. Do not assume the current 220- or 5,000-token caps are sufficient for extended reasoning. [Qwen settings](https://huggingface.co/Qwen/Qwen3.5-9B), [Hu et al. protocol](https://arxiv.org/html/2611.09382v1#S5).

- [ ] Explicitly record temperature, top-p, top-k, penalties and seed; do not rely on changing library defaults.
- [ ] For a clean thinking-mode comparison, hold sampling parameters constant between modes within each benchmark. If using different recommended settings by mode, label the comparison as a complete decoding-policy comparison rather than isolating the thinking switch.
- [ ] Prefer multiple prespecified sampling seeds when feasible. The same seed list improves reproducibility but does not make model outputs statistically independent or identical in their randomness.
- [ ] Define final-answer extraction before testing. Grade the final response, not reasoning text; save both. For IFEval, strip only recognized reasoning delimiters under a fixed rule, with no cleanup that could repair an instruction violation.
- [ ] Treat missing final answers and invalid outputs as failures under the primary grading rule, and report them separately. Never silently drop truncated responses.
- [ ] If thinking modes use different caps, report that clearly. A secondary matched-budget comparison can distinguish practical benefit from additional inference cost.

## Save enough information to explain the outcome

For every item and generation, save:

- Benchmark/version, item ID, model size, checkpoint identity, edit settings, mode and seed.
- Exact rendered prompt, full generated text, extracted final answer, grader result and grader version.
- Generated token count, stop reason, whether the cap was reached, and whether a final answer appeared.
- Whether a thinking block closed, repetition flags under a fixed definition, and elapsed time. Keep repetition, truncation and missing answers as separate measurements.

Before inference, save checkpoint/tokenizer hashes, source snapshots, package versions, ordered item manifests and the locked protocol hash. Bind any resume cache to that complete identity and preserve its original execution provenance. Use one documented weight-editing implementation across sizes where feasible; if CPU/GPU paths differ, verify and record the resulting edited-weight agreement before interpreting a scaling trend.

Store all new outputs under a new directory such as `results/v4_thinking/`. Preserve the existing reports, raw generations and locked v3 protocol unchanged.

## Analysis to specify before running

For each benchmark and size, calculate:

`edit_gain_off = accuracy(edited, off) - accuracy(Instruct, off)`

`edit_gain_on = accuracy(edited, on) - accuracy(Instruct, on)`

`mode_interaction = edit_gain_on - edit_gain_off`

A positive interaction means the edit's benefit is larger with thinking enabled. Merely observing that both models score higher with thinking does not establish an advantage for the edit.

- [ ] Declare the primary outcomes and multiple-comparison correction family in the protocol. Do not choose them after seeing results.
- [ ] Report per-benchmark, per-size and per-mode effects with paired confidence intervals. Show the interaction directly; significance in one mode and non-significance in another is not a test of the difference.
- [ ] With multiple generations per question, account for repeated items and seed variability. Do not pool every item–seed output into an ordinary independent-observation McNemar test. Preserve question pairing across checkpoints, modes and sizes in the resampling plan.
- [ ] Estimate the scaling slope of edit benefit separately for thinking on and off. Keep benchmarks separate first; if reporting a combined measure, specify its weights in advance and include an equal-benchmark-weight sensitivity analysis.
- [ ] Report accuracy alongside token usage, truncation, repetition, final-answer availability and runtime. Lower perplexity or shorter responses alone do not establish improved reasoning.
- [ ] If testing preservation of instruction following, preregister a justified non-inferiority margin and adequate sample size. A non-significant difference is not evidence of preservation.

Confidence intervals remain conditional on these checkpoints and protocols. Four sizes in one family do not establish a universal law of weight-space programming.

## How to interpret the possible results

| Result | Supported interpretation |
| --- | --- |
| The edit helps in both modes across several tasks | Broader support for usefulness beyond completion scoring |
| It helps with thinking off but not on | Benefits depend on the inference mode; the current completion finding remains valid |
| Gains track fewer truncations or loops | Evidence for a generation-efficiency or failure-reduction benefit; avoid automatically calling it stronger underlying reasoning |
| Math improves but instruction following or coding worsens | A task tradeoff, not an overall model upgrade |
| Intervals remain wide | More evidence is needed; do not label the effect zero or performance preserved |

Prioritize this follow-up before adding 27B. It addresses the largest gap in the current study: whether the edit helps when the model is used as a reasoning assistant. The existing research remains worth sharing with its narrower claims and documented limitations.
