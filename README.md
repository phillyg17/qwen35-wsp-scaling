# Weight edits across model sizes: a two-part Qwen3.5 study

Can a direct change to a language model's weights improve its performance without retraining—and does that benefit grow as the model gets bigger?

I tested Qwen3.5 at **0.8B, 2B, 4B and 9B parameters**. The clearest result is that **the same edit helps the smaller models more, with larger average gains when thinking is enabled. The benefit depends on the task and mode.** It is not a general upgrade to every capability.

The work has two parts:

| Part | Question | Main finding |
| --- | --- | --- |
| **[1. Completion performance](#part-1-finding-an-edit-through-completion-tests)** | Can comparing Base and Instruct weights identify a useful edit without a thinking-enabled chat protocol? | The frozen edit improved fresh-test accuracy at 0.8B, 2B and 4B, and improved text prediction at all four sizes. |
| **[2. Thinking on and off](#part-2-testing-the-same-edit-with-thinking-on-and-off)** | Does that same edit help when models generate answers across five benchmarks? | The five-benchmark average benefit was larger with thinking on, especially at 0.8B and 2B. Individual tasks and larger-model results were mixed. |

Part 1 ran on an **M1 Max MacBook Pro using MLX**. Part 2 ran on **NVIDIA A100/H100 GPUs using vLLM**. The benchmarks and evaluation methods also changed, so compare edited versus unedited models *within* each part; the two parts' scores are not directly interchangeable.

## Part 1: finding an edit through completion tests

The initial experiments compared each pretrained **Base** model with its instruction-following **Instruct** counterpart. After screening candidate edits on development data, all four sizes selected the same recipe: move MLP and DeltaNet weights partway back toward Base, while slightly extending the Base-to-Instruct change in full-attention weights.

The final Part 1 evaluation (`v3_preregistered`) tested that **already-selected, frozen edit** on 2,498 questions unused in the earlier project evaluations. Selection happened in the preceding development work, not on these v3 questions.

| Model size | Instruct accuracy | Edited accuracy | Change |
| --- | ---: | ---: | ---: |
| 0.8B | 33.19% | 34.87% | +1.68 percentage points |
| 2B | 40.47% | 42.47% | +2.00 percentage points |
| 4B | 52.96% | 53.92% | +0.96 percentage points |
| 9B | 56.65% | 56.41% | −0.24 percentage points |

The first three gains survived correction for four comparisons. The 9B difference was inconclusive. WikiText-2 perplexity fell by about **9–12% at every size**, indicating better text prediction under that evaluation.

This was mainly completion/answer scoring, plus short generated GSM8K answers—not a full reasoning-assistant test. The separate early chat control disabled thinking. That limitation motivated Part 2.

<details>
<summary>Part 1 benchmarks, counts and background checks</summary>

Counts are questions per model size, shared by the edited and unedited models.

| Benchmark | Earlier v2 evaluation | Frozen v3 confirmation | What it checks |
| --- | ---: | ---: | --- |
| ARC-Challenge | 1,172 | — | Applying school-level science knowledge |
| MMLU-Pro | 700 | 700 | Knowledge and reasoning across subjects |
| HellaSwag | 600 | 600 | Plausible continuations of everyday situations |
| WinoGrande | 1,000 | — | Interpreting short sentences using context |
| GSM8K | 100 | 100 | Generated answers to math word problems |
| OpenBookQA | — | 498 | Science questions on a benchmark unused in edit selection |
| CommonsenseQA | — | 600 | Everyday concepts on another benchmark unused in selection |
| **Total** | **3,572** | **2,498** | |

The v3 questions differ from v2 even where benchmark names overlap. Both evaluations also used 100 WikiText-2 chunks of 512 tokens: chunks 0–99 in v2 and 100–199 in v3. The completion GSM8K cap was 220 tokens.

Earlier single-model experiments found no statistically significant accuracy improvement in 32 selected tests. The v2 batching checks and Base controls are supporting experiments within Part 1. The small chat control used 40 custom instruction prompts and 50 Chat-GSM8K questions (5,000-token math cap, thinking off); its combined non-inferiority criterion passed only at 2B. The official IFEval evaluation in Part 2 is a separate, larger test.

See the [v2 results](results/v2_uniform/SCALING_SUMMARY.md), [v3 results](results/v3_preregistered/FRESH_CONFIRMATION_SUMMARY.md) and [Part 1 manuscript](paper/manuscript.md).

</details>

## Part 2: testing the same edit with thinking on and off

Part 2 keeps the edit fixed. Each model answers the same questions under four conditions: **unedited/thinking off, edited/thinking off, unedited/thinking on, and edited/thinking on**. No new search for a better edit was performed.

| Benchmark | Questions per condition | Why include it? |
| --- | ---: | --- |
| MATH-500 | 480 | Generated math answers; can the model finish and solve a multi-step problem? |
| Official IFEval | 521 | Verifiable instruction following with the official strict prompt-level grader |
| HumanEval+ | 150 | Generated Python code checked against HumanEval's original and augmented tests |
| MMLU-Pro | 500 new questions | Broad subject coverage, with more headroom than the larger models had on MATH-500 |
| GPQA Diamond | 198 | Difficult science questions and a further test of long generated responses |
| **Total** | **1,849** | **29,584 generations across four sizes and four conditions** |

Pilot questions were removed from the first three benchmarks, so these are 480/500 MATH questions, 521/541 IFEval prompts and 150/164 HumanEval tasks. MMLU-Pro uses 500 new project questions across 14 subjects; GPQA uses all 198 Diamond questions. Every condition has the same **32,768-token cap** and sampling settings, with **one sampling seed (42)**.

### The overall result

**Scoring correction (December 7):** All results below now count token-cap hits and unclosed thinking as incorrect. The 33 affected scores were corrected and all statistics recomputed from the saved generations. Original grader-score summaries are [archived](results/v4_thinking/recorded_scores/README.md); see the [correction record](results/v4_thinking/PRESENTATION_REVIEW.md#scoring-correction).

“Edit benefit” means **edited score minus unedited score in the same thinking mode**. The table averages the five benchmark differences equally, giving each benchmark 20% weight. Positive numbers favor the edit; `pp` means percentage points.

| Model size | Edit benefit: thinking off | Edit benefit: thinking on | 95% interval, thinking on |
| --- | ---: | ---: | --- |
| 0.8B | +0.44 pp | +7.41 pp | +5.29 to +9.62 pp |
| 2B | +0.57 pp | +6.48 pp | +4.03 to +8.95 pp |
| 4B | -1.30 pp | +1.38 pp | -0.38 to +3.20 pp |
| 9B | -1.68 pp | +1.80 pp | +0.14 to +3.55 pp |

The 0.8B and 2B averages show the largest thinking-on gains. At 4B the interval crosses zero. At 9B the equal-weight interval is just above zero, but the item-weighted result is **+0.70 pp [−0.59, +2.00]**, so the conclusion depends on how benchmarks are weighted. These are secondary, nominal 95% item-bootstrap intervals, not multiplicity-adjusted claims that every size improved.

![Five-benchmark average edit benefit with thinking off and on](figures/fig8_two_part_overview.png)

**A larger edit benefit with thinking on does not mean turning thinking on always improves accuracy.** For example, 0.8B MATH accuracy rises from 18.54% to 31.04% after editing with thinking on, yet unedited thinking-off accuracy is 51.88%. At 9B on GPQA, edited thinking-on accuracy is 70.71%, below unedited thinking-off accuracy of 78.28%. The edit partly offsets failures in these thinking-on runs; it does not necessarily produce the best of all four conditions.

### Which tasks improved?

The table below shows **thinking-on edit benefits**, in percentage points. An asterisk marks a gain that passed its batch's prespecified Holm correction; it is not a guarantee that the finding repeats across seeds.

| Benchmark | 0.8B | 2B | 4B | 9B |
| --- | ---: | ---: | ---: | ---: |
| MATH-500 | +12.50 * | +12.29 * | +1.04 | -0.21 |
| Official IFEval | +3.65 | -1.73 | -0.19 | +1.15 |
| HumanEval+ | +8.67 | +4.00 | +5.33 | +5.33 |
| MMLU-Pro (new questions) | +6.20 * | +6.20 * | -0.80 | -1.80 |
| GPQA Diamond | +6.06 | +11.62 * | +1.52 | +4.55 |

- **Math:** The strongest corrected gains are at 0.8B and 2B. Many improvements occur on questions where the unedited model reaches the token cap or fails to close its thinking block, while the edited model produces a usable answer.
- **Instruction following:** Differences are small. The prespecified −4 pp non-inferiority check passes at 0.8B, 4B and 9B in both modes, but remains inconclusive at 2B. This allows a bounded loss; it does not establish identical performance.
- **Coding:** Thinking-on point estimates improve at every size, including 4B and 9B where neither model hits the token cap. None of the individual HumanEval+ gains survives its correction family, so these remain suggestive.
- **MMLU-Pro and GPQA:** The Holm-significant thinking-on gains are MMLU-Pro at 0.8B/2B and GPQA at 2B. Larger models show mixed results: MMLU-Pro is slightly worse at 4B/9B, while GPQA point estimates are better. Those differences do not establish a general gain or loss of factual knowledge.

The first three benchmarks used a 24-test correction family; the later MMLU-Pro/GPQA extension used a separate 16-test family. The five-benchmark average is a secondary synthesis across those two batches. The only corrected mode-interaction findings are the 0.8B and 2B MATH comparisons.

<details>
<summary>Thinking-off differences and all four condition scores</summary>

Thinking-off edit benefits, in percentage points:

| Benchmark | 0.8B | 2B | 4B | 9B |
| --- | ---: | ---: | ---: | ---: |
| MATH-500 | -3.12 | +0.83 | -0.83 | +0.21 |
| Official IFEval | +1.92 | -0.58 | +1.54 | +1.54 |
| HumanEval+ | +1.33 | +0.00 | -2.67 | -4.00 |
| MMLU-Pro (new questions) | +2.60 | +1.60 | -1.00 | +0.40 |
| GPQA Diamond | -0.51 | +1.01 | -3.54 | -6.57 |

Actual scores help distinguish an edit's benefit from the benefit of switching modes:

| Size | Benchmark | Instruct off | Edited off | Instruct on | Edited on |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.8B | MATH-500 | 51.88% | 48.75% | 18.54% | 31.04% |
| 0.8B | Official IFEval | 48.18% | 50.10% | 56.05% | 59.69% |
| 0.8B | HumanEval+ | 16.00% | 17.33% | 14.00% | 22.67% |
| 0.8B | MMLU-Pro (new questions) | 34.80% | 37.40% | 19.80% | 26.00% |
| 0.8B | GPQA Diamond | 29.29% | 28.79% | 4.55% | 10.61% |
| 2B | MATH-500 | 80.42% | 81.25% | 63.33% | 75.62% |
| 2B | Official IFEval | 63.34% | 62.76% | 80.81% | 79.08% |
| 2B | HumanEval+ | 41.33% | 41.33% | 55.33% | 59.33% |
| 2B | MMLU-Pro (new questions) | 57.00% | 58.60% | 50.20% | 56.40% |
| 2B | GPQA Diamond | 48.99% | 50.00% | 21.72% | 33.33% |
| 4B | MATH-500 | 96.25% | 95.42% | 94.58% | 95.62% |
| 4B | Official IFEval | 78.12% | 79.65% | 89.64% | 89.44% |
| 4B | HumanEval+ | 76.67% | 74.00% | 82.67% | 88.00% |
| 4B | MMLU-Pro (new questions) | 75.20% | 74.20% | 76.80% | 76.00% |
| 4B | GPQA Diamond | 71.21% | 67.68% | 62.12% | 63.64% |
| 9B | MATH-500 | 97.71% | 97.92% | 97.50% | 97.29% |
| 9B | Official IFEval | 81.96% | 83.49% | 90.79% | 91.94% |
| 9B | HumanEval+ | 83.33% | 79.33% | 85.33% | 90.67% |
| 9B | MMLU-Pro (new questions) | 78.40% | 78.80% | 80.60% | 78.80% |
| 9B | GPQA Diamond | 78.28% | 71.72% | 66.16% | 70.71% |

All figures use the saved single-seed evaluations. HumanEval+ scores are augmented-test Pass@1; IFEval scores are strict prompt-level accuracy.

</details>

### What changes as models get bigger?

The average thinking-on benefit declines overall from about 7 pp at 0.8B/2B to about 1–2 pp at 4B/9B. It is not a strictly decreasing sequence: 9B's estimate is slightly above 4B's. The fitted five-benchmark slope is **−6.24 pp per tenfold increase in parameters**, with a nominal 95% interval of **[−8.77, −3.68]**.

MMLU-Pro also shows a declining trend where larger models have more room to improve than on MATH. This suggests that the overall pattern is not confined to MATH's high scores. It does not isolate model size as a cause: width, depth, task, decoding behavior and the evaluated checkpoints still vary or constrain the result.

### Fewer unfinished answers are part of the story

On 0.8B MATH, the edit reduces token-cap hits from **391 to 327 out of 480**. On 9B GPQA, they fall from **49 to 33 out of 198**, while mean generated output length falls by **13.6%**. These observations help explain where measured gains occur.

A cap hit, an unclosed thinking block and a repetition flag are different signals. They do not all prove a reasoning loop. Comparisons restricted to answers that finish cleanly are descriptive because that subset is defined by the outcomes. Shorter outputs and fewer unfinished answers do not, by themselves, prove stronger reasoning or a particular internal mechanism. Token counts cover the entire generated response, not separately measured thinking tokens.

## What to keep in mind

The findings support a task- and mode-dependent benefit for this fixed edit, with larger average gains in the smaller models. They do not establish an overall upgrade or a universal WSP scaling law. The dense 27B model remains untested, and “fresh” means unused in this project, not absent from pretraining.

Part 2 uses one stochastic seed, so its intervals capture variation across questions, not repeat-run sampling variability. Its small batching check matched **8 of 10 item grades**, despite equal aggregate accuracy; exact batch invariance was not established. With the scoring correction complete, the strongest next checks are repeated seeds and targeted numerical sensitivity tests. The [review notes](results/v4_thinking/PRESENTATION_REVIEW.md) distinguish what was checked from what remains open.

<details>
<summary>Protocols, hardware and historical file names</summary>

The reader-facing **Part 1** is the original completion study culminating in `v3_preregistered`; **Part 2** includes all five `v4_thinking` benchmarks. Within Part 2, MATH/IFEval/HumanEval are the **first batch**, and MMLU-Pro/GPQA are the **extension**. Existing file names such as `V4_PART2_SUMMARY.md` and the locked protocols retain their historical names.

The first batch used A100 GPUs. In the extension, both 0.8B conditions and unedited 2B used H100; edited 2B and both 4B/9B conditions used A100. The settings and recorded software versions match. The 2B extension is therefore paired by question across hardware; hardware-level numerical equivalence was not established. These are reproducibility details, not grounds to discard the results.

The first protocol specified H100, while the recorded first-batch runs used A100. Keep that planned-versus-recorded distinction visible. The extension was planned after inspecting the first batch, and its five-benchmark synthesis should be read in that sequence. Original locked protocols are preserved: [first batch](results/v4_thinking/PROTOCOL.md), [extension](results/v4_thinking/PROTOCOL_PART2.md).

Part 1 retains its earlier [source/resume provenance limitations](results/v3_preregistered/PROVENANCE_FOLLOWUP.md). Some early experiments lack full generations. Part 2's large raw generation files are available locally but excluded from Git, so a GitHub checkout alone does not reproduce the full item-level analysis.

</details>

## What is weight-space programming?

A model's weights are the numbers learned during training. Weight-space programming works directly with those numbers: inspect them, propose a change, then test how the model behaves. In agent-driven WSP, a language model helps carry out that investigation and writes the editing code. The edits do not require backpropagation, but finding a useful one can still involve many evaluations.

There are several ways to edit weights. You can rescale a layer, change a small set of connections, simplify a matrix, or combine the differences between related checkpoints. Earlier work on [task arithmetic](https://arxiv.org/abs/2212.04089) established how differences between pretrained and fine-tuned weights can be reused as editing directions. [LASER](https://arxiv.org/abs/2312.13558) explores reducing the rank of selected weight matrices. Neither method guarantees an improvement on a new model or task.

This project studies a controlled set of direct edits, including task-vector scaling. It uses a predefined candidate grid so the comparison across model sizes is easier to interpret. That is a narrower experiment than letting an agent invent a different intervention for every model and task. “No retraining” also does not mean “no data”: the candidate edits are evaluated on development questions before being tested on held-out questions.

## The idea behind the edit

Qwen releases a **Base** model trained to predict text and an **Instruct** model further trained to answer questions and follow instructions. That additional training changes the model's weights. In this study, the Instruct models scored below their Base counterparts on the completion benchmarks. The paper calls this observed gap the *alignment tax*.

The edit uses the difference between those two sets of weights. It moves some parts of the Instruct model closer to Base, while slightly extending the changes in its full-attention layers. There is no additional training, though benchmark examples are used to choose among candidate edits.

The comparison starts with matching weight tensors from Base and Instruct at the **same model size**. I measure how much each tensor changed relative to its original size, then compare those measurements across parts of the model. In the saved results, MLP feed-forward weights changed about **2.15–2.25 times as much as full-attention weights**, in relative terms. This suggested testing different amounts of rollback for different parts of the model; it did not establish that the larger changes were harmful.

The exact multipliers were chosen by testing 11 candidate recipes on development data, balancing accuracy against text-prediction quality. All four sizes selected the same recipe. That made it possible to test one fixed edit across the whole range.

<details>
<summary>How the weights are measured and the edit is chosen</summary>

**1. Measure the Base-to-Instruct change.** For each matching tensor $k$, the code computes:

$$\Delta W_k = W_{\mathrm{instruct},k} - W_{\mathrm{base},k},\qquad r_k = \frac{\|\Delta W_k\|_F}{\|W_{\mathrm{base},k}\|_F + 10^{-12}}$$

The Frobenius norm $\|W\|_F$ is the square root of the sum of squared entries. Dividing by the Base tensor's norm makes the change relative to that tensor's scale. A value of 0.08 means the difference has a norm equal to about 8% of the original—not that 8% of its entries changed.

The reported module values are **unweighted averages of these per-tensor ratios**, not one norm over all concatenated weights and not averages weighted by parameter count. For example, the 2B results give 8.94% for MLPs, 3.98% for full attention and 3.88% for DeltaNet. The MLP/full-attention ratio is about 2.25. See [`compute_base_to_instruct_diff`](diagnostics.py) and the equivalent chunked calculation in [interventions.py](interventions.py).

**2. Check the shape of the weight spectrum.** The exploratory diagnostics also measure whether a matrix's squared singular values are concentrated in a few directions. For singular values $\sigma_i$, the code uses:

$$p_i = \frac{\sigma_i^2}{\sum_j \sigma_j^2},\qquad r_{\mathrm{eff}} = \exp\left(-\sum_i p_i\log p_i\right)$$

It reports $r_{\mathrm{eff}}/\min(m,n)$ for an $m\times n$ matrix, with small numerical stabilizers in the implementation. Higher values indicate a more evenly spread spectrum. These diagnostics help describe the weights and motivate candidate edits; they do not calculate an optimal rollback or prove that a layer is redundant.

**3. Construct candidate edits.** For each group of weights:

$$W_{\text{edited}} = W_{\text{base}} + \alpha \left(W_{\text{instruct}} - W_{\text{base}}\right)$$

An α of 1 keeps the Instruct weights; 0 returns them to Base.

| Part of the model | α | Change relative to Instruct |
| --- | ---: | --- |
| MLP feed-forward layers | 0.75 | Move 25% of the way back toward Base |
| DeltaNet linear-attention layers | 0.80 | Move 20% back toward Base |
| Full-attention layers | 1.10 | Extend the Base-to-Instruct change by 10% |
| Other weights | 0.85 | Move 15% back toward Base |

For a simple numerical example, if a Base weight is 0.20 and its Instruct counterpart is 0.28, an MLP multiplier of 0.75 produces $0.20 + 0.75(0.28-0.20)=0.26$. This keeps 75% of the change; it does not multiply the Instruct weight itself by 0.75. The implementation computes updates in float32 and stores them in the model's original dtype.

**4. Choose using development results.** The grid includes global scaling, changes to individual module groups and two asymmetric recipes. Each candidate is scored against unedited Instruct using mean accuracy across ARC-Challenge, MMLU-Pro, HellaSwag and WinoGrande, plus WikiText-2 perplexity:

$$S = \Delta A_{\mathrm{macro}} - 0.03\max(0,\Delta P) - 0.005\Delta P$$

Here $\Delta A_{\mathrm{macro}}$ is edited minus Instruct accuracy, measured as a fraction between 0 and 1 before subtraction. Likewise, $\Delta P=P_{\mathrm{edited}}-P_{\mathrm{instruct}}$ is measured in perplexity units, not percent. The rule rewards accuracy gains and lower perplexity, with a larger penalty for worse perplexity. For the deployable selection, candidates that raise perplexity by more than 0.50 are rejected; the best remaining candidate must score above the unchanged model's score of zero, or the choice is `no_edit`. These are experiment-design choices, not quantities derived from the weight norms. The runner also records a diagnostic best edit separately; all four selected task-vector edits passed the deployable rule.

All four sizes chose `tv_asym_fa1.10_mlp0.75_dn0.80`. The 11-candidate grid and scoring rule are in [run_study.py](run_study.py). The selected edits were then evaluated on TEST, and the same recipe was frozen for the later fresh confirmation. This identifies the best recipe under the tested grid and score, not the best possible weight edit.

</details>

## Relation to Hu et al.'s WSP study

[Hu et al.](https://arxiv.org/abs/2611.09382) studied agent-led editing at 0.8B and 9B and already reported larger gains at the smaller size. This project adds 2B and 4B, tests one fixed Base-to-Instruct recipe, and measures the edit's benefit separately with thinking on and off.

Part 1 primarily measured completion performance; Part 2 extends the evaluation to generated answers across five benchmarks. It is complementary evidence, not a direct replication or a comparison of editing agents. Different tasks, sampling settings and graders prevent direct comparison of gain sizes. Task-vector arithmetic also predates this project; the contribution here is the evaluation across sizes and modes.

## Explore and reproduce

| File | What it contains |
| --- | --- |
| [Part 1 manuscript](paper/manuscript.md) | Original completion study; does not yet incorporate Part 2 |
| [Part 1 final results](results/v3_preregistered/FRESH_CONFIRMATION_SUMMARY.md) | Frozen v3 confirmation |
| [Part 2 first-batch tables](results/v4_thinking/V4_THINKING_SUMMARY.md) | Math, instruction following and coding |
| [Part 2 extension and combined tables](results/v4_thinking/V4_PART2_SUMMARY.md) | MMLU-Pro, GPQA and the five-benchmark synthesis |
| [Presentation review](results/v4_thinking/PRESENTATION_REVIEW.md) | Numerical checks and interpretation limits |
| [Reproducibility notes](REPRODUCIBILITY.md) | Verification scope and setup notes |
| [Dataset notices](DATASETS.md) | Sources and redistribution terms |

Part 2 uses [run_v4_thinking_vllm.py](run_v4_thinking_vllm.py). The [first-batch analysis](analyze_v4_thinking.py) and [extension analysis](analyze_v4_part2.py) require the local raw generation files and their manifests. [make_v4_figures.py](make_v4_figures.py) regenerates the Part 2 charts from the committed summary JSON files. It does not require model inference.

The existing `verify_release.py` was written for Part 1. It does not independently regrade or reproduce all Part 2 results; see the review notes before treating it as a verification of the full study.

<details>
<summary>Reproduce Part 1 on Apple Silicon</summary>

The inference code uses MLX on Apple Silicon macOS. Larger models need substantial unified memory and temporary disk space. The recorded package versions and checkpoint hashes are in the saved run metadata; Part 2 uses the separate cloud runner linked above.

```bash
python3 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install -r requirements.txt
python download_models.py --sizes 0.8B 2B 4B 9B
python restore_openbookqa.py

# A unique output root preserves archived data and previous reruns.
WSP_RUN_DIR=$(mktemp -d "$PWD/reproduction-XXXXXX")

# Uniform DEV selection + TEST, shown for one size.
python run_study.py --tag qwen35_0.8b_inst --model-dir models/Qwen3.5-0.8B \
  --pair-base-dir models/Qwen3.5-0.8B-Base --size-label 0.8B --only-task-vector \
  --mc-bs 32 --mmlu-bs 16 --gsm8k-test 100 --out-dir "$WSP_RUN_DIR/v2_uniform"

# Frozen-edit sensitivity and Base controls against the archived v2 reference.
python test_bs1_sensitivity.py --sizes 0.8B 2B 4B 9B \
  --results-dir results/v2_uniform --out-dir "$WSP_RUN_DIR/bs1_sensitivity"
python base_bs1_controls.py --sizes 0.8B 2B 4B 9B \
  --results-dir results/v2_uniform --out-dir "$WSP_RUN_DIR/bs1_base_controls"

# Frozen fresh-confirmation protocol, all four sizes.
python run_fresh_confirmation.py --sizes 0.8B 2B 4B 9B \
  --out-dir "$WSP_RUN_DIR/v3_preregistered"
```

`restore_openbookqa.py` obtains the Git-excluded OpenBookQA questions from the publisher through the existing builder and installs them only if they match the archived SHA256. It leaves an existing cache unchanged. This download is needed for fresh inference, not saved-result verification. See [dataset notices](DATASETS.md) for the reason for excluding that text.

The sensitivity and Base-control examples compare against the **archived** v2 reports, not the one-size DEV rerun above. The three-path sensitivity runner reuses archived WinoGrande/GSM8K flags and WT2 results; it is not a new inference run on every path. Its checkpoint and dataset checks reject mismatches. Use the committed cached splits for historical comparisons: regenerating them against changing upstream datasets can change hashes or ordering. Do not point reruns or summary regeneration at archived outputs; use the isolated verifier or new output directories.

</details>

## About this project

I used **Gemini 4 Neon**, with high reasoning, to implement experiments and perform the analysis. **GPT 6 Astra** reviewed the code, saved results, statistical calculations and presentation. For Part 2, that review checked all 29,584 saved item records against the summaries and independently checked the aggregate pattern; it did not rerun inference or independently regrade every answer. I directed the research, reviewed outputs, made changes along the way and remain responsible for the work.

Please cite the [Part 1 manuscript](paper/manuscript.md) and the repository commit used, identifying Part 2 results separately where relevant. The manuscript is a draft; its LaTeX was not compiled during this review.

Original code and author-owned material use the [MIT license](LICENSE). Datasets and model weights retain their upstream terms; see [DATASETS.md](DATASETS.md). Raw generation logs and certain benchmark text are excluded from Git.
