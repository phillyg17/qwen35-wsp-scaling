# Can weight edits improve larger language models and how do they scale?

This project tests whether small, direct changes to a language model's weights can improve its overall performance without retraining and whether those improvements grow as the model gets bigger.

I tested four sizes of Qwen3.5: **0.8B, 2B, 4B and 9B parameters**, using both the original pretrained models and their instruction-following versions. The experiments ran on an **M1 Max MacBook Pro**, using Apple's MLX framework.

The main finding was that **one edit improved benchmark accuracy at 0.8B, 2B and 4B, but showed no statistically significant accuracy gain at 9B**. Its accuracy benefit declined overall with model size. It also improved text prediction at all four sizes. Simpler edits that used only one model checkpoint produced no statistically significant accuracy gains in the 32 selected tests.

![Accuracy changes and text-prediction improvements across the four model sizes](figures/fig3_scaling_law.png)

The [paper](paper/manuscript.md) covers the full study. This repository contains the code, saved results, figures and audit records so others can examine the findings.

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

## What the tests showed

The two main evaluations used the following benchmarks. Counts are questions per model size; the unedited and edited models answered the same questions.

| Benchmark | Earlier evaluation (v2) | Fresh confirmation (v3) |
| --- | ---: | ---: |
| ARC-Challenge | 1,172 | — |
| MMLU-Pro | 700 | 700 |
| HellaSwag | 600 | 600 |
| WinoGrande | 1,000 | — |
| GSM8K | 100 | 100 |
| OpenBookQA | — | 498 |
| CommonsenseQA | — | 600 |
| **Total** | **3,572** | **2,498** |

The mix covers science, knowledge across subjects, everyday reasoning and arithmetic. That helps distinguish an edit that benefits several kinds of questions from one that only helps a particular task. Most tests use fixed answer choices, making comparisons repeatable and practical to run across several models on a laptop. GSM8K adds a check where the model has to generate an answer itself.

<details>
<summary>What each benchmark contributes</summary>

- **[ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc):** School-level science questions from the harder ARC subset. It checks whether an edit helps the model apply scientific knowledge to questions, rather than only improving its text predictions.
- **[MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro):** Knowledge and reasoning questions across 14 subject areas. It broadens the evaluation beyond science or math alone. The study samples across all categories so the comparison is not dominated by whichever subjects appear first in the dataset.
- **[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag):** Choosing a plausible continuation of an everyday situation. It adds a test of practical commonsense reasoning and contextual understanding, complementing academic questions.
- **[WinoGrande](https://huggingface.co/datasets/allenai/winogrande):** Filling a blank by choosing between two alternatives using the surrounding context. It checks sensitivity to meaning and everyday relationships in short sentences.
- **[GSM8K](https://huggingface.co/datasets/openai/gsm8k):** Grade-school math word problems that usually require several steps. The model generates a response and its final numerical answer is checked, adding a different task and scoring format from the multiple-choice tests.
- **[OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa):** Questions designed to combine elementary science facts with broader knowledge. It adds a science benchmark that was not used to select the edit. Despite the name, this project's evaluation supplies the question and answer choices, not an external book of facts.
- **[CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa):** Questions about everyday concepts and relationships. It adds another benchmark not used during edit selection, testing whether the result carries over beyond the original question sets.

OpenBookQA and CommonsenseQA broaden the fresh confirmation to new benchmarks; the unused MMLU-Pro, HellaSwag and GSM8K questions check the fixed edit on new examples of familiar tasks. This combination tests both forms of generalization, within the limits of the sampled datasets.

</details>

The fresh confirmation used different questions from the earlier evaluation, including where the benchmark names overlap. Its edit and evaluation rules were fixed beforehand in a [local preregistration](results/v3_preregistered/PREREGISTRATION.md). Both evaluations also measured text prediction on **100 WikiText-2 chunks of 512 tokens**, using chunks 0–99 for v2 and 100–199 for v3; these are separate from the question totals.

**[WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)** serves a different purpose: it measures how well the model predicts ordinary written text. This helps check whether an accuracy gain comes with worse language modeling, and whether moving toward Base recovers some of its text-prediction performance. A lower perplexity score does not by itself establish better reasoning or chat ability.

The separate chat check used **40 custom instruction-following prompts and 50 Chat-GSM8K questions** per size. These address the main tradeoff in moving an Instruct model toward Base: recovering completion performance could weaken its ability to follow requests. The custom prompts check verifiable instructions, while Chat-GSM8K checks math through the chat interface. They are a small control, not a full assessment of assistant quality, and are not included in the totals above.

The fresh-confirmation accuracy results were:

| Model size | Instruct accuracy | Edited accuracy | Change |
| --- | ---: | ---: | ---: |
| 0.8B | 33.19% | 34.87% | +1.68 percentage points |
| 2B | 40.47% | 42.47% | +2.00 percentage points |
| 4B | 52.96% | 53.92% | +0.96 percentage points |
| 9B | 56.65% | 56.41% | −0.24 percentage points |

The gains at the first three sizes were statistically significant after correcting for the four comparisons. The 9B result was inconclusive: it does not establish either a benefit or an exactly zero effect. The [earlier evaluation](results/v2_uniform/SCALING_SUMMARY.md), on 3,572 questions, showed the same broad pattern.

Text prediction improved at every size. On 100 additional WikiText-2 passages, **perplexity fell by about 9–12%**. Perplexity measures how well a model predicts the text it is given; lower is better. This is a separate result from answering more benchmark questions correctly, and it does not establish equal benefits across sizes.

Chat performance needs more testing. A small check of instruction following and chat math met the study's threshold for preserving performance only at **2B**. At 4B and 9B the combined scores were unchanged, but the sample was too small to establish preservation. At 0.8B the combined score fell by 5.6 percentage points. The completion gains should therefore not be read as a general upgrade to the chat model.

See the [fresh-evaluation summary](results/v3_preregistered/FRESH_CONFIRMATION_SUMMARY.md) for confidence intervals, statistical tests and results by benchmark.

## How this relates to Hu et al.'s WSP study

[Hu et al., *Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations*](https://arxiv.org/abs/2611.09382) study 16 agent-led editing searches across seven benchmarks at 0.8B and 9B. They already report larger gains at the smaller size and uneven transfer between tasks. This project follows up on the scaling question with a different editing method and two intermediate sizes.

| Aspect | Hu et al. | This project |
| --- | --- | --- |
| Model sizes | Qwen3.5 0.8B and 9B | Adds 2B and 4B, with matched Base/Instruct pairs |
| Edit discovery | GPT 6 Astra proposes interventions from weights and behavioral feedback | A fixed grid of edits; the main result uses Base-to-Instruct differences |
| Editing scope | Transformer-block edits; embeddings, final norm, output head and architecture stay fixed | Module-wide scaling, including other matching weights at α = 0.85 |
| Main evaluation | Seven task families and transfer between tasks | Completion accuracy, WikiText-2 prediction, a small chat control and a paired scaling estimate |

Their [evaluation protocol](https://arxiv.org/html/2611.09382v1#S5) uses thinking-enabled generation with a 32,768-token limit; this study mainly scores candidate answers. Both use held-out tests. Differences in tasks and decoding prevent direct comparisons of the gain sizes.

The added evidence here is a four-size comparison of one reproducible recipe, explicit Base–Instruct comparisons, checks for batching effects, and a frozen-edit evaluation on additional questions. It separates the shrinking accuracy benefit from the text-prediction improvement that remains at 9B.

This is a complementary study, not a direct replication or a comparison of which editing agent is better. Its 0/32 result for the tested single-model edits does not rule out the targeted interventions in Hu et al., and the gain sizes cannot be compared directly across different tasks and decoding settings. The task-vector operation also builds on earlier work; the contribution is the evaluation of how this recipe behaves across sizes.

## How much can we conclude?

The evidence supports a useful but limited finding: **this particular edit helped the smaller models more than the larger ones on these tests**. It does not tell us how every kind of weight edit will behave as models grow.

The models come from one family, and their width and depth change along with parameter count. The dense 27B model has not been tested. “Previously unused questions” means unused in this project; it does not mean they were absent from the models' training data.

There are also gaps in the experiment records. The evaluation code changed before the 9B confirmation run, and the earlier source version and any resumed baseline's original execution history have not been recovered. The audits verified the saved calculations, but those gaps limit how fully the historical runs can be reconstructed. The [provenance notes](results/v3_preregistered/PROVENANCE_FOLLOWUP.md) explain what is known and what remains uncertain.

<details>
<summary>Evaluation design and statistical details</summary>

Candidate edits were selected on development data and then evaluated on held-out test data. The corrected `v2_uniform` series reused the original test questions, so it is a rerun rather than independent confirmation. The later `v3_preregistered` evaluation used a fixed edit with no further selection, adding OpenBookQA and CommonsenseQA alongside unused questions from MMLU-Pro, HellaSwag and GSM8K.

Batching affected some close answer scores in BF16 arithmetic. The three originally batched test paths were therefore rerun one item at a time. The remaining paths already used single-item evaluation. The fresh confirmation used single-item evaluation throughout.

Accuracy comparisons use paired McNemar tests with Holm correction across sizes. Scaling estimates use a question-paired, benchmark-stratified bootstrap. The estimated change in accuracy benefit per tenfold increase in parameters was −1.14 percentage points in the earlier evaluation and −1.92 in the fresh evaluation; both 95% bootstrap intervals excluded zero.

All three preregistered acceptance rules were met. The perplexity rule tested improvement at every size, not equality of effects. Registration was recorded locally; its timestamps have not been independently authenticated.

The chat check used 40 custom instruction prompts and 50 Chat-GSM8K questions per size, with generation limits of 256 and 5,000 tokens respectively. These custom prompts are not the official IFEval benchmark. The combined non-inferiority test allowed a margin of −5 percentage points. Some generation limits were still reached, and the same prompts were reused across sizes, so pooled scores are descriptive.

Some early experiments lack full generated answers. Later artifacts are more detailed, but cannot fill those historical gaps. Full methods and qualifications are in the [paper](paper/manuscript.md) and the audit files alongside the results.

</details>

## Explore or reproduce the work

| Start here | What it contains |
| --- | --- |
| [Paper](paper/manuscript.md) | Methods, results and interpretation |
| [Earlier evaluation](results/v2_uniform/SCALING_SUMMARY.md) | The uniform edit search, batching checks and comparisons |
| [Fresh evaluation](results/v3_preregistered/FRESH_CONFIRMATION_SUMMARY.md) | Results on the additional questions and passages |
| [Reproducibility notes](REPRODUCIBILITY.md) | Checks performed and remaining limitations |
| [Dataset notices](DATASETS.md) | Data sources, attribution and licensing |

To check the saved results, run the following from the repository root. You need Python 3.11 or newer, but no model downloads or MLX installation:

```bash
python3 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r requirements-analysis.txt
python verify_release.py
```

This runs the regression tests and chat grader self-test, regenerates the summaries and figures in a temporary directory, and checks that the archived summaries match. It leaves the original results unchanged. The release check passed on macOS arm64; other platforms and a fresh dependency installation have not been verified.

<details>
<summary>Run the model evaluations on Apple Silicon</summary>

The inference code uses MLX on Apple Silicon macOS. Larger models need substantial unified memory and temporary disk space. The recorded package versions and checkpoint hashes are in the saved run metadata; other inference platforms have not been tested.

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

I used **Gemini 4 Neon**, with high reasoning, to help implement the experiments and perform the analysis. **GPT 6 Astra** audited all reported results through code review, checks of saved outputs, statistical recomputation and review of the claims. Those audits did not independently rerun every model evaluation. I directed the research, reviewed the outputs, made changes along the way and remain responsible for the work.

If you use this work, please cite the [manuscript](paper/manuscript.md) and the repository commit you used. The paper is a draft; its [LaTeX source](paper/main.tex) has not been compiled as part of the release review.

Original code and author-owned material are available under the [MIT license](LICENSE). Datasets and model weights retain their upstream terms; see [DATASETS.md](DATASETS.md). OpenBookQA question text is excluded from Git while its redistribution terms remain unresolved. The saved-result checks work without it, and the inference instructions explain how to obtain it locally.
