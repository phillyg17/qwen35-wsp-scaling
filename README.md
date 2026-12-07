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

## Stage 4 (`v4_thinking`): Does the frozen edit help when thinking is enabled?

Because Stages 1–3 evaluated completion scoring and non-thinking chat, a preregistered follow-up ([PROTOCOL.md](results/v4_thinking/PROTOCOL.md), committed on GitHub at `9017111` prior to Option A inference) tested the **exact same frozen edit** (`tv_asym_fa1.10_mlp0.75_dn0.80`, zero search) under a **2 × 2 factorial design** (`Instruct` vs. `tv_asym` × `enable_thinking=False` vs. `True`) across all four sizes (`0.8B`, `2B`, `4B`, `9B`) on **100% of three disjoint generative benchmarks (`1,151` items/size = `18,416` total generations)** with a uniform **`32,768`-token budget** (`vLLM 0.34.0` BF16 on `NVIDIA A100-SXM4-80GB`, official Qwen3.5 text-reasoning sampling held identical across modes: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=42`):

- **MATH-500 (`n = 480`):** graded by HuggingFace `math-verify 0.9.0` on final answer only.
- **Official IFEval (`n = 521`):** graded by Google Research `instruction_following_eval` (strict prompt-level primary, zero cleanup after `</think>`).
- **HumanEval+ (`n = 150`):** graded by `evalplus 0.3.1` Pass@1 on augmented `base + plus` tests in isolated subprocesses.

![v4_thinking 2x2 interaction across 0.8B to 9B](figures/fig5_v4_thinking_interaction.png)

| Size | MATH-500 (`n=480`) `off` / **`on`** | Official IFEval (`n=521`) `off` / **`on`** | HumanEval+ (`n=150`) `off` / **`on`** | Equal-Weight Composite `off` / **`on`** [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **0.8B** | `-3.12` / **`+11.25*`** pp | `+1.92` / `+3.84` pp | `+1.33` / `+8.67` pp | `+0.04` / **`+7.92`** `[+4.85, +10.98]` pp |
| **2B** | `-1.25` / **`+12.08*`** pp | `-0.38` / `-1.73` pp | `+0.00` / `+4.00` pp | `-0.54` / **`+4.79`** `[+1.32, +8.26]` pp |
| **4B** | `-0.83` / `+1.04` pp | `+1.54` / `-0.19` pp | `-2.67` / `+5.33` pp | `-0.65` / **`+2.06`** `[-0.01, +4.19]` pp |
| **9B** | `+0.21` / `-0.21` pp | `+1.54` / `+1.15` pp | `-4.00` / `+5.33` pp | `-0.75` / **`+2.09`** `[+0.11, +4.09]` pp |

*\*Survives the prespecified 24-test Holm-Bonferroni correction family (`p_holm < 5e-4`; both `0.8B` and `2B` MATH-500 `mode_interaction` also survive Holm at `p_holm = 4.4e-4`). Full paired CIs, p-values, and secondary metrics are in [V4_THINKING_SUMMARY.md](results/v4_thinking/V4_THINKING_SUMMARY.md).*

![v4_thinking cutoff rescue and thinking-token efficiency](figures/fig6_v4_thinking_efficiency.png)

**What `v4_thinking` reveals:**
1. **Thinking mode unlocks larger gains than non-thinking generation:** Equal-benchmark-weight composite gains are positive at every size with `thinking=on` (`+7.92 → +4.79 → +2.06 → +2.09 pp`), while `thinking=off` composite deltas hover near zero (`+0.04` to `-0.75 pp`). The negative scaling slope persists and steepens under `thinking=on` (**`−5.86 pp / 10×`**, 95% CI `[−9.22, −2.50]`; item-weighted **`−6.64 pp / 10×`**, `[−9.34, −3.89]`).
2. **Decomposition separates two distinct mechanisms:**
   - **Loop/truncation rescue & token compression on MATH-500 and IFEval:** On jointly clean MATH-500 items (where neither model hits 32K), accuracy is already `98.8–100.0%` at every size; virtually all of the `+11.25 pp` (`0.8B`) and `+12.08 pp` (`2B`) MATH-500 gains come from rescuing derivations from 32K unclosed-thinking loops (`391 → 327` and `174 → 111` cutoffs). At `4B` and `9B` (already near 96–98% ceiling), the edit preserves accuracy while cutting mean thinking tokens by **`16.4–17.6%`** on MATH-500 and **`16.5–17.1%`** on IFEval.
   - **Clean-termination coding gains on HumanEval+:** With `thinking=on`, `tv_asym` improves Pass@1 at every size (`+8.67, +4.00, +5.33, +5.33 pp`, reaching **`90.7%`** at `9B` with **`-15.8%`** fewer tokens), including `4B` and `9B` where **both models have `0/150` 32K cutoffs**—so those coding gains are not driven by truncation or loop suppression. *(Individually, single-size HumanEval+ cells at `n=150` do not survive the 24-test Holm family and should be read as consistent cross-size suggestive evidence rather than standalone Holm-significant cells.)*
3. **Official IFEval non-inferiority (`−4.0 pp` margin):** Six of eight `(size × mode)` cells establish strict non-inferiority (`0.8B`, `4B`, `9B` in both `off` and `on`; `9B` reaches `91.9%` strict / `94.6%` loose with cutoffs halved `9 → 4`), while `2B` (`off`: `[−4.22, +3.45]`; `on`: `[−5.37, +1.92]`) crosses `−4.0 pp` and is reported as **inconclusive**.
4. **Limitations of Part 1:** Single sampling seed (`seed=42`); continuous batching in `vLLM 0.34.0` BF16 on A100-80GB (0.8B greedy `bs=1` vs. batched parity check saved in [h100_vllm_batch_parity_0.8B.json](results/v4_thinking/option_a_h100/h100_vllm_batch_parity_0.8B.json): `8/10` grade match); raw >500 MB JSONL generation logs are retained locally and excluded from Git while full structured summaries, manifests, and protocols are committed.

### Stage 4 Part 2 (`v4_thinking` Extension): Non-Saturated Reasoning (Fresh MMLU-Pro + GPQA Diamond)

Because `4B` (`95.6%`) and `9B` (`97.3%`) operated near ceiling on MATH-500, a second preregistered extension ([PROTOCOL_PART2.md](results/v4_thinking/PROTOCOL_PART2.md), committed at `2d3165d` prior to inference) evaluated the **exact same frozen edit** under the identical 2 × 2 design and `32,768`-token budget on two strictly non-saturated reasoning benchmarks (**`698` items/size = `11,168` additional generations; `29,584` total Stage 4 generations across all 5 benchmarks**):

- **MMLU-Pro Fresh (`n = 500`):** stratified across all 14 academic disciplines, excluding all `1,684` prior project MMLU-Pro items (`0` overlap).
- **GPQA Diamond (`n = 198`):** all 198 PhD-level science questions (`Biology: 19, Chemistry: 93, Physics: 86`), deterministic option shuffle (`seed=20261206`; local question text excluded from Git per anti-contamination policy, item IDs and SHA256s locked in [part2_manifest.json](results/v4_thinking/part2_manifest.json)).

![v4_thinking Part 2 non-saturated reasoning and combined 5-benchmark synthesis](figures/fig7_v4_part2_reasoning.png)

| Size | MMLU-Pro Fresh (`n=500`) `off` / **`on`** | GPQA Diamond (`n=198`) `off` / **`on`** | Combined 5-Bench Eq-Wt `off` / **`on`** [95% CI] | Combined 5-Bench `interaction` [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **0.8B** | `+2.60` / `+5.80` pp | `-0.51` / `+6.06` pp | `+0.44` / **`+7.12`** `[+4.97, +9.36]` pp | **`+6.68`** `[+3.50, +9.96]` pp |
| **2B** | `+0.80` / **`+6.20*`** pp | `+1.01` / **`+11.62*`** pp | `+0.04` / **`+6.43`** `[+3.98, +8.92]` pp | **`+6.40`** `[+2.99, +9.85]` pp |
| **4B** | `-1.00` / `-0.80` pp | `-3.54` / `+1.52` pp | `-1.30` / **`+1.38`** `[-0.38, +3.20]` pp | **`+2.68`** `[+0.01, +5.37]` pp |
| **9B** | `+0.40` / `-1.80` pp | `-6.57` / `+4.55` pp | `-1.68` / **`+1.80`** `[+0.14, +3.55]` pp | **`+3.49`** `[+0.99, +6.06]` pp |

*\*Survives the prespecified 16-test Part 2 Holm-Bonferroni correction family (`2B` MMLU-Pro `p_holm = 0.029`; `2B` GPQA Diamond `p_holm = 0.0019`; `0.8B` MMLU-Pro is borderline at `p_holm = 0.059`). Part 1's 24-test family remains unaltered. Full paired CIs, decompositions, and domain splits are in [V4_PART2_SUMMARY.md](results/v4_thinking/V4_PART2_SUMMARY.md).*

**What Part 2 adds to the Stage 4 picture:**
1. **Negative scaling slope confirmed without ceiling artifacts:** Even with `20–38 pp` of headroom at `4B`/`9B`, MMLU-Pro Fresh `thinking=on` gains attenuate sharply from `+5.80 / +6.20 pp` (`0.8B`/`2B`) to `-0.80 / -1.80 pp` (`4B`/`9B`; slope **`−8.41 pp / 10×`**, `[−12.63, −4.15]`). Across all 5 Stage 4 benchmarks (`29,584` gens), the combined equal-weight `thinking=on` composite stays positive at every size (`+7.12 → +6.43 → +1.38 → +1.80 pp`, with strictly positive mode interaction at all 4 sizes) while declining at **`−5.96 pp / 10×`** (`[−8.55, −3.38]`; item-weighted **`−6.82 pp / 10×`**, `[−9.02, −4.63]`).
2. **GPQA Diamond triggers 32K thinking loops even at `9B` — and `tv_asym` rescues them at every scale:** Baseline `9B` hits the 32,768-token cap on `49/198 (24.7%)` GPQA Diamond items (`44/93` in Chemistry), dropping accuracy from `78.3%` (`off`) to `66.2%` (`on`). `tv_asym` delivers positive `thinking=on` gains at all four sizes (`+6.06, +11.62, +1.52, +4.55 pp`) and a **`+11.11 pp` mode interaction at `9B`** (`95% CI [+3.03, +19.19]`, `p_raw = 0.010`), cutting `9B` cutoffs `49 → 33` (`unclosed <think>` `46 → 25`, `-46%`) and Chemistry cutoffs `44 → 28` (`+9.7 pp` Chemistry accuracy) while using **`13.6%` fewer tokens**.
3. **Clear `thinking=off` vs. `thinking=on` mechanism trade-off:** Scaling down MLP (`0.75`) and DeltaNet (`0.80`) trims direct factual recall without thinking at larger scale (`GPQA off`: `-3.54 pp` at `4B`, `-6.57 pp` at `9B`; `9B` MMLU-Pro Non-STEM `on`: `-4.6 pp` vs. STEM `+0.3 pp`), while consistently compressing thinking traces (`−12%` to `−25%` tokens across `0.8B–9B`) and rescuing long-chain reasoning loops whenever tasks are hard enough to trigger them.
4. **Part 2 hardware split:** `0.8B` (both checkpoints) and `2B | instruct` ran on `NVIDIA H100 NVL`; `2B | tv_asym`, `4B` (both), and `9B` (both) ran on `NVIDIA A100-SXM4-80GB` under bit-for-bit identical software (`vLLM 0.34.0`, `PyTorch 2.14.0+cu130`, `Transformers 5.22.2`, native BF16, identical protocol binding hashes). Thus `0.8B`, `4B`, and `9B` are strictly same-GPU paired, while `2B` compares across two BF16 datacenter GPUs.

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
| [Thinking-mode study — Part 1 (`v4_thinking`)](results/v4_thinking/V4_THINKING_SUMMARY.md) | Preregistered 2×2 thinking off vs. on results across MATH-500, Official IFEval, and HumanEval+ (`18,416` gens) |
| [Thinking-mode study — Part 2 & 5-Bench Synthesis](results/v4_thinking/V4_PART2_SUMMARY.md) | Non-saturated Fresh MMLU-Pro + GPQA Diamond (`11,168` gens) & combined 5-benchmark synthesis (`29,584` gens) |
| [Thinking-mode protocols](results/v4_thinking/PROTOCOL.md) | Locked pre-run protocols ([Part 1](results/v4_thinking/PROTOCOL.md), [Part 2](results/v4_thinking/PROTOCOL_PART2.md)) & manifest hashes |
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
