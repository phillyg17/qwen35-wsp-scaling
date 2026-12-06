# Qwen3.5 Weight-Space Programming Scaling

**Scale-Dependent Alignment-Tax Recovery via Module-Asymmetric Task-Vector Scaling**

> **TL;DR:** Can you edit a finished language model's saved weights directly—with simple linear algebra and **zero retraining** to undo accuracy and perplexity drops introduced by chat/instruction post-training? And does that still work as models get bigger? Across four dense **Qwen3.5** sizes (**0.8B, 2B, 4B, and 9B**; both Base and Instruct), we found that **blind single-model weight tweaks failed (0/32 significant wins)**, whereas **module-asymmetric Base↔Instruct task-vector scaling** consistently recovered substantial completion accuracy at **0.8B–4B** (`+0.9` to `+2.0 pp`) before tapering off at **9B** (no statistically significant gain detected), while reducing WikiText-2 perplexity by **8–12%** at every tested size.

![Task-vector accuracy gains across tested model sizes](figures/fig3_scaling_law.png)

---

## 1. Background: What Is This Research About?

If you are new to this area, here are the three concepts behind this repository:

### What is Weight-Space Programming (WSP)?
Normally, changing a language model's behavior requires **training** (fine-tuning on datasets with gradient descent). **Weight-Space Programming (WSP)** instead modifies a model's saved parameter matrices directly using lightweight mathematical operations—taking seconds on a laptop and requiring **no gradient updates or training data**. Examples include:
- **Spectral surgery (LASER):** truncating or rescaling the singular values (SVD) of weight matrices to denoise them.
- **Layer recirculation (RYS):** looping a block of middle layers twice during inference without changing weights.
- **Residual / attention gain scaling:** multiplying specific sub-layer projections or linear-attention decay parameters by small scalars.
- **Task-vector scaling:** taking the difference between a **Base** (pretrained) checkpoint and an **Instruct** (post-trained) checkpoint, $\Delta W = W_{\text{inst}} - W_{\text{base}}$, and rescaling that difference per module type.

### What is the "Alignment Tax"?
Modern LLMs are built in two major stages:
1. **Pretraining (`Base` model):** Trained on massive text corpora to predict the next token. Strong raw language modeling and completion ability, but does not reliably follow chat instructions.
2. **Post-training (`Instruct` model):** Supervised fine-tuning and preference/RL alignment teach the model to chat and follow instructions, but frequently degrade base language modeling perplexity and zero-shot completion accuracy. This drop from Base to Instruct is commonly called the **alignment tax** (shorthand for the observed Base–Instruct benchmark gap).

### Why Qwen3.5 (`0.8B`, `2B`, `4B`, `9B`)?
Most prior WSP papers test a single model size or compare unrelated model families. The dense **Qwen3.5** models (`0.8B`, `2B`, `4B`, `9B`) all share the same **3:1 hybrid architecture**—three **Gated DeltaNet** (linear-attention) layers for every one **Gated Full-Attention** layer, paired with standard **MLP** feed-forward blocks—and release matched **Base** and **Instruct** checkpoints at every size. That makes them an ideal testbed to measure how WSP behaves across an $11\times$ parameter range within one model family. *(Note: width and depth also vary across sizes, and the dense 27B model was not evaluated, so results are within this family and protocol rather than a universal scaling law.)*

---

## 2. Where Weight Edits Were Made — and Why

### Step 1: Testing Blind Single-Model Edits (Exploratory 4×2 Series)
First, we tested four families of single-model edits (requiring only one checkpoint—no Base/Instruct pair) across all 8 checkpoints (`0.8B–9B × Base/Instruct`, 33 DEV candidates per checkpoint):
1. **Residual / Sub-layer Gain:** Scaling MLP, DeltaNet, Full-Attention, or final norm weights (`0.90×` to `1.10×`).
2. **Attention / DeltaNet Decay:** Shifting DeltaNet `A_log` decay rates or Q/K normalization weights.
3. **Spectral Surgery (LASER):** Truncated SVD (`k=0.75–0.88`) and smooth singular-value power sharpening (`p=0.94, 1.06`) on late-quarter MLP `down_proj`, DeltaNet `out_proj`, and Full-Attention `o_proj`.
4. **Period-4 Layer Recirculation (RYS):** Looping 1 or 2 hybrid 4-layer blocks in the middle of the network.

**Result:** Across **32** DEV-selected TEST evaluations, **0 / 32 produced a statistically significant positive accuracy gain**, and **RYS significantly hurt all 4 / 4 Instruct models** (`−1.57%` to `−1.88%`, unadjusted $p < 0.004$).

### Step 2: The Geometric Clue Behind Module-Asymmetric Edits
Inspecting the actual weight changes between each Base and Instruct checkpoint revealed a consistent structural pattern across all four sizes (Figure 1):

![Pre-edit weight geometry and Base-to-Instruct displacement](figures/fig1_geometry.png)

- Post-training moved **MLP weights more than 2.15× as much as Full-Attention or DeltaNet weights** (relative displacement $\|\Delta W\|/\|W\|$: **5.97%–8.94%** in MLPs vs **2.73%–3.98%** in Attention/DeltaNet).
- This motivated a simple hypothesis: if post-training over-perturbs MLPs (hurting base knowledge/completion) while relying on Full-Attention for instruction routing, then **rolling back MLPs and DeltaNet while preserving or slightly boosting Full-Attention** should outperform uniform global rollback. *(Note: weight norms motivate the edit design; they do not by themselves prove a causal routing mechanism.)*

### Step 3: The Winning Module-Asymmetric Task-Vector Edit
Using only the Base and Instruct checkpoints, we modify weights in place via:

$$W_{\text{edited}} = W_{\text{base}} + \alpha_{\text{module}} \cdot (W_{\text{instruct}} - W_{\text{base}})$$

On a uniform 11-candidate DEV grid (`v2_uniform`), **all four model sizes independently selected the exact same module-asymmetric setting (`tv_asym_fa1.10_mlp0.75_dn0.80`)**:

| Module Group | Parameter Pattern | Multiplier ($\alpha$) | Intuition |
| :--- | :--- | :---: | :--- |
| **MLPs** | `*.mlp.*` | **`0.75`** | Roll back 25% of the large post-training MLP weight shift |
| **Gated DeltaNet** | `*linear_attn.*` | **`0.80`** | Roll back 20% of the linear-attention shift |
| **Gated Full Attention** | `*self_attn.*` | **`1.10`** | Preserve and slightly boost (+10%) the full-attention shift |
| **Other Parameters** | embeddings, norms, head | **`0.85`** | Mild 15% rollback toward Base |

---

## 3. Testing Methodology (and How We Controlled Common Pitfalls)

Weight-editing studies are easy to overfit or confound. This study separates its experiments into **three strictly isolated tiers** and enforces four methodological safeguards:

1. **Strict DEV vs. TEST Separation + `no_edit` Guard:** Candidate edits are chosen *only* on DEV splits (with 14-category stratified MMLU-Pro DEV), subject to a hard WikiText-2 perplexity guard (`ΔWT2 ≤ +0.50`) and an explicit `no_edit` option. TEST splits are never used for selection.
2. **Three Separated Evaluation Tiers:**
   - **Tier 1 — Exploratory 4×2 Series (`results/`):** 32 single-model tests + initial Task-Vector exploration across `n = 3,572` TEST items (ARC-Challenge `1,172`, MMLU-Pro `700`, HellaSwag `600`, WinoGrande `1,000`, 4-shot GSM8K `100`) and `100` WikiText-2 chunks (`51,100` tokens).
   - **Tier 2 — Harmonized Rerun, `bs=1` Reference Verification, & Base Controls (`results/v2_uniform/`):** Uniform 11-candidate Task-Vector sweep across all four sizes. Because Tier 2 re-evaluates the same cached 3,572 TEST items as Tier 1, we treat it as a **corrected, harmonized rerun**, not independent confirmation. After a 64-item/benchmark DEV numerical sensitivity check uncovered BF16 batching flips on MMLU-Pro near-ties, we re-evaluated the frozen Instruct and edited checkpoints at **`bs=1` reference** across all previously batched TEST paths (`bs1_sensitivity/`), and evaluated all four **Base** checkpoints at **`bs=1`** (`bs1_base_controls/`) for an apples-to-apples 3-way comparison.
   - **Tier 3 — Locally Preregistered Fresh Zero-Overlap Split (`results/v3_preregistered/`):** Before downloading or building any new evaluation items, we locked [`PREREGISTRATION.md`](results/v3_preregistered/PREREGISTRATION.md) specifying the single frozen edit (`tv_asym_fa1.10_mlp0.75_dn0.80`), zero DEV selection, `bs=1` reference across all paths, and three quantitative pass/fail rules (**H1–H3**). We then built a **2,498-item zero-overlap suite**—adding two brand-new benchmarks (**OpenBookQA** `498`, **CommonsenseQA** `600`) plus strictly disjoint slices of **MMLU-Pro** (`700`), **HellaSwag** (`600`), and **GSM8K** (`100`)—along with `100` additional WikiText-2 test chunks (`100..199`).
3. **Budget-Controlled Chat & Instruction-Following Check (`chat_if_eval.py`):** To check whether rolling back weights breaks chat ability, we evaluated 40 programmatic verifiable instruction prompts (`Custom-IF-40`, cap 256 tokens) and 50 Chat-GSM8K prompts (`enable_thinking=False`). An early 384-token pilot (`archive_gsm384/`) revealed 68% truncation on 2B-Instruct; raising the Chat-GSM8K cap to **5,000 tokens** removed that truncation confound, and cap-hit counts are reported alongside accuracy.
4. **Paired Statistics & Full Provenance:** All accuracy comparisons use exact two-sided McNemar tests, Holm-Bonferroni correction across the 4 sizes, Newcombe-Wilson paired CIs, and a **question-paired, benchmark-stratified bootstrap** (5,000 draws, seed 42) for cross-size scaling slopes. Every Tier 2/3 run logs pre-run SHA256 hashes of weight shards, scripts, datasets, and per-item predictions/scores, audited independently across four `AUDIT.md` records.

---

## 4. Overall Findings & Key Takeaways

| Size | `v2` `bs=1` Ref ΔAcc ($n=3{,}572$, $p_H$) | `v2` Base→Inst Gap & % Recovered (`bs=1`) | `v3` Preregistered Fresh ΔAcc ($n=2{,}498$, $p_H$) | `v3` Additional WT2 ΔPPL (100 chunks, $z$) |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3.5-0.8B** | **+1.37 pp** ($0.0013$) | −2.38 pp (**57.7%** rec) | **+1.68 pp** ($0.0005$) | **−11.8%** (100/100, $z=-34.9$) |
| **Qwen3.5-2B** | **+1.51 pp** ($0.0001$) | −4.12 pp (**36.7%** rec) | **+2.00 pp** ($<10^{-4}$) | **−8.6%** (100/100, $z=-29.0$) |
| **Qwen3.5-4B** | **+0.92 pp** ($0.0069$) | −1.34 pp (**68.8%** rec) | **+0.96 pp** ($0.0344$) | **−9.7%** (100/100, $z=-23.8$) |
| **Qwen3.5-9B** | `+0.22 pp` ($0.5123$) | −1.04 pp (21.6% rec) | `−0.24 pp` ($0.5614$) | **−9.6%** (100/100, $z=-20.6$) |
| **Paired Slope (95% CI)** | **−1.140 pp/10×** `[−1.997, −0.299]` | WT2 PPL gap recovery: **50–63%** | **−1.921 pp/10×** `[−2.942, −0.909]` | **3 / 3 operational criteria met** |

*Accuracy differences are in percentage points (pp); WT2 differences are relative percentages; $p_H$ denotes Holm-adjusted paired McNemar $p$-values (for `v3` 2B, raw $p \approx 3.14\times 10^{-6}$, Holm $\approx 1.26\times 10^{-5}$). All three written operational criteria (H1–H3) were met. H3 establishes PPL improvement at each tested size, **not equality or scale invariance of the effects**. At 9B, no statistically significant accuracy gain was detected; this does not establish zero effect or equivalence.*

![Alignment-tax recovery and Chat/IF controls](figures/fig4_tax_and_chat.png)

### Five Practical Takeaways
1. **Blind single-model weight edits did not improve accuracy here (0 / 32 wins):** Without a Base checkpoint to define the post-training direction, generic gain scaling, DeltaNet decay shifts, LASER SVD surgery, and RYS layer looping failed to produce significant TEST gains—and RYS actively harmed all four Instruct sizes.
2. **Module-asymmetric Task-Vector rollback works reliably at small-to-mid scales (`0.8B–4B`):** Rolling back MLPs (`0.75×`) and DeltaNet (`0.80×`) while boosting Full-Attention (`1.10×`) delivered significant, replicated gains across both the harmonized `bs=1` rerun (`+1.37, +1.51, +0.92 pp`) and the locally preregistered zero-overlap suite (`+1.68, +2.00, +0.96 pp`).
3. **Completion accuracy gains diminish with scale (`−1.14` to `−1.92 pp / 10×`):** On both suites, the question-paired 95% bootstrap slope interval excludes zero, and no statistically significant accuracy gain was detected at `9B` (`+0.22 pp` in `v2`, `−0.24 pp` in `v3`). Base controls show that the observed Base→Instruct completion gap is much smaller at `4B–9B` (`−1.34`, `−1.04 pp`) than at `2B` (`−4.12 pp`), consistent with less completion headroom to recover—though this does not establish a causal mechanism or ceiling for other edits.
4. **Perplexity improvement persists across all four sizes (`0.8B–9B`):** Unlike completion accuracy, WikiText-2 perplexity improved on **100 / 100 chunks at every tested size** in both splits (`−7.8%` to `−12.1%`), recovering `50%–63%` of the Base→Instruct perplexity gap even at `9B`.
5. **Chat & instruction-following controls are encouraging at `2B–9B`, but not a blanket guarantee:** On `Custom-IF-40` + 5,000-token `Chat-GSM8K`, `Base` drops sharply on instruction following (`65.0%` pooled IF vs `77.5%` Instruct), while `tv_asym` avoids collapsing back to Base (`80.0%` pooled IF; pooled combined `80.8%` vs `80.0%` Instruct—descriptive because prompts repeat across sizes). Per-size combined non-inferiority (`−5 pp` margin) passed individually only at **2B** (`+8.9 pp`; IF passed, GSM lower bound `−5.066 pp` narrowly missed); `4B` and `9B` had `0.0 pp` combined difference with underpowered per-size CIs ($n=90$), and `0.8B` dipped `−5.6 pp` (`−7.5 pp` IF). Raw generations and cap-hit counts are saved in `results/v2_uniform/artifacts/`.

---

## 5. Scope and Provenance

- “Fresh” means no normalized prompt/question overlap with earlier cached project evaluations. It does not establish absence from pretraining or semantic independence.
- Registration hashes and local timestamps are consistent with the reported sequence, but are not independently authenticated timestamps.
- The runner changed before the 9B confirmation (adding CPU-stream blending and a baseline resume cache to avoid a Metal GPU timeout). The earlier source snapshot and any reused baseline's original execution provenance have not been recovered, and CPU/GPU edited-weight equivalence was not established. See [the provenance follow-up](results/v3_preregistered/PROVENANCE_FOLLOWUP.md).
- Historical exploratory artifacts are less complete than later runs, including missing full GSM8K generations. Current safeguards cannot reconstruct missing historical evidence.
- Audits checked code, artifacts, statistical calculations and reporting; they did not independently repeat every inference run. This is a research release for scrutiny, not a peer-review or reproducibility certification.

---

## 6. Where to Start

| Path | Contents |
| --- | --- |
| [paper/manuscript.md](paper/manuscript.md), [paper/main.tex](paper/main.tex) | Full draft manuscript (Markdown & arXiv LaTeX; LaTeX not compiled during release review) |
| `results/` | Tier 1: Historical exploratory 4×2 runs |
| [results/v2_uniform/SCALING_SUMMARY.md](results/v2_uniform/SCALING_SUMMARY.md) | Tier 2: Uniform task-vector series, DEV/TEST batching sensitivity, and scaling summary |
| `results/v2_uniform/bs1_sensitivity/` | Frozen-edit `bs=1` reference verification of the three originally batched paths (+ `AUDIT.md`) |
| `results/v2_uniform/bs1_base_controls/` | Harmonized `bs=1` Base controls and three-way comparisons (+ `AUDIT.md`) |
| [results/v3_preregistered/PREREGISTRATION.md](results/v3_preregistered/PREREGISTRATION.md) | Tier 3: Original locked protocol; retained wording is qualified in the current summary |
| [results/v3_preregistered/FRESH_CONFIRMATION_SUMMARY.md](results/v3_preregistered/FRESH_CONFIRMATION_SUMMARY.md) | Tier 3: Fresh confirmation outcomes and interpretation limits (+ `AUDIT.md`) |
| `data/`, `data_fresh/` | Cached benchmark subsets (OpenBookQA text excluded from Git); see [dataset notices](DATASETS.md) |
| `tests/` | 13 CPU-only statistical and provenance regression tests |
| `figures/`, `make_figures.py` | Publication vector PDFs / 300 DPI PNGs and reproducible figure generator |

---

## 7. Verify Saved Results Without Model Inference

Use Python 3.11 or newer in a virtual environment. This path requires only NumPy and Matplotlib; it does not require MLX, model weights, or dataset downloads. It is intended to be platform-independent; the release check was run on macOS arm64. See [validation details](REPRODUCIBILITY.md) for what was actually tested.

```bash
python3 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r requirements-analysis.txt
python verify_release.py
```

`verify_release.py` copies the source, cached data, and result artifacts into a temporary directory without models, Git metadata, or caches. It runs the regression suite and chat grader self-test, regenerates both summaries and all figures, compares the archived v2 summary and fresh-summary JSON to the regenerated versions, and verifies that the original `data/`, `data_fresh/`, `results/`, and `figures/` files were unchanged. Temporary outputs are removed after the check. This checks the saved-result pipeline, not fresh package installation or model-inference reproducibility.

---

## 8. Re-Run Inference on Apple Silicon

The experimental harness targets **Apple Silicon macOS with MLX**; the author used an M1 Max MacBook Pro (64 GB unified memory). The original environment is recorded per run in the JSON provenance. `requirements.txt` is an installation specification, not a complete environment lock. Larger runs need substantial unified memory and temporary disk space. Other inference platforms have not been validated.

Run from the repository root in a separate environment:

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

---

## 9. AI Assistance and Responsibility

Gemini 4 Neon, using high reasoning, was used to implement and perform the experimental analysis. GPT 6 Astra was used to audit all reported results through code review, artifact checks, statistical recomputation, and reporting review. These model names and roles are author-reported. The author directed the study, reviewed outputs, made iterative changes, and retains responsibility for the final work. AI systems are tools, not authors; auditing does not imply independent repetition of all inference runs.

---

## 10. Citation and License

Please cite the author's accompanying [manuscript](paper/manuscript.md), including the repository commit used. No arXiv identifier or DOI is claimed here.

Original project code and author-owned accompanying material are available under the [MIT license](LICENSE). Third-party benchmark content, quoted material, and model weights are excluded from that grant and retain their upstream terms. [DATASETS.md](DATASETS.md) records attribution, transformations, license sources, and unresolved upstream metadata. Model weights are downloaded separately and excluded from Git.
