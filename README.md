# Qwen3.5 Weight-Space Programming Scaling Study

**Scale-Dependent Alignment-Tax Recovery via Module-Asymmetric Task-Vector Scaling**

Research code, saved evaluation artifacts, audit records, figures and a draft [paper](paper/manuscript.md) for four tested dense Qwen3.5 sizes: **0.8B, 2B, 4B and 9B**, each with Base and Instruct checkpoints. These models share a hybrid Gated DeltaNet/full-attention design, but depth and width vary. The dense 27B model was not evaluated. Results are within this family and evaluation protocol, not a universal scaling law.

![Task-vector accuracy gains across tested model sizes](figures/fig3_scaling_law.png)

## Findings

Across 32 DEV-selected exploratory single-model tests, no statistically significant positive accuracy gain was detected. RYS reduced accuracy at all four Instruct sizes (unadjusted p < 0.004). Weight geometry shows descriptive associations with width/depth and larger relative Base-to-Instruct shifts in MLPs; four sizes do not establish structural laws.

The same module-asymmetric task-vector edit (`tv_asym_fa1.10_mlp0.75_dn0.80`) was selected separately at all four sizes from the uniform 11-candidate DEV grid. It scales the Base-to-Instruct displacement by 0.75 for MLPs, 0.80 for DeltaNet, 1.10 for full attention and 0.85 for other parameters. The frozen edit was evaluated at exact bs=1 and on a locally preregistered fresh suite of 2,498 questions plus 100 WikiText-2 chunks. Base controls quantify observed Base–Instruct gaps; they do not establish a causal mechanism or a ceiling on possible gains.

| Size | `v2` Exact `bs=1` ΔAcc ($n=3{,}572$, $p_H$) | `v2` Base→Inst Tax & % Recovered (`bs=1`) | `v3` Preregistered Fresh ΔAcc ($n=2{,}498$, $p_H$) | `v3` Unseen WT2 ΔPPL (100 chunks, $z$) |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3.5-0.8B** | **+1.37 pp** ($0.0013$) | −2.38 pp (**57.7%** rec) | **+1.68 pp** ($0.0005$) | **−11.8%** (100/100, $z=-34.9$) |
| **Qwen3.5-2B** | **+1.51 pp** ($0.0001$) | −4.12 pp (**36.7%** rec) | **+2.00 pp** ($<10^{-4}$) | **−8.6%** (100/100, $z=-29.0$) |
| **Qwen3.5-4B** | **+0.92 pp** ($0.0069$) | −1.34 pp (**68.8%** rec) | **+0.96 pp** ($0.0344$) | **−9.7%** (100/100, $z=-23.8$) |
| **Qwen3.5-9B** | `+0.22 pp` ($0.5123$) | −1.04 pp (21.6% rec) | `−0.24 pp` ($0.5614$) | **−9.6%** (100/100, $z=-20.6$) |
| **Paired Slope (95% CI)** | **−1.140 pp/10×** `[−1.997, −0.299]` | WT2 PPL gap recovery: **50–63%** | **−1.921 pp/10×** `[−2.942, −0.909]` | **3 / 3 operational criteria met** |


Accuracy differences are percentage points (pp); WT2 differences are relative percentages. p_H denotes Holm-adjusted paired McNemar p-values. All three written operational criteria were met. H3 establishes PPL improvement at each tested size, **not equality or scale invariance of the effects**. At 9B, no statistically significant accuracy gain was detected; this does not establish zero effect or equivalence.

The chat control uses 40 custom verifiable instruction prompts and 50 Chat-GSM8K questions per size (IF cap 256; GSM8K cap 5,000; thinking disabled). Combined non-inferiority at a −5 pp margin passed only at **2B**. The 4B and 9B combined point estimates were unchanged, but preservation was not established by the non-inferiority test. At 0.8B the combined difference was −5.6 pp. Pooled prompt results are descriptive because prompts repeat across sizes. Raw generations and cap-hit counts are saved in `results/v2_uniform/artifacts/`.

## Scope and provenance

- “Fresh” means no normalized prompt/question overlap with earlier cached project evaluations. It does not establish absence from pretraining or semantic independence.
- Registration hashes and local timestamps are consistent with the reported sequence, but are not independently authenticated timestamps.
- The runner changed before the 9B confirmation. The earlier source snapshot and any reused baseline's original execution provenance have not been recovered. CPU/GPU edited-weight equivalence was not established. See [the provenance follow-up](results/v3_preregistered/PROVENANCE_FOLLOWUP.md).
- Historical exploratory artifacts are less complete than later runs, including missing full GSM8K generations. Current safeguards cannot reconstruct missing historical evidence.
- Audits checked code, artifacts, statistical calculations and reporting; they did not independently repeat every inference run. This is a research release for scrutiny, not a peer-review or reproducibility certification.

## Where to start

| Path | Contents |
| --- | --- |
| [paper/manuscript.md](paper/manuscript.md), [paper/main.tex](paper/main.tex) | Draft manuscript; LaTeX has not been compiled during release review |
| `results/` | Historical exploratory runs |
| [results/v2_uniform/SCALING_SUMMARY.md](results/v2_uniform/SCALING_SUMMARY.md) | Uniform task-vector series, batching sensitivity and scaling summary |
| `results/v2_uniform/bs1_sensitivity/` | Exact bs=1 verification of the three originally batched paths |
| `results/v2_uniform/bs1_base_controls/` | Base controls and three-way comparisons |
| [results/v3_preregistered/PREREGISTRATION.md](results/v3_preregistered/PREREGISTRATION.md) | Original locked protocol; retained wording is qualified in the current summary |
| [results/v3_preregistered/FRESH_CONFIRMATION_SUMMARY.md](results/v3_preregistered/FRESH_CONFIRMATION_SUMMARY.md) | Fresh confirmation and interpretation limits |
| `data/`, `data_fresh/` | Cached benchmark subsets (OpenBookQA text excluded from Git); see [dataset notices](DATASETS.md) |
| `tests/` | Statistical and provenance regression tests |
| `figures/`, `make_figures.py` | Figures and generator |

## Verify saved results without model inference

Use Python 3.11 or newer in a virtual environment. This path requires only NumPy and Matplotlib; it does not require MLX, model weights or dataset downloads. It is intended to be platform-independent; the release check was run on macOS arm64. See [validation details](REPRODUCIBILITY.md) for what was actually tested.

```bash
python3 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r requirements-analysis.txt
python verify_release.py
```

`verify_release.py` copies the source, cached data and result artifacts into a temporary directory without models, Git metadata or caches. It runs the regression suite and chat grader self-test, regenerates both summaries and all figures, compares the fresh-summary JSON to the archived version, and verifies that the original data/results/figures were unchanged. Temporary outputs are removed after the check; failures report the failing command's output. This checks the saved-result pipeline, not fresh package installation or model-inference reproducibility.

## Re-run inference on Apple Silicon

The experimental harness targets **Apple Silicon macOS with MLX**; the author used an M1 Max MacBook Pro. The original environment is recorded per run in the JSON provenance. `requirements.txt` is an installation specification, not a complete environment lock. Larger runs need substantial unified memory and temporary disk space. Other inference platforms have not been validated.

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

# Frozen-edit sensitivity against the archived v2 reference.
python test_bs1_sensitivity.py --sizes 0.8B 2B 4B 9B \
  --results-dir results/v2_uniform --out-dir "$WSP_RUN_DIR/bs1_sensitivity"
python base_bs1_controls.py --sizes 0.8B 2B 4B 9B \
  --results-dir results/v2_uniform --out-dir "$WSP_RUN_DIR/bs1_base_controls"

# Frozen fresh-confirmation protocol, all four sizes.
python run_fresh_confirmation.py --sizes 0.8B 2B 4B 9B \
  --out-dir "$WSP_RUN_DIR/v3_preregistered"
```

`restore_openbookqa.py` obtains the Git-excluded questions from the publisher through the existing builder and installs them only if they match the archived SHA256. It leaves an existing cache unchanged. This download is needed for fresh inference, not saved-result verification. See [dataset notices](DATASETS.md) for the reason for excluding that text.

The sensitivity and Base-control examples compare against the **archived** v2 reports, not the one-size DEV rerun above. The three-path sensitivity runner reuses archived WinoGrande/GSM8K flags and WT2 results; it is not a new inference run on every path. Its checkpoint and dataset checks reject mismatches. Use the committed cached splits for historical comparisons: regenerating them against changing upstream datasets can change hashes or ordering. `benchmarks.py` and `build_fresh_split.py` document split construction, but overwrite their local caches when explicitly rebuilding. Do not point reruns or summary regeneration at archived outputs; use the isolated verifier or new output directories.

## AI assistance and responsibility

Gemini 4 Neon, using high reasoning, was used to implement and perform the experimental analysis. GPT 6 Astra was used to audit all reported results through code review, artifact checks, statistical recomputation and reporting review. These model names and roles are author-reported. Philip Goeckel directed the study, reviewed outputs, made iterative changes and retains responsibility for the final work. AI systems are tools, not authors; auditing does not imply independent repetition of all inference runs.

## Citation and license

Please cite Philip Goeckel's accompanying [manuscript](paper/manuscript.md), including the repository commit used. No arXiv identifier or DOI is claimed here.

Original project code and author-owned accompanying material are available under the [MIT license](LICENSE). Third-party benchmark content, quoted material and model weights are excluded from that grant and retain their upstream terms. [DATASETS.md](DATASETS.md) records attribution, transformations, license sources and unresolved upstream metadata. Model weights are downloaded separately and excluded from Git.
