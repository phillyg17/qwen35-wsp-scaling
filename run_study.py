"""
End-to-End ArXiv / Workshop-Grade Weight-Space Programming Scaling Study Runner (MLX).

Strict Scientific Protocol:
  1. Load model (BF16 in MLX) + verify batched vs bs=1 invariance.
  2. Run Pre-Edit Structural & Spectral Diagnostics (effective rank, residual cosine, DeltaNet A_log).
  3. Evaluate Baseline on DEV (500 stratified items: 120 ARC-C of 297 cached, 140 stratified MMLU-Pro
     [10 per each of 14 categories], 120 HellaSwag, 120 WinoGrande, plus 8x511 = 4,088 WT2 val tokens).
  4. Sweep all 4 single-model WSP families on DEV ONLY, reporting BOTH:
       - `deployable_selected`: explicit `no_edit` baseline + hard PPL guard (delta_ppl <= +0.50, score > 0)
       - `best_edit_diagnostic`: top non-identity candidate per family evaluated on TEST for scaling curves
  5. Evaluate Baseline + Selected Top-per-Family Winners ONCE on the UNTOUCHED TEST SUITE (3,572 items):
       - ARC-Challenge FULL test (1,172)
       - MMLU-Pro test (700)
       - HellaSwag test (600)
       - WinoGrande test (1,000)
       - GSM8K 4-shot CoT test (default 100 via --gsm8k-test, up to 200 cached)
       - WikiText-2 test (100 x 511 = 51,100 scored tokens)
     Saving full paired item-level binary flags, chunk NLLs, and provenance metadata!
  6. If --pair-base-dir is provided, ALSO run Family 5 (11-candidate Task-Vector grid with `no_edit` guard).
"""
import argparse, datetime, hashlib, json, os, platform, time
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model, load_tokenizer
from pathlib import Path

from benchmarks import ensure_all_benchmarks, load_split
from mlx_eval import (
    eval_mmlu_pro, eval_mc, eval_winogrande, eval_wikitext2, eval_gsm8k,
    verify_batch_invariance,
)
from diagnostics import profile_model_structure, compute_base_to_instruct_diff
from interventions import (
    WeightBackup, build_single_model_interventions, RYSContext,
    apply_task_vector_scaling, save_weight_chunks, compute_diff_from_chunks,
    apply_task_vector_scaling_chunked,
)
from provenance import collect_run_provenance
from stats import compare_binary_flags, compare_chunk_nlls

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def composite_dev_score(d_macro: float, d_ppl: float) -> float:
    """Centralized DEV composite score used identically across all runners and summaries."""
    return d_macro - 0.03 * max(0.0, d_ppl) - 0.005 * d_ppl


def _sha16(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def collect_provenance(model_dir: str, extra: dict | None = None) -> dict:
    import glob as _glob, mlx, mlx_lm, numpy as np, transformers
    script_dir = os.path.dirname(os.path.abspath(__file__))
    shards = sorted(os.path.basename(p) for p in _glob.glob(os.path.join(model_dir, "*.safetensors")))
    shard_sizes = {s: os.path.getsize(os.path.join(model_dir, s)) for s in shards}
    prov = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "mlx": getattr(mlx, "__version__", "unknown"),
        "mlx_lm": getattr(mlx_lm, "__version__", "unknown"),
        "transformers": getattr(transformers, "__version__", "unknown"),
        "numpy": np.__version__,
        "config_sha": _sha16(os.path.join(model_dir, "config.json")),
        "index_sha": _sha16(os.path.join(model_dir, "model.safetensors.index.json")),
        "weight_shards": shard_sizes,
        "code_sha": {
            "run_study.py": _sha16(os.path.join(script_dir, "run_study.py")),
            "mlx_eval.py": _sha16(os.path.join(script_dir, "mlx_eval.py")),
            "interventions.py": _sha16(os.path.join(script_dir, "interventions.py")),
            "stats.py": _sha16(os.path.join(script_dir, "stats.py")),
        },
    }
    if extra:
        prov.update(extra)
    return prov


def select_with_no_edit_guard(recs: list[dict], ppl_guard: float = 0.50) -> tuple[dict, str]:
    """
    Returns (best_edit_diagnostic, deployable_selected_name).
    - `deployable_selected_name` includes an explicit `no_edit` baseline (score = 0.0) and enforces
      `d_ppl <= ppl_guard` strictly as a rejection rule (never falls back to guard-failing edits).
    - `best_edit_diagnostic` returns the highest-scoring edit (preferring guarded if any exist)
      for diagnostic scaling curves.
    """
    guarded = [r for r in recs if r["d_ppl"] <= ppl_guard]
    best_diag = max(guarded if guarded else recs, key=lambda r: composite_dev_score(r["d_macro"], r["d_ppl"]))
    if guarded:
        best_g = max(guarded, key=lambda r: composite_dev_score(r["d_macro"], r["d_ppl"]))
        dep = best_g["name"] if composite_dev_score(best_g["d_macro"], best_g["d_ppl"]) > 0.0 else "no_edit"
    else:
        dep = "no_edit"
    return best_diag, dep


def eval_dev_fast(model, tokenizer, dev_mc_bs=48, dev_mmlu_bs=24, dev_wg_bs=1, dev_ppl_chunks=8):
    """Fast stratified DEV screening (500 items across 4 benchmarks + 4,088 WT2 val toks).
    Full untouched TEST set (3,572 items + 51,100 WT2 toks) is used for all reported results."""
    t0 = time.time()
    arc = eval_mc(model, tokenizer, "arc_challenge", split="dev", seq_batch_size=dev_mc_bs, limit=120)
    mmlu = eval_mmlu_pro(model, tokenizer, split="dev", batch_size=dev_mmlu_bs, limit=140)
    hs = eval_mc(model, tokenizer, "hellaswag", split="dev", seq_batch_size=dev_mc_bs, limit=120)
    wg = eval_winogrande(model, tokenizer, split="dev", seq_batch_size=dev_wg_bs, limit=120)
    wt2 = eval_wikitext2(model, tokenizer, split="dev", num_chunks=dev_ppl_chunks)

    macro_acc = (arc["acc_norm"] + mmlu["acc"] + hs["acc_norm"] + wg["acc"]) / 4.0
    total_correct = arc["correct_norm"] + mmlu["correct"] + hs["correct_norm"] + wg["correct"]
    total_n = arc["n"] + mmlu["n"] + hs["n"] + wg["n"]
    _drop = {"flags", "flags_norm", "flags_raw", "item_margins", "preds", "preds_norm", "option_scores", "option_scores_norm"}
    return {
        "macro_acc": round(macro_acc, 5),
        "micro_acc": round(total_correct / total_n, 5),
        "total_correct": total_correct,
        "total_n": total_n,
        "arc": {k: v for k, v in arc.items() if k not in _drop},
        "mmlu_pro": {k: v for k, v in mmlu.items() if k not in _drop},
        "hellaswag": {k: v for k, v in hs.items() if k not in _drop},
        "winogrande": {k: v for k, v in wg.items() if k not in _drop},
        "wikitext2": {"ppl": round(wt2["ppl"], 4), "nll": round(wt2["nll"], 5), "tokens": wt2["tokens"]},
        "time": round(time.time() - t0, 1),
    }


def eval_test_full(model, tokenizer, gsm8k_limit=100, test_mc_bs=32, test_mmlu_bs=16, test_wg_bs=1, test_ppl_chunks=100):
    """Full UNTOUCHED TEST evaluation with per-item flags preserved for exact McNemar & bootstrap CIs."""
    t0 = time.time()
    arc = eval_mc(model, tokenizer, "arc_challenge", split="test", seq_batch_size=test_mc_bs)
    mmlu = eval_mmlu_pro(model, tokenizer, split="test", batch_size=test_mmlu_bs)
    hs = eval_mc(model, tokenizer, "hellaswag", split="test", seq_batch_size=test_mc_bs)
    wg = eval_winogrande(model, tokenizer, split="test", seq_batch_size=test_wg_bs)
    wt2 = eval_wikitext2(model, tokenizer, split="test", num_chunks=test_ppl_chunks)
    gsm = eval_gsm8k(model, tokenizer, split="test", limit=gsm8k_limit) if gsm8k_limit > 0 else None

    all_flags = arc["flags_norm"] + mmlu["flags"] + hs["flags_norm"] + wg["flags"] + (gsm["flags"] if gsm else [])
    accs = [arc["acc_norm"], mmlu["acc"], hs["acc_norm"], wg["acc"]] + ([gsm["acc"]] if gsm else [])
    return {
        "macro_acc": round(sum(accs) / len(accs), 5),
        "micro_acc": round(sum(all_flags) / len(all_flags), 5),
        "total_correct": int(sum(all_flags)),
        "total_n": int(len(all_flags)),
        "all_flags": all_flags,
        "arc_challenge": arc,
        "mmlu_pro": mmlu,
        "hellaswag": hs,
        "winogrande": wg,
        "gsm8k": gsm,
        "wikitext2": wt2,
        "time": round(time.time() - t0, 1),
    }


def summarize_test_vs_base(base_test: dict, cand_test: dict) -> dict:
    out = {}
    for key, fkey in [
        ("arc_challenge", "flags_norm"),
        ("mmlu_pro", "flags"),
        ("hellaswag", "flags_norm"),
        ("winogrande", "flags"),
    ]:
        out[key] = compare_binary_flags(base_test[key][fkey], cand_test[key][fkey])
    if base_test.get("gsm8k") and cand_test.get("gsm8k"):
        out["gsm8k"] = compare_binary_flags(base_test["gsm8k"]["flags"], cand_test["gsm8k"]["flags"])
    out["aggregate_all"] = compare_binary_flags(base_test["all_flags"], cand_test["all_flags"])
    out["wikitext2"] = compare_chunk_nlls(base_test["wikitext2"]["chunk_nlls"], cand_test["wikitext2"]["chunk_nlls"])
    out["macro_delta"] = round(cand_test["macro_acc"] - base_test["macro_acc"], 5)
    return out


def run_single_model_study(tag: str, model_path: str, gsm8k_test: int = 100, skip_rys_gsm8k: bool = False, mc_bs: int = 48, mmlu_bs: int = 24, out_dir: str = RESULTS_DIR):
    print(f"\n======================================================================", flush=True)
    print(f"  RUNNING WSP SCALING STUDY: {tag} ({model_path}) [mc_bs={mc_bs}, mmlu_bs={mmlu_bs}]", flush=True)
    print(f"======================================================================", flush=True)
    # Collect immutable pre-run provenance (weight content SHA256s, code SHA256s, ordered dataset manifest) BEFORE eval!
    prov = collect_run_provenance(
        runner_name="run_study_single",
        model_dirs={"model": model_path},
        effective_settings={
            "tag": tag, "gsm8k_test": gsm8k_test, "skip_rys_gsm8k": skip_rys_gsm8k,
            "mc_bs": mc_bs, "mmlu_bs": mmlu_bs, "ppl_guard": 0.50, "mmlu_dev_stratified": True,
        },
        include_dataset_manifest=True,
    )
    t_load = time.time()
    p = Path(model_path)
    model, config = load_model(p, strict=False)
    tokenizer = load_tokenizer(p)
    print(f"Loaded {tag} in {time.time()-t_load:.1f}s (run_id={prov['run_id']})", flush=True)

    # 1. Verify multi-path per-item batch invariance (ARC, MMLU-Pro, WinoGrande)
    inv = verify_batch_invariance(model, tokenizer, mc_bs=min(mc_bs, 32), mmlu_bs=min(mmlu_bs, 16))
    if (mc_bs, mmlu_bs) != (min(mc_bs, 32), min(mmlu_bs, 16)):
        inv["dev_batch_settings"] = verify_batch_invariance(model, tokenizer, mc_bs=mc_bs, mmlu_bs=mmlu_bs)
    print(f"Batch invariance verified: {inv}", flush=True)

    # 2. Pre-edit structural & spectral diagnostics
    diag = profile_model_structure(model, tokenizer)
    print(f"Diagnostics ({diag['time']}s): L={diag['num_layers']} ({diag['num_linear_layers']} lin / {diag['num_full_attn_layers']} fa), summary={diag['summary']}", flush=True)

    # 3. Baseline DEV
    base_dev = eval_dev_fast(model, tokenizer, dev_mc_bs=mc_bs, dev_mmlu_bs=mmlu_bs)
    print(f"[DEV BASE] macro={base_dev['macro_acc']*100:.2f}% micro={base_dev['micro_acc']*100:.2f}% ({base_dev['total_correct']}/{base_dev['total_n']}) "
          f"| ARC={base_dev['arc']['acc_norm']*100:.1f} MMLU={base_dev['mmlu_pro']['acc']*100:.1f} HS={base_dev['hellaswag']['acc_norm']*100:.1f} WG={base_dev['winogrande']['acc']*100:.1f} "
          f"| WT2={base_dev['wikitext2']['ppl']:.3f} ({base_dev['time']}s)", flush=True)

    # 4. Sweep all 4 standardized WSP families on DEV
    specs = build_single_model_interventions(model)
    print(f"Sweeping {len(specs)} standardized WSP interventions on DEV...", flush=True)
    dev_records = []
    bak = WeightBackup()

    for idx, sp in enumerate(specs):
        if sp["is_rys"]:
            with RYSContext(model, sp["loop_start"], sp["loop_end"]):
                r = eval_dev_fast(model, tokenizer, dev_mc_bs=mc_bs, dev_mmlu_bs=mmlu_bs)
        else:
            sp["apply"](model, bak)
            r = eval_dev_fast(model, tokenizer, dev_mc_bs=mc_bs, dev_mmlu_bs=mmlu_bs)
            bak.restore()
        mx.clear_cache()

        d_macro = r["macro_acc"] - base_dev["macro_acc"]
        d_ppl = r["wikitext2"]["ppl"] - base_dev["wikitext2"]["ppl"]
        rec = {
            "family": sp["family"], "name": sp["name"],
            "macro_acc": r["macro_acc"], "d_macro": round(d_macro, 5),
            "micro_acc": r["micro_acc"],
            "wt2_ppl": r["wikitext2"]["ppl"], "d_ppl": round(d_ppl, 4),
            "details": r,
        }
        dev_records.append(rec)
        mark = " ***" if (d_macro > 0.002 and d_ppl <= 0.35) else ""
        print(f"  [{idx+1:2d}/{len(specs)}] {sp['family']:13s} | {sp['name']:26s} | macro={r['macro_acc']*100:5.2f}% ({d_macro*100:+5.2f}%) | WT2={r['wikitext2']['ppl']:6.3f} ({d_ppl:+6.3f}) ({r['time']}s){mark}", flush=True)

    # 5. Select top 1 candidate per family on DEV, separating deployable (`no_edit` + hard PPL guard) vs diagnostic
    selected_specs = {}
    deployable_by_family = {}
    spec_by_name = {sp["name"]: sp for sp in specs}
    for fam in ["residual_gain", "attn_decay", "spectral", "rys"]:
        fam_recs = [r for r in dev_records if r["family"] == fam]
        if not fam_recs:
            continue
        best, dep_name = select_with_no_edit_guard(fam_recs, ppl_guard=0.50)
        selected_specs[fam] = (best, spec_by_name[best["name"]])
        deployable_by_family[fam] = dep_name
        print(f"  -> Selected [{fam:13s}]: {best['name']} (DEV d_macro={best['d_macro']*100:+.2f}%, d_ppl={best['d_ppl']:+.3f}) | deployable={dep_name}", flush=True)

    # 6. UNTOUCHED TEST EVALUATION (Baseline + Top-1 per family)
    print(f"\n--- RUNNING UNTOUCHED TEST SUITE ({tag}) ---", flush=True)
    test_mc_bs = min(mc_bs, 32)
    test_mmlu_bs = min(mmlu_bs, 16)
    base_test = eval_test_full(model, tokenizer, gsm8k_limit=gsm8k_test, test_mc_bs=test_mc_bs, test_mmlu_bs=test_mmlu_bs)
    print(f"[TEST BASE] macro={base_test['macro_acc']*100:.2f}% micro={base_test['micro_acc']*100:.2f}% ({base_test['total_correct']}/{base_test['total_n']}) "
          f"| ARC={base_test['arc_challenge']['acc_norm']*100:.2f} MMLU={base_test['mmlu_pro']['acc']*100:.2f} HS={base_test['hellaswag']['acc_norm']*100:.2f} "
          f"WG={base_test['winogrande']['acc']*100:.2f} GSM={base_test['gsm8k']['acc']*100 if base_test['gsm8k'] else 0:.2f} "
          f"| WT2={base_test['wikitext2']['ppl']:.4f} ({base_test['time']}s)", flush=True)

    test_comparisons = {}
    edited_raw_outcomes = {}
    for fam, (dev_best, sp) in selected_specs.items():
        g_lim = 0 if (skip_rys_gsm8k and sp["is_rys"]) else gsm8k_test
        if sp["is_rys"]:
            with RYSContext(model, sp["loop_start"], sp["loop_end"]):
                ct = eval_test_full(model, tokenizer, gsm8k_limit=g_lim, test_mc_bs=test_mc_bs, test_mmlu_bs=test_mmlu_bs)
        else:
            sp["apply"](model, bak)
            ct = eval_test_full(model, tokenizer, gsm8k_limit=g_lim, test_mc_bs=test_mc_bs, test_mmlu_bs=test_mmlu_bs)
            bak.restore()
        mx.clear_cache()

        comp = summarize_test_vs_base(base_test, ct)
        test_comparisons[fam] = {
            "selected_name": sp["name"],
            "deployable_selected": deployable_by_family[fam],
            "dev_d_macro": dev_best["d_macro"],
            "dev_d_ppl": dev_best["d_ppl"],
            "test_macro_acc": ct["macro_acc"],
            "test_comparison": comp,
        }
        edited_raw_outcomes[fam] = {
            "selected_name": sp["name"],
            "all_flags": ct["all_flags"],
            "wt2_chunk_nlls": ct["wikitext2"]["chunk_nlls"],
        }
        agg = comp["aggregate_all"]
        wt = comp["wikitext2"]
        print(f"[TEST {fam:13s}] {sp['name']:24s} | agg={agg['new_acc']*100:5.2f}% ({agg['delta_acc']*100:+5.2f}%, ERR={agg['err']*100:+5.2f}%, p={agg['mcnemar_p']:.4f}, 95%CI=[{agg['ci95_lo']*100:+.2f},{agg['ci95_hi']*100:+.2f}]) "
              f"| WT2={wt['new_ppl']:.4f} ({wt['delta_ppl']:+.4f}, z={wt['paired_z']:+.2f})", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{tag}.json")
    compact_base_test = {
        k: ({sk: sv for sk, sv in v.items() if not sk.startswith("flags") and sk not in ("details", "chunk_nlls", "item_margins", "preds", "preds_norm", "option_scores", "option_scores_norm")} if isinstance(v, dict) else v)
        for k, v in base_test.items() if k != "all_flags"
    }
    payload = {
        "run_id": prov["run_id"],
        "tag": tag,
        "model_path": model_path,
        "provenance": prov,
        "batch_invariance": inv,
        "diagnostics": diag,
        "dev_baseline": base_dev,
        "dev_sweep": dev_records,
        "deployable_by_family": deployable_by_family,
        "test_baseline": compact_base_test,
        "test_selected": test_comparisons,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    art_dir = os.path.join(out_dir, "artifacts")
    os.makedirs(art_dir, exist_ok=True)
    raw_path = os.path.join(art_dir, f"{tag}_raw.json")
    with open(raw_path, "w") as f:
        json.dump({
            "run_id": prov["run_id"], "tag": tag, "provenance": prov,
            "base_flags": base_test["all_flags"],
            "base_wt2_chunk_nlls": base_test["wikitext2"]["chunk_nlls"],
            "edited_outcomes": edited_raw_outcomes,
        }, f, indent=2)
    print(f"Saved study report -> {out_path} (paired raw flags -> {raw_path})", flush=True)
    return model, tokenizer, base_test, payload


def run_task_vector_study(size_label: str, base_dir: str, inst_dir: str, gsm8k_test: int = 100, mc_bs: int = 48, mmlu_bs: int = 24, out_dir: str = RESULTS_DIR):
    """Family 5: Base->Instruct weight diff telemetry + Global & Component-wise Task-Vector Scaling."""
    import gc, shutil, tempfile
    print(f"\n======================================================================", flush=True)
    print(f"  RUNNING FAMILY 5 (TASK-VECTOR SCALING): Qwen3.5-{size_label} Base -> Instruct", flush=True)
    print(f"======================================================================", flush=True)
    prov = collect_run_provenance(
        runner_name="run_study_task_vector",
        model_dirs={"base": base_dir, "instruct": inst_dir},
        effective_settings={
            "size": size_label, "gsm8k_test": gsm8k_test, "mc_bs": mc_bs, "mmlu_bs": mmlu_bs, "wg_bs": 1,
            "ppl_guard": 0.50, "mmlu_dev_stratified": True, "n_candidates": 11,
        },
        include_dataset_manifest=True,
    )
    print(f"Pre-run provenance collected (run_id={prov['run_id']})", flush=True)
    base_model, _ = load_model(Path(base_dir), strict=False)
    n_params = sum(v.size for _, v in tree_flatten(base_model.parameters()))
    use_chunked = (n_params > 5_000_000_000)

    tmp_dir = None
    n_chunks = 0
    base_weights = None
    inst_weights = None
    try:
        if use_chunked:
            tmp_dir = tempfile.mkdtemp(prefix=f"wsp_tv_{size_label}_")
            print(f"Large model ({n_params/1e9:.2f}B params) -> using low-RAM chunked Task-Vector streaming ({tmp_dir})", flush=True)
            n_chunks = save_weight_chunks(base_model, tmp_dir, "base", n_chunks=6)
            del base_model
            gc.collect()
            mx.clear_cache()

            inst_model, _ = load_model(Path(inst_dir), strict=False)
            save_weight_chunks(inst_model, tmp_dir, "inst", n_chunks=n_chunks)
            diff_stats = compute_diff_from_chunks(tmp_dir, n_chunks)
        else:
            inst_model, _ = load_model(Path(inst_dir), strict=False)
            diff_stats = compute_base_to_instruct_diff(base_model, inst_model)
            base_weights = dict(tree_flatten(base_model.parameters()))
            inst_weights = dict(tree_flatten(inst_model.parameters()))
            del base_model
            gc.collect()
            mx.clear_cache()

        tokenizer = load_tokenizer(Path(inst_dir))
        inv = verify_batch_invariance(inst_model, tokenizer, mc_bs=min(mc_bs, 32), mmlu_bs=min(mmlu_bs, 16))
        if (mc_bs, mmlu_bs) != (min(mc_bs, 32), min(mmlu_bs, 16)):
            inv["dev_batch_settings"] = verify_batch_invariance(inst_model, tokenizer, mc_bs=mc_bs, mmlu_bs=mmlu_bs)
        print(f"Preflight batch invariance verified: {inv}", flush=True)
        print(f"Base->Instruct relative ||dW||/||W|| by module: {diff_stats['by_module']}", flush=True)

        def _apply_tv(a_lin, a_fa, a_mlp, a_oth):
            if use_chunked:
                apply_task_vector_scaling_chunked(inst_model, tmp_dir, n_chunks, a_lin, a_fa, a_mlp, a_oth)
            else:
                apply_task_vector_scaling(inst_model, base_weights, inst_weights, a_lin, a_fa, a_mlp, a_oth)

        base_dev = eval_dev_fast(inst_model, tokenizer, dev_mc_bs=mc_bs, dev_mmlu_bs=mmlu_bs)
        print(f"[TV DEV BASE (alpha=1.0)] macro={base_dev['macro_acc']*100:.2f}% | WT2={base_dev['wikitext2']['ppl']:.3f}", flush=True)

        tv_grid = [
            ("tv_global_0.85", 0.85, 0.85, 0.85, 0.85),
            ("tv_global_1.15", 1.15, 1.15, 1.15, 1.15),
            ("tv_global_1.30", 1.30, 1.30, 1.30, 1.30),
            ("tv_deltanet_1.25", 1.25, 1.00, 1.00, 1.00),
            ("tv_deltanet_0.75", 0.75, 1.00, 1.00, 1.00),
            ("tv_fullattn_1.25", 1.00, 1.25, 1.00, 1.00),
            ("tv_fullattn_0.75", 1.00, 0.75, 1.00, 1.00),
            ("tv_mlp_1.25", 1.00, 1.00, 1.25, 1.00),
            ("tv_mlp_0.75", 1.00, 1.00, 0.75, 1.00),
            # Module-asymmetric candidates (preserve/boost Full-Attn routing while rolling back MLP/DeltaNet alignment tax)
            ("tv_asym_fa1.0_rest0.80", 0.80, 1.00, 0.80, 0.80),
            ("tv_asym_fa1.10_mlp0.75_dn0.80", 0.80, 1.10, 0.75, 0.85),
        ]

        dev_recs = []
        for name, a_lin, a_fa, a_mlp, a_oth in tv_grid:
            _apply_tv(a_lin, a_fa, a_mlp, a_oth)
            r = eval_dev_fast(inst_model, tokenizer, dev_mc_bs=mc_bs, dev_mmlu_bs=mmlu_bs)
            d_m = r["macro_acc"] - base_dev["macro_acc"]
            d_p = r["wikitext2"]["ppl"] - base_dev["wikitext2"]["ppl"]
            dev_recs.append({"name": name, "alphas": [a_lin, a_fa, a_mlp, a_oth], "macro_acc": r["macro_acc"], "d_macro": round(d_m, 5), "wt2_ppl": r["wikitext2"]["ppl"], "d_ppl": round(d_p, 4)})
            print(f"  {name:28s} | macro={r['macro_acc']*100:5.2f}% ({d_m*100:+5.2f}%) | WT2={r['wikitext2']['ppl']:6.3f} ({d_p:+6.3f})", flush=True)

        # Restore exact Instruct (alpha=1.0) and evaluate Baseline + Best DEV Task-Vector on TEST!
        test_mc_bs = min(mc_bs, 32)
        test_mmlu_bs = min(mmlu_bs, 16)
        _apply_tv(1.0, 1.0, 1.0, 1.0)
        base_test = eval_test_full(inst_model, tokenizer, gsm8k_limit=gsm8k_test, test_mc_bs=test_mc_bs, test_mmlu_bs=test_mmlu_bs)

        best_tv, dep_tv_name = select_with_no_edit_guard(dev_recs, ppl_guard=0.50)
        print(f"  -> Selected Task-Vector on DEV: {best_tv['name']} (d_macro={best_tv['d_macro']*100:+.2f}%, d_ppl={best_tv['d_ppl']:+.3f}) | deployable={dep_tv_name}", flush=True)

        a_lin, a_fa, a_mlp, a_oth = best_tv["alphas"]
        _apply_tv(a_lin, a_fa, a_mlp, a_oth)
        tv_test = eval_test_full(inst_model, tokenizer, gsm8k_limit=gsm8k_test, test_mc_bs=test_mc_bs, test_mmlu_bs=test_mmlu_bs)
        comp = summarize_test_vs_base(base_test, tv_test)
        agg = comp["aggregate_all"]
        wt = comp["wikitext2"]
        print(f"[TEST TASK_VECTOR] {best_tv['name']:28s} | agg={agg['new_acc']*100:5.2f}% ({agg['delta_acc']*100:+5.2f}%, ERR={agg['err']*100:+5.2f}%, p={agg['mcnemar_p']:.4f}) | WT2={wt['new_ppl']:.4f} ({wt['delta_ppl']:+.4f})", flush=True)

        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"task_vector_{size_label}.json")
        with open(out_path, "w") as f:
            json.dump({
                "run_id": prov["run_id"],
                "size": size_label,
                "provenance": prov,
                "batch_invariance": inv,
                "diff_stats": diff_stats,
                "dev_baseline": base_dev,
                "dev_grid": dev_recs,
                "selected": best_tv,
                "deployable_selected": dep_tv_name,
                "test_comparison": comp,
            }, f, indent=2)
        art_dir = os.path.join(out_dir, "artifacts")
        os.makedirs(art_dir, exist_ok=True)
        raw_path = os.path.join(art_dir, f"task_vector_{size_label}_raw.json")
        with open(raw_path, "w") as f:
            json.dump({
                "run_id": prov["run_id"], "size": size_label, "provenance": prov, "selected": best_tv,
                "base_flags": base_test["all_flags"],
                "edited_flags": tv_test["all_flags"],
                "base_wt2_chunk_nlls": base_test["wikitext2"]["chunk_nlls"],
                "edited_wt2_chunk_nlls": tv_test["wikitext2"]["chunk_nlls"],
            }, f, indent=2)
        print(f"Saved task-vector report -> {out_path} (paired raw flags -> {raw_path})", flush=True)
    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="e.g. qwen35_0.8b_base")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--gsm8k-test", type=int, default=100)
    ap.add_argument("--mc-bs", type=int, default=48)
    ap.add_argument("--mmlu-bs", type=int, default=24)
    ap.add_argument("--pair-base-dir", default=None, help="If set with --model-dir (instruct), also run Family 5 task-vector study")
    ap.add_argument("--size-label", default=None)
    ap.add_argument("--only-task-vector", action="store_true", help="Skip single-model study and run only Family 5 task-vector study")
    ap.add_argument("--out-dir", default=RESULTS_DIR, help="Output directory (use e.g. results/v2_uniform to preserve historical results)")
    args = ap.parse_args()

    ensure_all_benchmarks()
    if not args.only_task_vector:
        run_single_model_study(args.tag, args.model_dir, gsm8k_test=args.gsm8k_test, mc_bs=args.mc_bs, mmlu_bs=args.mmlu_bs, out_dir=args.out_dir)
        import gc
        gc.collect()
        mx.clear_cache()
    if args.pair_base_dir:
        run_task_vector_study(args.size_label or args.tag, args.pair_base_dir, args.model_dir, gsm8k_test=args.gsm8k_test, mc_bs=args.mc_bs, mmlu_bs=args.mmlu_bs, out_dir=args.out_dir)
