"""
Frozen-Edit Full 3-Path bs=1 TEST Numerical Sensitivity Verification.

Evaluates the three previously batched TEST scoring paths (ARC-Challenge [1,172],
MMLU-Pro [700], HellaSwag [600]) at exact bs=1 for frozen unedited Instruct and
the frozen DEV-selected edit from v2_uniform (`no new DEV selection`).

Preserves all existing v2_uniform files untouched and saves enriched per-size
artifacts (full per-item predictions, flags, margins, option_scores, exact
evaluated item manifests, and script SHA256) into `<results_dir>/bs1_sensitivity/`.

Strictly verifies matching checkpoints, dataset hashes, ordered item manifests,
and single-item settings (wg_bs=1, gsm8k_test=100, WT2 chunks=100) BEFORE reusing
WinoGrande, GSM8K, and WikiText-2 outcomes from v2_uniform to reconstruct full
3,572-item bs=1 TEST outcomes and side-by-side paired scaling slope intervals.
"""
import argparse, gc, hashlib, json, os, shutil, tempfile, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model, load_tokenizer

from mlx_eval import eval_mc, eval_mmlu_pro
from interventions import (
    apply_task_vector_scaling,
    apply_task_vector_scaling_chunked,
    save_weight_chunks,
)
from provenance import DATA_DIR, _item_id, collect_run_provenance, sha256_file
from stats import compare_binary_flags
from summarize_scaling import (
    _resolve_unique_bench_keys,
    holm_bonferroni,
    ols_log_slope,
    paired_stratified_slope_bootstrap,
)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(WSP_DIR, "models")
V2_DIR = os.path.join(WSP_DIR, "results", "v2_uniform")

SIZE_MODELS = {
    "0.8B": ("Qwen3.5-0.8B-Base", "Qwen3.5-0.8B"),
    "2B":   ("Qwen3.5-2B-Base",   "Qwen3.5-2B"),
    "4B":   ("Qwen3.5-4B-Base",   "Qwen3.5-4B"),
    "9B":   ("Qwen3.5-9B-Base",   "Qwen3.5-9B"),
}

BENCH_ORDER = ("arc_challenge", "mmlu_pro", "hellaswag", "winogrande", "gsm8k")
BATCHED_BENCHES = ("arc_challenge", "mmlu_pro", "hellaswag")
REUSED_BENCHES = ("winogrande", "gsm8k")


def _extract_bench_slices(manifest: dict) -> dict[str, tuple[int, int]]:
    ids = manifest["test_item_ids"]
    slices, off = {}, 0
    for b in BENCH_ORDER:
        n = len(ids[b])
        slices[b] = (off, off + n)
        off += n
    return slices


def _verify_reusable_v2_artifacts(size_label: str, results_dir: str, cur_prov: dict) -> tuple[dict, dict, dict]:
    """Fail-closed verification that v2_uniform report/raw match current checkpoints, data, and bs=1 reuse rules."""
    rep_path = os.path.join(results_dir, f"task_vector_{size_label}.json")
    raw_path = os.path.join(results_dir, "artifacts", f"task_vector_{size_label}_raw.json")
    if not os.path.exists(rep_path) or not os.path.exists(raw_path):
        raise FileNotFoundError(f"Missing v2_uniform report or raw artifact for {size_label}")

    with open(rep_path) as f:
        rep = json.load(f)
    with open(raw_path) as f:
        raw = json.load(f)

    if not rep.get("run_id") or raw.get("run_id") != rep["run_id"]:
        raise ValueError(f"{size_label}: report/raw run_id mismatch")
    if raw.get("selected") != rep.get("selected"):
        raise ValueError(f"{size_label}: report/raw selected edit mismatch")

    orig_prov = rep["provenance"]
    raw_prov = raw["provenance"]
    for role in ("base", "instruct"):
        c_cur = cur_prov["checkpoints"][role]
        c_rep = orig_prov["checkpoints"][role]
        c_raw = raw_prov["checkpoints"][role]
        if c_cur["checkpoint_fingerprint"] != c_rep["checkpoint_fingerprint"] or c_cur["checkpoint_fingerprint"] != c_raw["checkpoint_fingerprint"]:
            raise ValueError(f"{size_label}: checkpoint fingerprint mismatch for {role}")
        if c_cur["weight_shards"] != c_rep["weight_shards"]:
            raise ValueError(f"{size_label}: weight shard SHA256 mismatch for {role}")

    cur_dm = cur_prov["dataset_manifest"]
    rep_dm = orig_prov["dataset_manifest"]
    raw_dm = raw_prov["dataset_manifest"]
    if cur_dm["dataset_files_sha256"] != rep_dm["dataset_files_sha256"] or cur_dm["dataset_files_sha256"] != raw_dm["dataset_files_sha256"]:
        raise ValueError(f"{size_label}: dataset_files_sha256 mismatch")
    if cur_dm["test_item_ids"] != rep_dm["test_item_ids"] or cur_dm["test_item_ids"] != raw_dm["test_item_ids"]:
        raise ValueError(f"{size_label}: ordered test_item_ids mismatch")

    es = orig_prov.get("effective_settings", {})
    if es.get("wg_bs") != 1:
        raise ValueError(f"{size_label}: cannot reuse WinoGrande because orig wg_bs={es.get('wg_bs')} != 1")
    if es.get("gsm8k_test") != 100:
        raise ValueError(f"{size_label}: unexpected gsm8k_test={es.get('gsm8k_test')}")
    if rep["test_comparison"]["wikitext2"].get("chunks") != 100:
        raise ValueError(f"{size_label}: unexpected WT2 chunks")

    slices = _extract_bench_slices(cur_dm)
    total_n = slices["gsm8k"][1]
    if len(raw["base_flags"]) != total_n or len(raw["edited_flags"]) != total_n:
        raise ValueError(f"{size_label}: raw flag length mismatch ({len(raw['base_flags'])} vs {total_n})")

    verification = {
        "orig_run_id": rep["run_id"],
        "orig_report_sha256": sha256_file(rep_path),
        "orig_raw_sha256": sha256_file(raw_path),
        "checkpoints_verified_exact": True,
        "dataset_hashes_verified_exact": True,
        "ordered_test_items_verified_exact": True,
        "reused_settings_verified": {
            "winogrande_wg_bs": es.get("wg_bs"),
            "gsm8k_test_n": es.get("gsm8k_test"),
            "wikitext2_chunks": rep["test_comparison"]["wikitext2"].get("chunks"),
            "orig_mc_bs": es.get("mc_bs"),
            "orig_mmlu_bs": es.get("mmlu_bs"),
        },
    }
    return rep, raw, verification


def _round_scores(scores: list[list[float]], ndigits: int = 6) -> list[list[float]]:
    return [[round(float(x), ndigits) for x in row] for row in scores]


def _eval_three_paths_bs1(model, tokenizer) -> dict:
    t0 = time.time()
    arc = eval_mc(model, tokenizer, "arc_challenge", split="test", seq_batch_size=1, limit=None)
    print(f"    arc_challenge bs=1: {arc['acc_norm']*100:.2f}% ({arc['correct_norm']}/{arc['n']}) [{arc['time']:.1f}s]", flush=True)
    mmlu = eval_mmlu_pro(model, tokenizer, split="test", batch_size=1, limit=None)
    print(f"    mmlu_pro      bs=1: {mmlu['acc']*100:.2f}% ({mmlu['correct']}/{mmlu['n']}) [{mmlu['time']:.1f}s]", flush=True)
    hs = eval_mc(model, tokenizer, "hellaswag", split="test", seq_batch_size=1, limit=None)
    print(f"    hellaswag     bs=1: {hs['acc_norm']*100:.2f}% ({hs['correct_norm']}/{hs['n']}) [{hs['time']:.1f}s]", flush=True)
    return {
        "arc_challenge": {
            "n": arc["n"], "correct": arc["correct_norm"], "acc": round(arc["acc_norm"], 6),
            "preds": [int(x) for x in arc["preds_norm"]],
            "flags": [int(x) for x in arc["flags_norm"]],
            "item_margins": [round(float(x), 6) for x in arc["item_margins"]],
            "option_scores": _round_scores(arc["option_scores_norm"]),
            "time": arc["time"],
        },
        "mmlu_pro": {
            "n": mmlu["n"], "correct": mmlu["correct"], "acc": round(mmlu["acc"], 6),
            "preds": [int(x) for x in mmlu["preds"]],
            "flags": [int(x) for x in mmlu["flags"]],
            "item_margins": [round(float(x), 6) for x in mmlu["item_margins"]],
            "option_scores": _round_scores(mmlu["option_scores"]),
            "time": mmlu["time"],
        },
        "hellaswag": {
            "n": hs["n"], "correct": hs["correct_norm"], "acc": round(hs["acc_norm"], 6),
            "preds": [int(x) for x in hs["preds_norm"]],
            "flags": [int(x) for x in hs["flags_norm"]],
            "item_margins": [round(float(x), 6) for x in hs["item_margins"]],
            "option_scores": _round_scores(hs["option_scores_norm"]),
            "time": hs["time"],
        },
        "total_time": round(time.time() - t0, 2),
    }


def run_single_size(size_label: str, results_dir: str, out_dir: str) -> dict:
    base_name, inst_name = SIZE_MODELS[size_label]
    base_dir = os.path.join(MODELS_DIR, base_name)
    inst_dir = os.path.join(MODELS_DIR, inst_name)
    script_path = os.path.abspath(__file__)

    print(f"\n======================================================================", flush=True)
    print(f"  FROZEN-EDIT 3-PATH bs=1 TEST SENSITIVITY: Qwen3.5-{size_label}", flush=True)
    print(f"======================================================================", flush=True)

    prov = collect_run_provenance(
        runner_name="test_bs1_sensitivity",
        model_dirs={"base": base_dir, "instruct": inst_dir},
        effective_settings={
            "size": size_label,
            "evaluated_paths_bs1": list(BATCHED_BENCHES),
            "reused_paths_already_bs1": ["winogrande", "gsm8k", "wikitext2"],
            "mc_bs": 1,
            "mmlu_bs": 1,
            "wg_bs": 1,
            "gsm8k_test": 100,
            "no_new_dev_selection": True,
        },
        include_dataset_manifest=True,
    )
    prov["code_sha256"][os.path.basename(script_path)] = sha256_file(script_path)
    prov["evaluated_test_item_ids"] = {
        b: prov["dataset_manifest"]["test_item_ids"][b] for b in BATCHED_BENCHES
    }
    prov["reused_test_item_ids"] = {
        b: prov["dataset_manifest"]["test_item_ids"][b] for b in REUSED_BENCHES
    }

    rep, raw, verification = _verify_reusable_v2_artifacts(size_label, results_dir, prov)
    selected = rep["selected"]
    alphas = tuple(selected["alphas"])
    print(f"Verified v2_uniform provenance & reuse rules (orig run_id={rep['run_id']}, frozen edit={selected['name']} alphas={alphas})", flush=True)

    base_model, _ = load_model(Path(base_dir), strict=False)
    n_params = sum(v.size for _, v in tree_flatten(base_model.parameters()))
    use_chunked = (n_params > 5_000_000_000)

    tmp_dir = None
    n_chunks = 0
    base_weights = None
    inst_weights = None
    try:
        if use_chunked:
            tmp_dir = tempfile.mkdtemp(prefix=f"wsp_bs1_{size_label}_")
            print(f"Large model ({n_params/1e9:.2f}B params) -> chunked streaming ({tmp_dir})", flush=True)
            n_chunks = save_weight_chunks(base_model, tmp_dir, "base", n_chunks=6)
            del base_model
            gc.collect()
            mx.clear_cache()
            inst_model, _ = load_model(Path(inst_dir), strict=False)
            save_weight_chunks(inst_model, tmp_dir, "inst", n_chunks=n_chunks)
        else:
            inst_model, _ = load_model(Path(inst_dir), strict=False)
            base_weights = dict(tree_flatten(base_model.parameters()))
            inst_weights = dict(tree_flatten(inst_model.parameters()))
            del base_model
            gc.collect()
            mx.clear_cache()

        tokenizer = load_tokenizer(Path(inst_dir))

        print(f"  [1/2] Evaluating frozen Instruct at bs=1...", flush=True)
        bs1_inst = _eval_three_paths_bs1(inst_model, tokenizer)

        print(f"  [2/2] Applying frozen {selected['name']} {alphas} and evaluating at bs=1...", flush=True)
        if use_chunked:
            apply_task_vector_scaling_chunked(inst_model, tmp_dir, n_chunks, *alphas)
        else:
            apply_task_vector_scaling(inst_model, base_weights, inst_weights, *alphas)
        bs1_edit = _eval_three_paths_bs1(inst_model, tokenizer)

        del inst_model
        gc.collect()
        mx.clear_cache()
    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Reconstruct full 3,572-item flags (bs=1 on ARC/MMLU/HS + verified reused WG/GSM8K)
    slices = _extract_bench_slices(prov["dataset_manifest"])
    orig_base_flags = raw["base_flags"]
    orig_edit_flags = raw["edited_flags"]

    wg_lo, wg_hi = slices["winogrande"]
    gsm_lo, gsm_hi = slices["gsm8k"]
    reused_wg_base = orig_base_flags[wg_lo:wg_hi]
    reused_wg_edit = orig_edit_flags[wg_lo:wg_hi]
    reused_gsm_base = orig_base_flags[gsm_lo:gsm_hi]
    reused_gsm_edit = orig_edit_flags[gsm_lo:gsm_hi]

    bs1_base_by_bench = {
        "arc_challenge": bs1_inst["arc_challenge"]["flags"],
        "mmlu_pro": bs1_inst["mmlu_pro"]["flags"],
        "hellaswag": bs1_inst["hellaswag"]["flags"],
        "winogrande": reused_wg_base,
        "gsm8k": reused_gsm_base,
    }
    bs1_edit_by_bench = {
        "arc_challenge": bs1_edit["arc_challenge"]["flags"],
        "mmlu_pro": bs1_edit["mmlu_pro"]["flags"],
        "hellaswag": bs1_edit["hellaswag"]["flags"],
        "winogrande": reused_wg_edit,
        "gsm8k": reused_gsm_edit,
    }
    bs1_base_all = [x for b in BENCH_ORDER for x in bs1_base_by_bench[b]]
    bs1_edit_all = [x for b in BENCH_ORDER for x in bs1_edit_by_bench[b]]

    # Exact paired comparisons at bs=1 + exact item-level diff vs original batched v2_uniform
    bs1_test_comparison = {}
    batch_vs_bs1_diff = {}
    for b in BENCH_ORDER:
        lo, hi = slices[b]
        ob, oe = orig_base_flags[lo:hi], orig_edit_flags[lo:hi]
        nb, ne = bs1_base_by_bench[b], bs1_edit_by_bench[b]
        bs1_test_comparison[b] = compare_binary_flags(nb, ne)
        inst_flips = sum(1 for a, c in zip(ob, nb) if a != c)
        edit_flips = sum(1 for a, c in zip(oe, ne) if a != c)
        orig_delta = (sum(oe) - sum(ob)) / len(ob) * 100.0
        bs1_delta = (sum(ne) - sum(nb)) / len(nb) * 100.0
        batch_vs_bs1_diff[b] = {
            "n": len(ob),
            "reused": b in REUSED_BENCHES,
            "inst_acc_orig": round(sum(ob) / len(ob), 5),
            "inst_acc_bs1": round(sum(nb) / len(nb), 5),
            "inst_flag_flips": inst_flips,
            "edit_acc_orig": round(sum(oe) / len(oe), 5),
            "edit_acc_bs1": round(sum(ne) / len(ne), 5),
            "edit_flag_flips": edit_flips,
            "delta_orig_pp": round(orig_delta, 4),
            "delta_bs1_pp": round(bs1_delta, 4),
            "edit_benefit_drift_orig_minus_bs1_pp": round(orig_delta - bs1_delta, 4),
        }

    bs1_test_comparison["aggregate_all"] = compare_binary_flags(bs1_base_all, bs1_edit_all)
    bs1_test_comparison["wikitext2"] = rep["test_comparison"]["wikitext2"]
    bs1_test_comparison["macro_delta"] = round(
        float(np.mean([bs1_test_comparison[b]["delta_acc"] for b in BENCH_ORDER])), 5
    )

    orig_agg = rep["test_comparison"]["aggregate_all"]
    bs1_agg = bs1_test_comparison["aggregate_all"]
    batch_vs_bs1_diff["aggregate_all"] = {
        "n": len(bs1_base_all),
        "inst_acc_orig": orig_agg["base_acc"],
        "inst_acc_bs1": bs1_agg["base_acc"],
        "inst_flag_flips": sum(1 for a, c in zip(orig_base_flags, bs1_base_all) if a != c),
        "edit_acc_orig": orig_agg["new_acc"],
        "edit_acc_bs1": bs1_agg["new_acc"],
        "edit_flag_flips": sum(1 for a, c in zip(orig_edit_flags, bs1_edit_all) if a != c),
        "delta_orig_pp": round(orig_agg["delta_acc"] * 100.0, 4),
        "delta_bs1_pp": round(bs1_agg["delta_acc"] * 100.0, 4),
        "edit_benefit_drift_orig_minus_bs1_pp": round((orig_agg["delta_acc"] - bs1_agg["delta_acc"]) * 100.0, 4),
    }

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"test_bs1_{size_label}.json")
    payload = {
        "run_id": prov["run_id"],
        "size": size_label,
        "selected": selected,
        "provenance": prov,
        "verification": verification,
        "orig_test_comparison": rep["test_comparison"],
        "bs1_test_comparison": bs1_test_comparison,
        "batch_vs_bs1_diff": batch_vs_bs1_diff,
        "base_flags_bs1": bs1_base_all,
        "edited_flags_bs1": bs1_edit_all,
        "bs1_detailed_paths": {
            "instruct": bs1_inst,
            "selected_edit": bs1_edit,
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(
        f"  [DONE {size_label}] orig Δ={orig_agg['delta_acc']*100:+.2f}% (p={orig_agg['mcnemar_p']:.4f}) | "
        f"bs=1 Δ={bs1_agg['delta_acc']*100:+.2f}% (p={bs1_agg['mcnemar_p']:.4f}) | "
        f"drift(orig-bs1)={(orig_agg['delta_acc']-bs1_agg['delta_acc'])*100:+.3f} pp | "
        f"flips(inst/edit)={batch_vs_bs1_diff['aggregate_all']['inst_flag_flips']}/{batch_vs_bs1_diff['aggregate_all']['edit_flag_flips']}",
        flush=True,
    )
    print(f"  Saved -> {out_path}", flush=True)
    return payload


def build_combined_bs1_summary(results_dir: str, out_dir: str, sizes: list[str]) -> dict:
    """Recomputes side-by-side original vs bs=1 gains, Holm p-values, and paired 4-scale slope bootstrap."""
    per_size = []
    aligned_orig, aligned_bs1 = {}, {}
    ref_keys, ref_fp, strata_slices = None, None, None

    for sz in sizes:
        fp = os.path.join(out_dir, f"test_bs1_{sz}.json")
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Missing {fp}")
        with open(fp) as f:
            d = json.load(f)
        sb = float(sz.upper().replace("B", ""))
        per_size.append((sb, sz, d))

        raw_fp = os.path.join(results_dir, "artifacts", f"task_vector_{sz}_raw.json")
        with open(raw_fp) as f:
            raw = json.load(f)

        dm = d["provenance"]["dataset_manifest"]
        fp_hashes = dm["dataset_files_sha256"]
        keys, bounds, off = [], [], 0
        for b in BENCH_ORDER:
            resolved = _resolve_unique_bench_keys(b, dm["test_item_ids"][b], fp_hashes)
            keys.extend((b, k) for k in resolved)
            bounds.append((off, off + len(resolved)))
            off += len(resolved)
        if ref_keys is None:
            ref_keys, ref_fp, strata_slices = keys, fp_hashes, bounds
        elif keys != ref_keys or fp_hashes != ref_fp:
            raise ValueError(f"Cross-size manifest mismatch at {sz}")

        aligned_orig[sb] = np.asarray(raw["edited_flags"], dtype=float) - np.asarray(raw["base_flags"], dtype=float)
        aligned_bs1[sb] = np.asarray(d["edited_flags_bs1"], dtype=float) - np.asarray(d["base_flags_bs1"], dtype=float)

    per_size.sort(key=lambda x: x[0])
    orig_p = [d["orig_test_comparison"]["aggregate_all"]["mcnemar_p"] for _, _, d in per_size]
    bs1_p = [d["bs1_test_comparison"]["aggregate_all"]["mcnemar_p"] for _, _, d in per_size]
    orig_holm = dict(zip([sz for _, sz, _ in per_size], holm_bonferroni(orig_p)))
    bs1_holm = dict(zip([sz for _, sz, _ in per_size], holm_bonferroni(bs1_p)))

    boot_orig = paired_stratified_slope_bootstrap(aligned_orig, strata_slices, n_boot=5000, seed=42)
    boot_bs1 = paired_stratified_slope_bootstrap(aligned_bs1, strata_slices, n_boot=5000, seed=42)

    sb_list = [x[0] for x in per_size]
    bench_slopes_orig, bench_slopes_bs1 = {}, {}
    for b in BENCH_ORDER:
        vo = [d["orig_test_comparison"][b]["delta_acc"] * 100.0 for _, _, d in per_size]
        vb = [d["bs1_test_comparison"][b]["delta_acc"] * 100.0 for _, _, d in per_size]
        bench_slopes_orig[b] = round(ols_log_slope(sb_list, vo)["slope"], 3)
        bench_slopes_bs1[b] = round(ols_log_slope(sb_list, vb)["slope"], 3)

    macro_o = [d["orig_test_comparison"]["macro_delta"] * 100.0 for _, _, d in per_size]
    macro_b = [d["bs1_test_comparison"]["macro_delta"] * 100.0 for _, _, d in per_size]

    summary = {
        "sizes": [sz for _, sz, _ in per_size],
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "per_size": [
            {
                "size": sz,
                "run_id": d["run_id"],
                "orig_run_id": d["verification"]["orig_run_id"],
                "selected_edit": d["selected"]["name"],
                "orig_agg": d["orig_test_comparison"]["aggregate_all"],
                "orig_holm_p": round(orig_holm[sz], 6),
                "bs1_agg": d["bs1_test_comparison"]["aggregate_all"],
                "bs1_holm_p": round(bs1_holm[sz], 6),
                "diff_summary": d["batch_vs_bs1_diff"],
            }
            for _, sz, d in per_size
        ],
        "paired_slope_bootstrap": {
            "original_batched": boot_orig,
            "exact_bs1": boot_bs1,
            "slope_diff_orig_minus_bs1_pp_per_10x": round(boot_orig["slope_pp_per_10x"] - boot_bs1["slope_pp_per_10x"], 4),
        },
        "descriptive_benchmark_slopes_pp_per_10x": {
            "original_batched": bench_slopes_orig,
            "exact_bs1": bench_slopes_bs1,
            "equal_weight_macro_orig": round(ols_log_slope(sb_list, macro_o)["slope"], 3),
            "equal_weight_macro_bs1": round(ols_log_slope(sb_list, macro_b)["slope"], 3),
        },
    }
    sum_path = os.path.join(out_dir, "test_bs1_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved combined bs=1 TEST sensitivity summary -> {sum_path}", flush=True)
    print(f"  Original paired slope: {boot_orig['slope_pp_per_10x']:+.3f} pp/10x 95% CI [{boot_orig['ci95_lo']:+.3f}, {boot_orig['ci95_hi']:+.3f}]", flush=True)
    print(f"  Exact bs=1 paired slope: {boot_bs1['slope_pp_per_10x']:+.3f} pp/10x 95% CI [{boot_bs1['ci95_lo']:+.3f}, {boot_bs1['ci95_hi']:+.3f}]", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["0.8B", "2B", "4B", "9B"])
    ap.add_argument("--results-dir", default=V2_DIR)
    ap.add_argument("--out-dir", default=os.path.join(V2_DIR, "bs1_sensitivity"))
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if not args.summarize_only:
        for sz in args.sizes:
            run_single_size(sz, args.results_dir, args.out_dir)

    if len(args.sizes) >= 2 and all(os.path.exists(os.path.join(args.out_dir, f"test_bs1_{sz}.json")) for sz in args.sizes):
        build_combined_bs1_summary(args.results_dir, args.out_dir, args.sizes)


if __name__ == "__main__":
    main()
