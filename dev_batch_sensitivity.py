"""
Bounded DEV Batch-Size Numerical Sensitivity Check (v2_uniform Audit Follow-Up).

Evaluates a frozen larger DEV slice (default 64 items per benchmark across ARC-C,
MMLU-Pro [stratified], HellaSwag, and WinoGrande = 256 DEV items per model state)
on BOTH unedited Instruct and the DEV-selected edit (`tv_asym_fa1.10_mlp0.75_dn0.80`),
comparing each size's actual v2_uniform run batch sizes against a common `bs=1`
reference. Never touches TEST splits.
"""
import argparse, gc, json, os, shutil, tempfile, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model, load_tokenizer

from mlx_eval import eval_mc, eval_mmlu_pro, eval_winogrande
from interventions import (
    apply_task_vector_scaling,
    apply_task_vector_scaling_chunked,
    save_weight_chunks,
)
from provenance import collect_run_provenance, sha256_file

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(WSP_DIR, "models")
V2_DIR = os.path.join(WSP_DIR, "results", "v2_uniform")

# Exact batch settings recorded in v2_uniform task_vector_*.json
V2_SIZE_CONFIGS = [
    ("0.8B", "Qwen3.5-0.8B-Base", "Qwen3.5-0.8B", 32, 16, 1),
    ("2B",   "Qwen3.5-2B-Base",   "Qwen3.5-2B",   32, 16, 1),
    ("4B",   "Qwen3.5-4B-Base",   "Qwen3.5-4B",   24, 12, 1),
    ("9B",   "Qwen3.5-9B-Base",   "Qwen3.5-9B",   16,  8, 1),
]

SELECTED_NAME = "tv_asym_fa1.10_mlp0.75_dn0.80"
SELECTED_ALPHAS = (0.80, 1.10, 0.75, 0.85)


def compare_path(res_bs1: dict, res_run: dict, pred_key: str, score_key: str, flag_key: str) -> dict:
    p1, pr = res_bs1[pred_key], res_run[pred_key]
    s1, sr = res_bs1[score_key], res_run[score_key]
    m1, mr = res_bs1["item_margins"], res_run["item_margins"]
    f1, fr = res_bs1[flag_key], res_run[flag_key]
    n = len(p1)
    assert len(pr) == n and len(s1) == n and len(sr) == n

    all_diffs = []
    flips = []
    for i in range(n):
        d_item = max(abs(a - b) for a, b in zip(s1[i], sr[i]))
        all_diffs.extend(abs(a - b) for a in [] for b in [])  # no-op
        for a, b in zip(s1[i], sr[i]):
            all_diffs.append(abs(a - b))
        if p1[i] != pr[i]:
            flips.append({
                "idx": i,
                "pred_bs1": int(p1[i]),
                "pred_run": int(pr[i]),
                "correct_bs1": int(f1[i]),
                "correct_run": int(fr[i]),
                "margin_bs1": round(float(m1[i]), 5),
                "margin_run": round(float(mr[i]), 5),
                "max_opt_score_diff": round(float(d_item), 5),
            })

    acc_bs1 = sum(f1) / n
    acc_run = sum(fr) / n
    return {
        "n_items": n,
        "n_option_flips": len(flips),
        "flip_rate": round(len(flips) / n, 5),
        "acc_bs1": round(acc_bs1, 5),
        "acc_run": round(acc_run, 5),
        "acc_drift_pp": round((acc_run - acc_bs1) * 100.0, 4),
        "max_abs_opt_score_diff": round(float(max(all_diffs)), 5),
        "mean_abs_opt_score_diff": round(float(np.mean(all_diffs)), 5),
        "max_abs_margin_diff": round(float(max(abs(a - b) for a, b in zip(m1, mr))), 5),
        "flips": flips,
        "preds_bs1": [int(x) for x in p1],
        "preds_run": [int(x) for x in pr],
        "flags_bs1": [int(x) for x in f1],
        "flags_run": [int(x) for x in fr],
        "option_scores_bs1": [[round(float(x), 6) for x in row] for row in s1],
        "option_scores_run": [[round(float(x), 6) for x in row] for row in sr],
    }


def eval_all_four_dev(model, tokenizer, mc_bs: int, mmlu_bs: int, wg_bs: int, n_items: int) -> dict:
    return {
        "arc_challenge": eval_mc(model, tokenizer, "arc_challenge", split="dev", seq_batch_size=mc_bs, limit=n_items),
        "mmlu_pro": eval_mmlu_pro(model, tokenizer, split="dev", batch_size=mmlu_bs, limit=n_items),
        "hellaswag": eval_mc(model, tokenizer, "hellaswag", split="dev", seq_batch_size=mc_bs, limit=n_items),
        "winogrande": eval_winogrande(model, tokenizer, split="dev", seq_batch_size=wg_bs, limit=n_items),
    }


def run_size(size_label: str, base_name: str, inst_name: str, mc_bs: int, mmlu_bs: int, wg_bs: int, n_items: int) -> list[dict]:
    base_dir = os.path.join(MODELS_DIR, base_name)
    inst_dir = os.path.join(MODELS_DIR, inst_name)
    print(f"\n=== DEV Sensitivity Check: Qwen3.5-{size_label} (n={n_items}/bench, run bs={mc_bs}/{mmlu_bs}/{wg_bs} vs 1/1/1) ===", flush=True)
    t0 = time.time()

    base_model, _ = load_model(Path(base_dir), strict=False)
    n_params = sum(v.size for _, v in tree_flatten(base_model.parameters()))
    use_chunked = (n_params > 5_000_000_000)

    tmp_dir = None
    n_chunks = 0
    base_weights = None
    inst_weights = None
    records = []
    try:
        if use_chunked:
            tmp_dir = tempfile.mkdtemp(prefix=f"wsp_sens_{size_label}_")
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

        path_meta = [
            ("arc_challenge", "preds_norm", "option_scores_norm", "flags_norm"),
            ("mmlu_pro", "preds", "option_scores", "flags"),
            ("hellaswag", "preds_norm", "option_scores_norm", "flags_norm"),
            ("winogrande", "preds", "option_scores", "flags"),
        ]

        raw_by_state = {}
        for state_name in ("instruct", SELECTED_NAME):
            if state_name == SELECTED_NAME:
                if use_chunked:
                    apply_task_vector_scaling_chunked(inst_model, tmp_dir, n_chunks, *SELECTED_ALPHAS)
                else:
                    apply_task_vector_scaling(inst_model, base_weights, inst_weights, *SELECTED_ALPHAS)

            res_bs1 = eval_all_four_dev(inst_model, tokenizer, mc_bs=1, mmlu_bs=1, wg_bs=1, n_items=n_items)
            res_run = eval_all_four_dev(inst_model, tokenizer, mc_bs=mc_bs, mmlu_bs=mmlu_bs, wg_bs=wg_bs, n_items=n_items)
            raw_by_state[state_name] = (res_bs1, res_run)

            paths = {}
            drifts = []
            for b, pk, sk, fk in path_meta:
                comp = compare_path(res_bs1[b], res_run[b], pk, sk, fk)
                paths[b] = comp
                drifts.append(comp["acc_drift_pp"])

            macro_drift = round(float(np.mean(drifts)), 4)
            rec = {
                "size": size_label,
                "model_state": state_name,
                "batch_settings": {"mc_bs": mc_bs, "mmlu_bs": mmlu_bs, "wg_bs": wg_bs},
                "paths": paths,
                "macro_acc_drift_pp": macro_drift,
            }
            records.append(rec)
            summary_str = " | ".join(
                f"{b[:4]}:{paths[b]['n_option_flips']}/{n_items} (d={paths[b]['max_abs_opt_score_diff']:.3f})"
                for b, _, _, _ in path_meta
            )
            print(f"  [{size_label} {state_name:28s}] {summary_str} | macro_drift={macro_drift:+.3f} pp", flush=True)

        # Compute paired treatment-effect drift: (edit - inst)_run - (edit - inst)_bs1
        inst_b1, inst_rn = raw_by_state["instruct"]
        edit_b1, edit_rn = raw_by_state[SELECTED_NAME]
        delta_drift = {}
        for b, _, _, fk in path_meta:
            d_b1 = (sum(edit_b1[b][fk]) - sum(inst_b1[b][fk])) / n_items * 100.0
            d_rn = (sum(edit_rn[b][fk]) - sum(inst_rn[b][fk])) / n_items * 100.0
            delta_drift[b] = {
                "delta_bs1_pp": round(d_b1, 4),
                "delta_run_pp": round(d_rn, 4),
                "treatment_drift_pp": round(d_rn - d_b1, 4),
            }
        macro_d_b1 = float(np.mean([delta_drift[b]["delta_bs1_pp"] for b in delta_drift]))
        macro_d_rn = float(np.mean([delta_drift[b]["delta_run_pp"] for b in delta_drift]))
        records[-1]["paired_treatment_effect_vs_bs1"] = {
            "by_benchmark": delta_drift,
            "macro_delta_bs1_pp": round(macro_d_b1, 4),
            "macro_delta_run_pp": round(macro_d_rn, 4),
            "macro_treatment_drift_pp": round(macro_d_rn - macro_d_b1, 4),
        }
        print(f"  [{size_label} paired Δ(edit-inst)] bs=1: {macro_d_b1:+.3f} pp | run_bs: {macro_d_rn:+.3f} pp | drift: {macro_d_rn - macro_d_b1:+.3f} pp ({time.time()-t0:.1f}s)", flush=True)

        del inst_model
        gc.collect()
        mx.clear_cache()
    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-items", type=int, default=64, help="Frozen DEV items per benchmark (default 64)")
    ap.add_argument("--sizes", nargs="+", default=["0.8B", "2B", "4B", "9B"])
    ap.add_argument("--out-dir", default=V2_DIR)
    args = ap.parse_args()

    selected_cfgs = [c for c in V2_SIZE_CONFIGS if c[0] in args.sizes]
    model_dirs = {}
    for sz, bn, ins, *_ in selected_cfgs:
        model_dirs[f"{sz}_base"] = os.path.join(MODELS_DIR, bn)
        model_dirs[f"{sz}_instruct"] = os.path.join(MODELS_DIR, ins)

    prov = collect_run_provenance(
        runner_name="dev_batch_sensitivity",
        model_dirs=model_dirs,
        effective_settings={
            "n_items_per_bench": args.n_items,
            "sizes": [c[0] for c in selected_cfgs],
            "selected_edit": SELECTED_NAME,
            "selected_alphas": list(SELECTED_ALPHAS),
            "split": "dev_only",
        },
        include_dataset_manifest=True,
    )
    script_path = os.path.abspath(__file__)
    prov["code_sha256"][os.path.basename(script_path)] = sha256_file(script_path)
    prov["evaluated_dev_item_ids"] = {
        b: prov["dataset_manifest"]["dev_item_ids"][b][: args.n_items]
        for b in ("arc_challenge", "mmlu_pro", "hellaswag", "winogrande")
    }
    print(f"Pre-run provenance collected (run_id={prov['run_id']})", flush=True)

    all_records = []
    for sz, bn, ins, mc_bs, mmlu_bs, wg_bs in selected_cfgs:
        all_records.extend(run_size(sz, bn, ins, mc_bs, mmlu_bs, wg_bs, args.n_items))

    art_dir = os.path.join(args.out_dir, "artifacts")
    os.makedirs(art_dir, exist_ok=True)
    out_path = os.path.join(art_dir, "dev_batch_sensitivity.json")
    payload = {
        "run_id": prov["run_id"],
        "provenance": prov,
        "n_items_per_bench": args.n_items,
        "selected_edit": SELECTED_NAME,
        "selected_alphas": list(SELECTED_ALPHAS),
        "records": all_records,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved DEV batch sensitivity report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
