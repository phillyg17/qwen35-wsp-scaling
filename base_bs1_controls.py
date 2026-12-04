"""
Option 3: Harmonized Exact bs=1 Base Controls across Qwen3.5 (0.8B, 2B, 4B, 9B).

Evaluates frozen unedited Qwen3.5-{size}-Base at exact bs=1 across all 5 standard
TEST benchmarks (ARC-C [1,172], MMLU-Pro [700], HellaSwag [600], WinoGrande [1,000],
GSM8K [100] = 3,572 items) + WikiText-2 (100 chunks = 51,100 scored tokens).

Preserves all existing v2_uniform and bs1_sensitivity files untouched and writes
enriched artifacts to `<results_dir>/bs1_base_controls/`. Strictly verifies exact
Base checkpoint SHA256, dataset SHA256s, and ordered 3,572-item manifests against
`v2_uniform` before producing the apples-to-apples 3-way bs=1 comparison
(Base vs Instruct vs tv_asym_fa1.10_mlp0.75_dn0.80) and alignment-tax recovery metrics.
"""
import argparse, gc, json, os, time
from pathlib import Path
import numpy as np

from provenance import collect_run_provenance, sha256_file
from stats import compare_binary_flags, compare_chunk_nlls
from summarize_scaling import _resolve_unique_bench_keys, holm_bonferroni, ols_log_slope

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(WSP_DIR, "models")
V2_DIR = os.path.join(WSP_DIR, "results", "v2_uniform")

BASE_MODELS = {
    "0.8B": "Qwen3.5-0.8B-Base",
    "2B":   "Qwen3.5-2B-Base",
    "4B":   "Qwen3.5-4B-Base",
    "9B":   "Qwen3.5-9B-Base",
}
BENCH_ORDER = ("arc_challenge", "mmlu_pro", "hellaswag", "winogrande", "gsm8k")


def _round_scores(scores: list[list[float]], ndigits: int = 6) -> list[list[float]]:
    return [[round(float(x), ndigits) for x in row] for row in scores]


def _verify_against_v2(size_label: str, results_dir: str, cur_prov: dict) -> dict:
    tv_fp = os.path.join(results_dir, f"task_vector_{size_label}.json")
    bs1_fp = os.path.join(results_dir, "bs1_sensitivity", f"test_bs1_{size_label}.json")
    if not os.path.exists(tv_fp) or not os.path.exists(bs1_fp):
        raise FileNotFoundError(f"Missing v2_uniform or bs1_sensitivity artifact for {size_label}")

    with open(tv_fp) as f:
        tv = json.load(f)
    with open(bs1_fp) as f:
        bs1 = json.load(f)

    cur_base_ckpt = cur_prov["checkpoints"]["base"]
    for label, obj in (("v2_uniform", tv), ("bs1_sensitivity", bs1)):
        ref_ckpt = obj["provenance"]["checkpoints"]["base"]
        if cur_base_ckpt["checkpoint_fingerprint"] != ref_ckpt["checkpoint_fingerprint"]:
            raise ValueError(f"{size_label}: Base checkpoint fingerprint mismatch vs {label}")
        if cur_base_ckpt["weight_shards"] != ref_ckpt["weight_shards"]:
            raise ValueError(f"{size_label}: Base weight shard SHA256 mismatch vs {label}")
        ref_dm = obj["provenance"]["dataset_manifest"]
        if cur_prov["dataset_manifest"]["dataset_files_sha256"] != ref_dm["dataset_files_sha256"]:
            raise ValueError(f"{size_label}: dataset_files_sha256 mismatch vs {label}")
        if cur_prov["dataset_manifest"]["test_item_ids"] != ref_dm["test_item_ids"]:
            raise ValueError(f"{size_label}: ordered test_item_ids mismatch vs {label}")

    return {
        "v2_run_id": tv["run_id"],
        "bs1_run_id": bs1["run_id"],
        "base_checkpoint_verified_exact": True,
        "dataset_hashes_verified_exact": True,
        "ordered_test_items_verified_exact": True,
    }


def run_base_size(size_label: str, results_dir: str, out_dir: str) -> dict:
    import mlx.core as mx
    from mlx_lm.utils import load_model, load_tokenizer
    from mlx_eval import eval_gsm8k, eval_mc, eval_mmlu_pro, eval_wikitext2, eval_winogrande

    base_dir = os.path.join(MODELS_DIR, BASE_MODELS[size_label])
    script_path = os.path.abspath(__file__)

    print(f"\n======================================================================", flush=True)
    print(f"  HARMONIZED EXACT bs=1 BASE CONTROL: Qwen3.5-{size_label}-Base", flush=True)
    print(f"======================================================================", flush=True)

    prov = collect_run_provenance(
        runner_name="base_bs1_controls",
        model_dirs={"base": base_dir},
        effective_settings={
            "size": size_label,
            "mc_bs": 1,
            "mmlu_bs": 1,
            "wg_bs": 1,
            "gsm8k_test": 100,
            "gsm8k_max_tokens": 220,
            "wt2_test_chunks": 100,
            "wt2_chunk_len": 512,
        },
        include_dataset_manifest=True,
    )
    prov["code_sha256"][os.path.basename(script_path)] = sha256_file(script_path)
    verification = _verify_against_v2(size_label, results_dir, prov)
    print(f"Verified exact Base checkpoint & 3,572-item TEST manifest (bs1_run_id={verification['bs1_run_id']})", flush=True)

    t0 = time.time()
    model, _ = load_model(Path(base_dir), strict=False)
    tokenizer = load_tokenizer(Path(base_dir))

    arc = eval_mc(model, tokenizer, "arc_challenge", split="test", seq_batch_size=1, limit=None)
    print(f"  arc_challenge bs=1: {arc['acc_norm']*100:.2f}% ({arc['correct_norm']}/{arc['n']}) [{arc['time']:.1f}s]", flush=True)

    mmlu = eval_mmlu_pro(model, tokenizer, split="test", batch_size=1, limit=None)
    print(f"  mmlu_pro      bs=1: {mmlu['acc']*100:.2f}% ({mmlu['correct']}/{mmlu['n']}) [{mmlu['time']:.1f}s]", flush=True)

    hs = eval_mc(model, tokenizer, "hellaswag", split="test", seq_batch_size=1, limit=None)
    print(f"  hellaswag     bs=1: {hs['acc_norm']*100:.2f}% ({hs['correct_norm']}/{hs['n']}) [{hs['time']:.1f}s]", flush=True)

    wg = eval_winogrande(model, tokenizer, split="test", seq_batch_size=1, limit=None)
    print(f"  winogrande    bs=1: {wg['acc']*100:.2f}% ({wg['correct']}/{wg['n']}) [{wg['time']:.1f}s]", flush=True)

    gsm = eval_gsm8k(model, tokenizer, split="test", limit=100, max_tokens=220)
    print(f"  gsm8k         n=100: {gsm['acc']*100:.2f}% ({gsm['correct']}/{gsm['n']}) [{gsm['time']:.1f}s]", flush=True)

    wt2 = eval_wikitext2(model, tokenizer, split="test", chunk_len=512, num_chunks=100)
    print(f"  wikitext2     100ch: PPL={wt2['ppl']:.4f} (NLL={wt2['nll']:.5f}) [{wt2['time']:.1f}s]", flush=True)

    del model
    gc.collect()
    mx.clear_cache()

    base_flags_by_bench = {
        "arc_challenge": [int(x) for x in arc["flags_norm"]],
        "mmlu_pro": [int(x) for x in mmlu["flags"]],
        "hellaswag": [int(x) for x in hs["flags_norm"]],
        "winogrande": [int(x) for x in wg["flags"]],
        "gsm8k": [int(x) for x in gsm["flags"]],
    }
    all_flags = [x for b in BENCH_ORDER for x in base_flags_by_bench[b]]
    micro_acc = sum(all_flags) / len(all_flags)
    macro_acc = float(np.mean([sum(base_flags_by_bench[b]) / len(base_flags_by_bench[b]) for b in BENCH_ORDER]))

    # Compare against bs1_sensitivity Instruct and tv_asym
    bs1_fp = os.path.join(results_dir, "bs1_sensitivity", f"test_bs1_{size_label}.json")
    raw_fp = os.path.join(results_dir, "artifacts", f"task_vector_{size_label}_raw.json")
    with open(bs1_fp) as f:
        bs1 = json.load(f)
    with open(raw_fp) as f:
        raw = json.load(f)

    inst_flags_all = bs1["base_flags_bs1"]
    edit_flags_all = bs1["edited_flags_bs1"]
    inst_wt2_nlls = raw["base_wt2_chunk_nlls"]
    edit_wt2_nlls = raw["edited_wt2_chunk_nlls"]

    inst_vs_base_agg = compare_binary_flags(all_flags, inst_flags_all)
    edit_vs_base_agg = compare_binary_flags(all_flags, edit_flags_all)
    edit_vs_inst_agg = bs1["bs1_test_comparison"]["aggregate_all"]
    wt2_inst_vs_base = compare_chunk_nlls(wt2["chunk_nlls"], inst_wt2_nlls)
    wt2_edit_vs_base = compare_chunk_nlls(wt2["chunk_nlls"], edit_wt2_nlls)

    # Exact per-benchmark 3-way breakdown
    ids = prov["dataset_manifest"]["test_item_ids"]
    off = 0
    by_bench_3way = {}
    for b in BENCH_ORDER:
        n = len(ids[b])
        bf = all_flags[off : off + n]
        inf = inst_flags_all[off : off + n]
        ef = edit_flags_all[off : off + n]
        off += n
        by_bench_3way[b] = {
            "n": n,
            "base_acc": round(sum(bf) / n, 5),
            "inst_acc": round(sum(inf) / n, 5),
            "edit_acc": round(sum(ef) / n, 5),
            "inst_minus_base": compare_binary_flags(bf, inf),
            "edit_minus_base": compare_binary_flags(bf, ef),
            "edit_minus_inst": compare_binary_flags(inf, ef),
        }

    # Alignment tax recovery fraction (when Inst < Base on completion acc)
    acc_tax = inst_vs_base_agg["delta_acc"]  # negative = alignment tax
    acc_rec = edit_vs_inst_agg["delta_acc"]
    tax_rec_pct = round((-acc_rec / acc_tax) * 100.0, 2) if acc_tax < -1e-6 else None
    ppl_tax = wt2_inst_vs_base["delta_ppl"]  # positive = PPL tax
    ppl_rec = bs1["bs1_test_comparison"]["wikitext2"]["delta_ppl"]
    ppl_rec_pct = round((-ppl_rec / ppl_tax) * 100.0, 2) if ppl_tax > 1e-6 else None

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"base_bs1_{size_label}.json")
    payload = {
        "run_id": prov["run_id"],
        "size": size_label,
        "provenance": prov,
        "verification": verification,
        "total_time": round(time.time() - t0, 2),
        "base_summary": {
            "n": len(all_flags),
            "correct": sum(all_flags),
            "micro_acc": round(micro_acc, 5),
            "macro_acc": round(macro_acc, 5),
            "wikitext2": {k: v for k, v in wt2.items() if k != "chunk_nlls"},
        },
        "three_way_bs1": {
            "inst_vs_base_agg": inst_vs_base_agg,
            "edit_vs_base_agg": edit_vs_base_agg,
            "edit_vs_inst_agg": edit_vs_inst_agg,
            "wt2_inst_vs_base": wt2_inst_vs_base,
            "wt2_edit_vs_base": wt2_edit_vs_base,
            "wt2_edit_vs_inst": bs1["bs1_test_comparison"]["wikitext2"],
            "acc_tax_recovered_pct": tax_rec_pct,
            "ppl_tax_recovered_pct": ppl_rec_pct,
            "by_benchmark": by_bench_3way,
        },
        "base_flags_all": all_flags,
        "base_wt2_chunk_nlls": wt2["chunk_nlls"],
        "detailed_paths": {
            "arc_challenge": {
                "n": arc["n"], "correct": arc["correct_norm"], "acc": round(arc["acc_norm"], 6),
                "preds": [int(x) for x in arc["preds_norm"]],
                "flags": [int(x) for x in arc["flags_norm"]],
                "item_margins": [round(float(x), 6) for x in arc["item_margins"]],
                "option_scores": _round_scores(arc["option_scores_norm"]),
            },
            "mmlu_pro": {
                "n": mmlu["n"], "correct": mmlu["correct"], "acc": round(mmlu["acc"], 6),
                "preds": [int(x) for x in mmlu["preds"]],
                "flags": [int(x) for x in mmlu["flags"]],
                "item_margins": [round(float(x), 6) for x in mmlu["item_margins"]],
                "option_scores": _round_scores(mmlu["option_scores"]),
            },
            "hellaswag": {
                "n": hs["n"], "correct": hs["correct_norm"], "acc": round(hs["acc_norm"], 6),
                "preds": [int(x) for x in hs["preds_norm"]],
                "flags": [int(x) for x in hs["flags_norm"]],
                "item_margins": [round(float(x), 6) for x in hs["item_margins"]],
                "option_scores": _round_scores(hs["option_scores_norm"]),
            },
            "winogrande": {
                "n": wg["n"], "correct": wg["correct"], "acc": round(wg["acc"], 6),
                "preds": [int(x) for x in wg["preds"]],
                "flags": [int(x) for x in wg["flags"]],
                "item_margins": [round(float(x), 6) for x in wg["item_margins"]],
                "option_scores": _round_scores(wg["option_scores"]),
            },
            "gsm8k": {
                "n": gsm["n"], "correct": gsm["correct"], "acc": round(gsm["acc"], 6),
                "flags": [int(x) for x in gsm["flags"]],
                "details": gsm.get("details", []),
            },
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(
        f"  [DONE {size_label} Base bs=1] Base={micro_acc*100:.2f}% | Inst={inst_vs_base_agg['new_acc']*100:.2f}% (tax={acc_tax*100:+.2f}%) | "
        f"tv_asym={edit_vs_base_agg['new_acc']*100:.2f}% (rec={acc_rec*100:+.2f}%, {tax_rec_pct}% of tax) | "
        f"WT2 Base={wt2['ppl']:.2f} -> Inst={wt2_inst_vs_base['new_ppl']:.2f} (+{ppl_tax:.2f}) -> Edit={wt2_edit_vs_base['new_ppl']:.2f} ({ppl_rec_pct}% of tax)",
        flush=True,
    )
    print(f"  Saved -> {out_path}", flush=True)
    return payload


def build_three_way_summary(results_dir: str, out_dir: str, sizes: list[str]) -> dict:
    rows = []
    for sz in sizes:
        fp = os.path.join(out_dir, f"base_bs1_{sz}.json")
        with open(fp) as f:
            d = json.load(f)
        rows.append((float(sz.upper().replace("B", "")), sz, d))
    rows.sort(key=lambda x: x[0])

    summary = {
        "sizes": [sz for _, sz, _ in rows],
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "per_size": [
            {
                "size": sz,
                "base_run_id": d["run_id"],
                "bs1_run_id": d["verification"]["bs1_run_id"],
                "base_acc": d["base_summary"]["micro_acc"],
                "inst_acc": d["three_way_bs1"]["inst_vs_base_agg"]["new_acc"],
                "edit_acc": d["three_way_bs1"]["edit_vs_base_agg"]["new_acc"],
                "inst_minus_base_pp": round(d["three_way_bs1"]["inst_vs_base_agg"]["delta_acc"] * 100.0, 3),
                "inst_minus_base_p": d["three_way_bs1"]["inst_vs_base_agg"]["mcnemar_p"],
                "edit_minus_inst_pp": round(d["three_way_bs1"]["edit_vs_inst_agg"]["delta_acc"] * 100.0, 3),
                "edit_minus_inst_p": d["three_way_bs1"]["edit_vs_inst_agg"]["mcnemar_p"],
                "edit_minus_base_pp": round(d["three_way_bs1"]["edit_vs_base_agg"]["delta_acc"] * 100.0, 3),
                "edit_minus_base_p": d["three_way_bs1"]["edit_vs_base_agg"]["mcnemar_p"],
                "acc_tax_recovered_pct": d["three_way_bs1"]["acc_tax_recovered_pct"],
                "wt2_base_ppl": d["three_way_bs1"]["wt2_inst_vs_base"]["base_ppl"],
                "wt2_inst_ppl": d["three_way_bs1"]["wt2_inst_vs_base"]["new_ppl"],
                "wt2_edit_ppl": d["three_way_bs1"]["wt2_edit_vs_base"]["new_ppl"],
                "ppl_tax_recovered_pct": d["three_way_bs1"]["ppl_tax_recovered_pct"],
            }
            for _, sz, d in rows
        ],
    }
    sum_path = os.path.join(out_dir, "base_bs1_three_way_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved 3-way bs=1 summary -> {sum_path}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["0.8B", "2B", "4B", "9B"])
    ap.add_argument("--results-dir", default=V2_DIR)
    ap.add_argument("--out-dir", default=os.path.join(V2_DIR, "bs1_base_controls"))
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if not args.summarize_only:
        for sz in args.sizes:
            run_base_size(sz, args.results_dir, args.out_dir)

    if len(args.sizes) >= 2 and all(os.path.exists(os.path.join(args.out_dir, f"base_bs1_{sz}.json")) for sz in args.sizes):
        build_three_way_summary(args.results_dir, args.out_dir, args.sizes)


if __name__ == "__main__":
    main()
