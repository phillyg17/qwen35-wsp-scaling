"""
Resume Family 5 (Task-Vector 9B) directly at the untouched TEST stage for the
DEV-selected winner `tv_asym_fa1.10_mlp0.75_dn0.80` (all 11 DEV trials already completed).
"""
import gc, json, os, shutil, tempfile
from pathlib import Path
import mlx.core as mx
from mlx_lm.utils import load_model, load_tokenizer

from benchmarks import ensure_all_benchmarks
from interventions import (
    save_weight_chunks, compute_diff_from_chunks, apply_task_vector_scaling_chunked,
)
from run_study import eval_test_full, summarize_test_vs_base, RESULTS_DIR

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(WSP_DIR, "models", "Qwen3.5-9B-Base")
INST_DIR = os.path.join(WSP_DIR, "models", "Qwen3.5-9B")

# Exact DEV sweep already completed and logged before temporary pause
DEV_BASE_LOGGED = {"macro_acc": 0.66548, "wikitext2": {"ppl": 7.643}}
DEV_GRID_LOGGED = [
    {"name": "tv_global_0.85",               "alphas": [0.85, 0.85, 0.85, 0.85], "macro_acc": 0.66905, "d_macro":  0.00357, "wt2_ppl":  6.819, "d_ppl": -0.824},
    {"name": "tv_global_1.15",               "alphas": [1.15, 1.15, 1.15, 1.15], "macro_acc": 0.66548, "d_macro":  0.00000, "wt2_ppl": 10.388, "d_ppl":  2.745},
    {"name": "tv_global_1.30",               "alphas": [1.30, 1.30, 1.30, 1.30], "macro_acc": 0.65357, "d_macro": -0.01190, "wt2_ppl": 17.922, "d_ppl": 10.279},
    {"name": "tv_deltanet_1.25",             "alphas": [1.25, 1.00, 1.00, 1.00], "macro_acc": 0.66756, "d_macro":  0.00208, "wt2_ppl":  8.907, "d_ppl":  1.264},
    {"name": "tv_deltanet_0.75",             "alphas": [0.75, 1.00, 1.00, 1.00], "macro_acc": 0.66726, "d_macro":  0.00179, "wt2_ppl":  7.042, "d_ppl": -0.601},
    {"name": "tv_fullattn_1.25",             "alphas": [1.00, 1.25, 1.00, 1.00], "macro_acc": 0.66548, "d_macro":  0.00000, "wt2_ppl":  7.894, "d_ppl":  0.252},
    {"name": "tv_fullattn_0.75",             "alphas": [1.00, 0.75, 1.00, 1.00], "macro_acc": 0.66756, "d_macro":  0.00208, "wt2_ppl":  7.402, "d_ppl": -0.240},
    {"name": "tv_mlp_1.25",                  "alphas": [1.00, 1.00, 1.25, 1.00], "macro_acc": 0.66369, "d_macro": -0.00179, "wt2_ppl":  9.834, "d_ppl":  2.191},
    {"name": "tv_mlp_0.75",                  "alphas": [1.00, 1.00, 0.75, 1.00], "macro_acc": 0.66726, "d_macro":  0.00179, "wt2_ppl":  6.868, "d_ppl": -0.775},
    {"name": "tv_asym_fa1.0_rest0.80",       "alphas": [0.80, 1.00, 0.80, 0.80], "macro_acc": 0.67083, "d_macro":  0.00536, "wt2_ppl":  6.762, "d_ppl": -0.881},
    {"name": "tv_asym_fa1.10_mlp0.75_dn0.80","alphas": [0.80, 1.10, 0.75, 0.85], "macro_acc": 0.67500, "d_macro":  0.00952, "wt2_ppl":  6.734, "d_ppl": -0.909},
]
SELECTED = DEV_GRID_LOGGED[-1]


def main():
    ensure_all_benchmarks()
    tmp_dir = tempfile.mkdtemp(prefix="wsp_tv_9B_resume_")
    try:
        print("Saving 9B-Base chunks for low-RAM Task-Vector streaming...", flush=True)
        base_model, _ = load_model(Path(BASE_DIR), strict=False)
        n_chunks = save_weight_chunks(base_model, tmp_dir, "base", n_chunks=6)
        del base_model
        gc.collect()
        mx.clear_cache()

        print("Loading 9B-Instruct and saving chunks...", flush=True)
        inst_model, _ = load_model(Path(INST_DIR), strict=False)
        save_weight_chunks(inst_model, tmp_dir, "inst", n_chunks=n_chunks)
        diff_stats = compute_diff_from_chunks(tmp_dir, n_chunks)
        tokenizer = load_tokenizer(Path(INST_DIR))
        print(f"Base->Instruct relative ||dW||/||W|| by module: {diff_stats['by_module']}", flush=True)

        print("Running untouched TEST BASELINE (9B-Instruct, alpha=1.0)...", flush=True)
        base_test = eval_test_full(inst_model, tokenizer, gsm8k_limit=100, test_mc_bs=16, test_mmlu_bs=8)
        print(f"[TEST BASE] micro={base_test['micro_acc']*100:.2f}% ({base_test['total_correct']}/{base_test['total_n']}) | WT2={base_test['wikitext2']['ppl']:.4f}", flush=True)

        a_lin, a_fa, a_mlp, a_oth = SELECTED["alphas"]
        print(f"Applying DEV-selected {SELECTED['name']} ({SELECTED['alphas']}) and running untouched TEST...", flush=True)
        apply_task_vector_scaling_chunked(inst_model, tmp_dir, n_chunks, a_lin, a_fa, a_mlp, a_oth)
        tv_test = eval_test_full(inst_model, tokenizer, gsm8k_limit=100, test_mc_bs=16, test_mmlu_bs=8)

        comp = summarize_test_vs_base(base_test, tv_test)
        agg = comp["aggregate_all"]
        wt = comp["wikitext2"]
        print(f"[TEST TASK_VECTOR] {SELECTED['name']:28s} | agg={agg['new_acc']*100:5.2f}% ({agg['delta_acc']*100:+5.2f}%, ERR={agg['err']*100:+5.2f}%, p={agg['mcnemar_p']:.4f}, 95%CI=[{agg['ci95_lo']*100:+.2f},{agg['ci95_hi']*100:+.2f}]) | WT2={wt['new_ppl']:.4f} ({wt['delta_ppl']:+.4f}, z={wt['paired_z']:+.2f})", flush=True)

        out_path = os.path.join(RESULTS_DIR, "task_vector_9B.json")
        with open(out_path, "w") as f:
            json.dump({
                "size": "9B",
                "diff_stats": diff_stats,
                "dev_baseline": DEV_BASE_LOGGED,
                "dev_grid": DEV_GRID_LOGGED,
                "selected": SELECTED,
                "test_comparison": comp,
            }, f, indent=2)
        print(f"Saved task-vector report -> {out_path}", flush=True)
    finally:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
