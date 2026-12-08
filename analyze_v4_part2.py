"""
Pre-specified Statistical Analysis for v4_thinking Part 2 (Non-Saturated Reasoning:
Fresh MMLU-Pro 500 + GPQA Diamond 198) and Combined 5-Benchmark Synthesis (n=1,849/size, 29,584 gens).

Implements every analysis locked in `results/v4_thinking/PROTOCOL_PART2.md`:
  1. Exact item-ID pairing verification against `part2_manifest.json` (11,168 records).
  2. Per-(size, benchmark) paired `edit_gain_off`, `edit_gain_on`, and direct
     `mode_interaction = edit_gain_on - edit_gain_off`.
  3. 95% paired item-bootstrap CIs (10,000 resamples), Newcombe-Wilson Method 10 paired CIs,
     exact two-sided McNemar p-values, and two-sided paired sign-flip permutation p-values (50,000).
  4. Part 2 Primary 16-test Holm-Bonferroni correction family (8 `edit_gain_on` + 8 `mode_interaction`),
     leaving Part 1's original 24-test Holm family unaltered.
  5. Question-paired, benchmark-stratified scaling slopes (`pp / 10x`) for MMLU-Pro Fresh,
     GPQA Diamond, Part 2 composites, and Combined 5-Benchmark composites (equal-weight 1/5 each
     and item-weighted n=1,849/size).
  6. Failure-mode & efficiency decomposition: 32K cap-hit rate, unclosed `<think>` rate,
     missing-answer rate, repetition rate, token mean/median/p90/max + paired token delta,
     and conditional accuracy / additive contribution on jointly clean items.
  7. Aggregate-only domain breakdowns (GPQA Biology/Chemistry/Physics; MMLU-Pro STEM vs. Non-STEM)
     with zero benchmark question text written to any output.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from v4_scoring import apply_primary_scoring, completion_eligible, PRIMARY_SCORE_RULE, SCORING_VERSION

from analyze_v4_thinking import (
    BENCHMARKS as PART1_BENCHMARKS,
    BENCH_LABELS as PART1_LABELS,
    FROZEN_EDIT,
    PARAM_COUNTS,
    SIZES,
    exact_mcnemar_p,
    holm_bonferroni,
    load_paired_records as load_part1_records,
    newcombe_method10_ci,
    ols_slope,
    paired_bootstrap_ci,
    paired_sign_flip_p,
    summarize_condition_telemetry,
)

WSP_DIR = Path(__file__).resolve().parent
PART2_BENCHMARKS = ("mmlu_pro_v4", "gpqa_diamond")
PART2_LABELS = {
    "mmlu_pro_v4": "MMLU-Pro Fresh",
    "gpqa_diamond": "GPQA Diamond",
}
ALL5_BENCHMARKS = PART1_BENCHMARKS + PART2_BENCHMARKS
ALL5_LABELS = {**PART1_LABELS, **PART2_LABELS}
ALL5_NS = {
    "math500": 480,
    "ifeval": 521,
    "humaneval_plus": 150,
    "mmlu_pro_v4": 500,
    "gpqa_diamond": 198,
}
STEM_CATS = {"biology", "chemistry", "computer science", "engineering", "math", "physics", "health"}


def load_part2_records(results_dir: Path, manifest_path: Path) -> tuple[dict, dict]:
    manifest = json.loads(manifest_path.read_text())
    ordered_ids = {b: [str(x) for x in manifest["benchmarks"][b]["ordered_item_ids"]] for b in PART2_BENCHMARKS}
    data = {}
    provenance_meta = {}
    for sz in SIZES:
        s_path = results_dir / f"v4_final_{sz}.json"
        s_obj = json.loads(s_path.read_text())
        prov_inst = s_obj.get("provenance_instruct", s_obj["provenance"])
        provenance_meta[sz] = {
            "run_id": s_obj["run_id"],
            "protocol_sha256": s_obj["provenance"].get("protocol_sha256"),
            "gpu_name_instruct": prov_inst["effective_settings"].get("gpu_name"),
            "gpu_name_edited": s_obj["provenance"]["effective_settings"].get("gpu_name"),
            "vllm_version": s_obj["provenance"]["effective_settings"].get("vllm_version"),
            "torch_version": s_obj["provenance"]["effective_settings"].get("torch_version"),
            "base_fp": s_obj["provenance"]["checkpoints"]["base"]["checkpoint_fingerprint"],
            "inst_fp": s_obj["provenance"]["checkpoints"]["instruct"]["checkpoint_fingerprint"],
            "edit_meta": s_obj["provenance"].get("edit_meta"),
        }
        data[sz] = {}
        for ckpt in ("instruct", FROZEN_EDIT):
            for mode in ("off", "on"):
                cond_key = f"{ckpt}__think_{mode}__seed42"
                jp = results_dir / s_obj["conditions"][cond_key]["jsonl_path"]
                by_b = {b: {} for b in PART2_BENCHMARKS}
                with open(jp) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = apply_primary_scoring(json.loads(line))
                        if str(rec["item_id"]) in by_b[rec["benchmark"]]:
                            raise ValueError(f"Duplicate item in {jp}: {rec['benchmark']} {rec['item_id']}")
                        by_b[rec["benchmark"]][str(rec["item_id"])] = rec
                aligned = {}
                for b in PART2_BENCHMARKS:
                    ids = ordered_ids[b]
                    if set(by_b[b].keys()) != set(ids):
                        raise ValueError(f"Item mismatch for {sz} {cond_key} {b}")
                    aligned[b] = [by_b[b][iid] for iid in ids]
                data[sz][(ckpt, mode)] = aligned
    return data, provenance_meta


def _table(yi: np.ndarray, ye: np.ndarray) -> tuple[int, int, int, int]:
    a = int(np.sum((yi == 1) & (ye == 1)))
    b_eo = int(np.sum((yi == 0) & (ye == 1)))
    c_io = int(np.sum((yi == 1) & (ye == 0)))
    d = int(np.sum((yi == 0) & (ye == 0)))
    return a, b_eo, c_io, d


def _slope_summary(log_n: np.ndarray, vals_4: np.ndarray, boot_4: np.ndarray) -> dict:
    pt = ols_slope(log_n, vals_4)
    xc = log_n - log_n.mean()
    denom = float(np.dot(xc, xc))
    boot_slopes = ((boot_4 - boot_4.mean(axis=1, keepdims=True)) @ xc) / denom
    lo, hi = np.quantile(boot_slopes, [0.025, 0.975])
    p_two = float(2.0 * min(np.mean(boot_slopes <= 0.0), np.mean(boot_slopes >= 0.0)))
    return {
        "by_size_pp": {sz: round(float(v), 2) for sz, v in zip(SIZES, vals_4)},
        "slope_pp_per_10x": round(pt, 3),
        "boot_ci95_pp_per_10x": [round(float(lo), 3), round(float(hi), 3)],
        "p_boot_two_sided": round(min(1.0, p_two), 5),
    }


def _compute_domain_breakdowns(data_p2: dict, data_v4_dir: Path) -> dict | None:
    """Aggregate-only domain breakdowns (zero question text). Returns None if local pools absent."""
    mmlu_p = data_v4_dir / "mmlu_pro_v4_final_pool.json"
    gpqa_p = data_v4_dir / "gpqa_diamond_final_pool.json"
    if not (mmlu_p.exists() and gpqa_p.exists()):
        return None
    mmlu_meta = {str(it["id"]): it.get("category", "other") for it in json.loads(mmlu_p.read_text())}
    gpqa_meta = {str(it["id"]): it.get("high_level_domain", "Other") for it in json.loads(gpqa_p.read_text())}

    out = {"gpqa_by_domain": {}, "mmlu_pro_stem_split": {}}
    # GPQA by high_level_domain
    gpqa_domains = sorted(set(gpqa_meta.values()))
    for sz in SIZES:
        r_ioff = data_p2[sz][("instruct", "off")]["gpqa_diamond"]
        r_eoff = data_p2[sz][(FROZEN_EDIT, "off")]["gpqa_diamond"]
        r_ion = data_p2[sz][("instruct", "on")]["gpqa_diamond"]
        r_eon = data_p2[sz][(FROZEN_EDIT, "on")]["gpqa_diamond"]
        out["gpqa_by_domain"][sz] = {}
        for dom in gpqa_domains:
            idxs = [i for i, r in enumerate(r_ion) if gpqa_meta[str(r["item_id"])] == dom]
            n_d = len(idxs)
            acc_ioff = float(np.mean([r_ioff[i]["ok"] for i in idxs])) * 100.0
            acc_eoff = float(np.mean([r_eoff[i]["ok"] for i in idxs])) * 100.0
            acc_ion = float(np.mean([r_ion[i]["ok"] for i in idxs])) * 100.0
            acc_eon = float(np.mean([r_eon[i]["ok"] for i in idxs])) * 100.0
            cap_ion = sum(int(r_ion[i]["hit_cap"]) for i in idxs)
            cap_eon = sum(int(r_eon[i]["hit_cap"]) for i in idxs)
            out["gpqa_by_domain"][sz][dom] = {
                "n": n_d,
                "off_inst_pp": round(acc_ioff, 2),
                "off_edit_pp": round(acc_eoff, 2),
                "gain_off_pp": round(acc_eoff - acc_ioff, 2),
                "on_inst_pp": round(acc_ion, 2),
                "on_edit_pp": round(acc_eon, 2),
                "gain_on_pp": round(acc_eon - acc_ion, 2),
                "cap_on_inst": cap_ion,
                "cap_on_edit": cap_eon,
            }

    # MMLU-Pro STEM vs Non-STEM
    for sz in SIZES:
        r_ioff = data_p2[sz][("instruct", "off")]["mmlu_pro_v4"]
        r_eoff = data_p2[sz][(FROZEN_EDIT, "off")]["mmlu_pro_v4"]
        r_ion = data_p2[sz][("instruct", "on")]["mmlu_pro_v4"]
        r_eon = data_p2[sz][(FROZEN_EDIT, "on")]["mmlu_pro_v4"]
        out["mmlu_pro_stem_split"][sz] = {}
        for grp, pred in [("STEM", lambda c: c in STEM_CATS), ("Non-STEM", lambda c: c not in STEM_CATS)]:
            idxs = [i for i, r in enumerate(r_ion) if pred(mmlu_meta[str(r["item_id"])])]
            n_g = len(idxs)
            acc_ioff = float(np.mean([r_ioff[i]["ok"] for i in idxs])) * 100.0
            acc_eoff = float(np.mean([r_eoff[i]["ok"] for i in idxs])) * 100.0
            acc_ion = float(np.mean([r_ion[i]["ok"] for i in idxs])) * 100.0
            acc_eon = float(np.mean([r_eon[i]["ok"] for i in idxs])) * 100.0
            cap_ion = sum(int(r_ion[i]["hit_cap"]) for i in idxs)
            cap_eon = sum(int(r_eon[i]["hit_cap"]) for i in idxs)
            out["mmlu_pro_stem_split"][sz][grp] = {
                "n": n_g,
                "off_inst_pp": round(acc_ioff, 2),
                "off_edit_pp": round(acc_eoff, 2),
                "gain_off_pp": round(acc_eoff - acc_ioff, 2),
                "on_inst_pp": round(acc_ion, 2),
                "on_edit_pp": round(acc_eon, 2),
                "gain_on_pp": round(acc_eon - acc_ion, 2),
                "cap_on_inst": cap_ion,
                "cap_on_edit": cap_eon,
            }
    return out


def analyze_part2(
    part2_dir: Path,
    part2_manifest: Path,
    part1_dir: Path,
    part1_manifest: Path,
    data_v4_dir: Path,
    n_boot: int = 10000,
    n_perm: int = 50000,
) -> dict:
    data_p2, prov_p2 = load_part2_records(part2_dir, part2_manifest)
    data_p1, _ = load_part1_records(part1_dir, part1_manifest)

    cells = []
    primary_pvals = []
    primary_keys = []

    for sz in SIZES:
        for b in PART2_BENCHMARKS:
            r_inst_off = data_p2[sz][("instruct", "off")][b]
            r_edit_off = data_p2[sz][(FROZEN_EDIT, "off")][b]
            r_inst_on = data_p2[sz][("instruct", "on")][b]
            r_edit_on = data_p2[sz][(FROZEN_EDIT, "on")][b]
            n = len(r_inst_off)

            y_ioff = np.array([int(r["ok"]) for r in r_inst_off], dtype=int)
            y_eoff = np.array([int(r["ok"]) for r in r_edit_off], dtype=int)
            y_ion = np.array([int(r["ok"]) for r in r_inst_on], dtype=int)
            y_eon = np.array([int(r["ok"]) for r in r_edit_on], dtype=int)

            d_off = y_eoff - y_ioff
            d_on = y_eon - y_ion
            d_int = d_on - d_off

            t_off = _table(y_ioff, y_eoff)
            t_on = _table(y_ion, y_eon)

            nw_off = newcombe_method10_ci(*t_off)
            nw_on = newcombe_method10_ci(*t_on)
            boot_off = paired_bootstrap_ci(d_off, n_boot=n_boot, seed=20261221)
            boot_on = paired_bootstrap_ci(d_on, n_boot=n_boot, seed=20261222)
            boot_int = paired_bootstrap_ci(d_int, n_boot=n_boot, seed=20261223)

            p_off = exact_mcnemar_p(t_off[1], t_off[2])
            p_on = exact_mcnemar_p(t_on[1], t_on[2])
            p_int = paired_sign_flip_p(d_int, n_perm=n_perm, seed=20261224)

            tok_ion = np.array([r["n_tokens"] for r in r_inst_on], dtype=float)
            tok_eon = np.array([r["n_tokens"] for r in r_edit_on], dtype=float)
            tok_diff_on = tok_eon - tok_ion
            tok_diff_ci_on = paired_bootstrap_ci(tok_diff_on, n_boot=n_boot, seed=20261225)
            tok_pct_on = float((tok_eon.mean() - tok_ion.mean()) / max(tok_ion.mean(), 1e-6) * 100.0)

            clean_mask_on = np.array(
                [(not ri["hit_cap"]) and ri["thinking_closed"] and (not re_["hit_cap"]) and re_["thinking_closed"]
                 for ri, re_ in zip(r_inst_on, r_edit_on)],
                dtype=bool,
            )
            n_clean_on = int(clean_mask_on.sum())
            if n_clean_on > 0:
                clean_inst_on = float(y_ion[clean_mask_on].mean())
                clean_edit_on = float(y_eon[clean_mask_on].mean())
                clean_gain_on = clean_edit_on - clean_inst_on
                clean_ci_on = paired_bootstrap_ci((y_eon - y_ion)[clean_mask_on], n_boot=n_boot, seed=20261226)
            else:
                clean_inst_on = clean_edit_on = clean_gain_on = float("nan")
                clean_ci_on = (float("nan"), float("nan"))

            ri_ok_clean = np.array([(not r["hit_cap"]) and r["thinking_closed"] for r in r_inst_on], dtype=bool)
            re_ok_clean = np.array([(not r["hit_cap"]) and r["thinking_closed"] for r in r_edit_on], dtype=bool)
            contrib_both_clean = float(np.sum(d_on[ri_ok_clean & re_ok_clean]) / n)
            contrib_edit_rescued = float(np.sum(d_on[(~ri_ok_clean) & re_ok_clean]) / n)
            contrib_edit_broke = float(np.sum(d_on[ri_ok_clean & (~re_ok_clean)]) / n)
            contrib_both_bad = float(np.sum(d_on[(~ri_ok_clean) & (~re_ok_clean)]) / n)

            cell = {
                "size": sz,
                "benchmark": b,
                "n": n,
                "telemetry": {
                    "instruct_off": summarize_condition_telemetry(r_inst_off, b),
                    "edited_off": summarize_condition_telemetry(r_edit_off, b),
                    "instruct_on": summarize_condition_telemetry(r_inst_on, b),
                    "edited_on": summarize_condition_telemetry(r_edit_on, b),
                },
                "edit_gain_off": {
                    "diff_pp": round(float(d_off.mean() * 100.0), 2),
                    "boot_ci95_pp": [round(boot_off[0] * 100.0, 2), round(boot_off[1] * 100.0, 2)],
                    "newcombe_ci95_pp": [round(nw_off[0] * 100.0, 2), round(nw_off[1] * 100.0, 2)],
                    "p_mcnemar": p_off,
                    "discordant_edit_only": t_off[1],
                    "discordant_inst_only": t_off[2],
                },
                "edit_gain_on": {
                    "diff_pp": round(float(d_on.mean() * 100.0), 2),
                    "boot_ci95_pp": [round(boot_on[0] * 100.0, 2), round(boot_on[1] * 100.0, 2)],
                    "newcombe_ci95_pp": [round(nw_on[0] * 100.0, 2), round(nw_on[1] * 100.0, 2)],
                    "p_mcnemar": p_on,
                    "discordant_edit_only": t_on[1],
                    "discordant_inst_only": t_on[2],
                },
                "mode_interaction": {
                    "diff_pp": round(float(d_int.mean() * 100.0), 2),
                    "boot_ci95_pp": [round(boot_int[0] * 100.0, 2), round(boot_int[1] * 100.0, 2)],
                    "p_sign_flip": p_int,
                },
                "thinking_token_change_on": {
                    "mean_diff_tokens": round(float(tok_diff_on.mean()), 1),
                    "boot_ci95_tokens": [round(tok_diff_ci_on[0], 1), round(tok_diff_ci_on[1], 1)],
                    "pct_change": round(tok_pct_on, 2),
                },
                "thinking_on_decomposition": {
                    "n_jointly_clean": n_clean_on,
                    "jointly_clean_frac": round(n_clean_on / n, 4),
                    "cond_inst_acc_pp": round(clean_inst_on * 100.0, 2) if n_clean_on else None,
                    "cond_edit_acc_pp": round(clean_edit_on * 100.0, 2) if n_clean_on else None,
                    "cond_gain_pp": round(clean_gain_on * 100.0, 2) if n_clean_on else None,
                    "cond_boot_ci95_pp": [round(clean_ci_on[0] * 100.0, 2), round(clean_ci_on[1] * 100.0, 2)] if n_clean_on else None,
                    "contrib_pp_jointly_clean": round(contrib_both_clean * 100.0, 2),
                    "contrib_pp_rescued_from_cap_or_unclosed": round(contrib_edit_rescued * 100.0, 2),
                    "contrib_pp_newly_capped_or_unclosed": round(contrib_edit_broke * 100.0, 2),
                    "contrib_pp_both_bad": round(contrib_both_bad * 100.0, 2),
                },
            }
            cells.append(cell)
            primary_keys.append((len(cells) - 1, "edit_gain_on"))
            primary_pvals.append(p_on)
            primary_keys.append((len(cells) - 1, "mode_interaction"))
            primary_pvals.append(p_int)

    # Apply Holm-Bonferroni across the prespecified 16-test Part 2 primary family
    adj_p = holm_bonferroni(primary_pvals)
    for (cell_idx, field), pa in zip(primary_keys, adj_p):
        cells[cell_idx][field]["p_holm_16"] = pa
        cells[cell_idx][field]["sig_holm_05"] = bool(pa < 0.05)

    # Question-paired, benchmark-stratified scaling slopes across Part 2 AND Combined 5 benchmarks
    log_n = np.array([math.log10(PARAM_COUNTS[sz]) for sz in SIZES], dtype=float)
    rng = np.random.default_rng(20261227)

    # Combine Part 1 + Part 2 paired item-level difference arrays (4_sizes, n_b)
    diff_arrays = {contrast: {} for contrast in ("off", "on", "interaction")}
    for b in ALL5_BENCHMARKS:
        src = data_p1 if b in PART1_BENCHMARKS else data_p2
        arr_off, arr_on, arr_int = [], [], []
        for sz in SIZES:
            y_ioff = np.array([int(r["ok"]) for r in src[sz][("instruct", "off")][b]], dtype=float)
            y_eoff = np.array([int(r["ok"]) for r in src[sz][(FROZEN_EDIT, "off")][b]], dtype=float)
            y_ion = np.array([int(r["ok"]) for r in src[sz][("instruct", "on")][b]], dtype=float)
            y_eon = np.array([int(r["ok"]) for r in src[sz][(FROZEN_EDIT, "on")][b]], dtype=float)
            arr_off.append((y_eoff - y_ioff) * 100.0)
            arr_on.append((y_eon - y_ion) * 100.0)
            arr_int.append(((y_eon - y_ion) - (y_eoff - y_ioff)) * 100.0)
        diff_arrays["off"][b] = np.stack(arr_off, axis=0)
        diff_arrays["on"][b] = np.stack(arr_on, axis=0)
        diff_arrays["interaction"][b] = np.stack(arr_int, axis=0)

    boot_indices = {b: rng.integers(0, diff_arrays["off"][b].shape[1], size=(n_boot, diff_arrays["off"][b].shape[1])) for b in ALL5_BENCHMARKS}

    def _build_composites_and_slopes(b_list: tuple[str, ...]) -> tuple[dict, dict]:
        tot_n = float(sum(ALL5_NS[b] for b in b_list))
        w_eq = {b: 1.0 / len(b_list) for b in b_list}
        w_iw = {b: ALL5_NS[b] / tot_n for b in b_list}

        slopes = {}
        by_size = {sz: {} for sz in SIZES}
        for contrast in ("off", "on", "interaction"):
            per_b = {}
            pt_by_b = {}
            boot_by_b = {}
            for b in b_list:
                arr = diff_arrays[contrast][b]
                pt_4 = arr.mean(axis=1)
                idx = boot_indices[b]
                b_means = np.stack([arr[s][idx].mean(axis=1) for s in range(4)], axis=1)
                pt_by_b[b] = pt_4
                boot_by_b[b] = b_means
                per_b[b] = _slope_summary(log_n, pt_4, b_means)

            pt_eq = sum(w_eq[b] * pt_by_b[b] for b in b_list)
            boot_eq = sum(w_eq[b] * boot_by_b[b] for b in b_list)
            pt_iw = sum(w_iw[b] * pt_by_b[b] for b in b_list)
            boot_iw = sum(w_iw[b] * boot_by_b[b] for b in b_list)

            slopes[contrast] = {
                "per_benchmark": per_b,
                "composite_equal_benchmark_weight": _slope_summary(log_n, pt_eq, boot_eq),
                "composite_item_weighted": _slope_summary(log_n, pt_iw, boot_iw),
            }
            for s_idx, sz in enumerate(SIZES):
                by_size[sz][contrast] = {
                    "equal_weight_pp": round(float(pt_eq[s_idx]), 2),
                    "equal_weight_ci95_pp": [round(float(np.quantile(boot_eq[:, s_idx], 0.025)), 2), round(float(np.quantile(boot_eq[:, s_idx], 0.975)), 2)],
                    "item_weight_pp": round(float(pt_iw[s_idx]), 2),
                    "item_weight_ci95_pp": [round(float(np.quantile(boot_iw[:, s_idx], 0.025)), 2), round(float(np.quantile(boot_iw[:, s_idx], 0.975)), 2)],
                }
        return by_size, slopes

    part2_composites, part2_slopes = _build_composites_and_slopes(PART2_BENCHMARKS)
    all5_composites, all5_slopes = _build_composites_and_slopes(ALL5_BENCHMARKS)
    domain_breakdowns = _compute_domain_breakdowns(data_p2, data_v4_dir)

    return {
        "protocol_version": "v4_thinking Part 2 Extension (MMLU-Pro Fresh 500 + GPQA Diamond 198, 32K standard, vLLM BF16)",
        "primary_score_rule": PRIMARY_SCORE_RULE,
        "scoring_version": SCORING_VERSION,
        "frozen_edit": FROZEN_EDIT,
        "frozen_alphas": {"deltanet": 0.80, "full_attn": 1.10, "mlp": 0.75, "other_lm": 0.85},
        "part2_total_generations": 11168,
        "combined_5bench_total_generations": 29584,
        "n_bootstrap": n_boot,
        "n_permutations": n_perm,
        "provenance_by_size": prov_p2,
        "cells": cells,
        "part2_composites_by_size": part2_composites,
        "part2_scaling_slopes": part2_slopes,
        "combined_5bench_composites_by_size": all5_composites,
        "combined_5bench_scaling_slopes": all5_slopes,
        "domain_breakdowns": domain_breakdowns,
    }


def render_markdown(res: dict) -> str:
    p = res["provenance_by_size"]
    lines = [
        "# Part 2 — extension and combined five-benchmark results",
        "",
        "> **Corrected primary scores (December 7, 2026).** Capped or unclosed responses count as incorrect. All statistics below were recomputed from the unchanged generations. See [the correction record](PRESENTATION_REVIEW.md#scoring-correction) and [archived grader-score summaries](recorded_scores/README.md).",
        "",
        f"- **Protocol:** {res['protocol_version']} (`results/v4_thinking/PROTOCOL_PART2.md`, committed prior to extension inference at commit `2d3165d`)",
        f"- **Hardware / Software Stack:** `vLLM {p['0.8B']['vllm_version']}`, `PyTorch {p['0.8B']['torch_version']}`, native `bfloat16`, `--language-model-only`, `max_model_len=36864`, `max_tokens=32768`, `temp=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=42`. `0.8B` (both checkpoints) and `2B | instruct` ran on `NVIDIA H100 NVL`; `2B | tv_asym`, `4B` (both), and `9B` (both) ran on `NVIDIA A100-SXM4-80GB` under identical software versions and protocol binding hashes.",
        f"- **Frozen Edit (Zero DEV Search):** `{res['frozen_edit']}` (`DeltaNet=0.80`, `FullAttn=1.10`, `MLP=0.75`, `Other LM=0.85`; vision/MTP untouched)",
        "- **Extension pools (`698` items/size × `4` sizes × `4` conditions = `11,168` generations):** `500` Fresh MMLU-Pro (`0` overlap with all `1,684` prior MMLU-Pro items, proportional across all 14 disciplines) + `198` GPQA Diamond (full benchmark, deterministic option shuffle `seed=20261206`). Combined with the first batch (`1,151` items/size, `18,416` gens): **`1,849` items/size = `29,584` total generations** across 5 benchmarks.",
        "",
        "---",
        "",
        "## 1. Extension Primary 2×2 Results & 16-Test Holm-Bonferroni Family",
        "",
        "Primary extension family (`16` tests, family-wise `α = 0.05`; the first batch’s 24-test family remains unaltered): all `8` `(size × benchmark)` tests of `edit_gain_on` (exact two-sided McNemar) and all `8` tests of `mode_interaction = edit_gain_on - edit_gain_off` (paired sign-flip permutation, `50,000` resamples). `95%` CIs are nominal, not multiplicity-adjusted, paired item-bootstrap (`10,000` resamples); `*` marks `p_holm < 0.05`.",
        "",
        "| Size | Benchmark (`n`) | `off`: Inst → Edit | `gain_off` [95% CI] | `on`: Inst → Edit | **`gain_on` [95% CI]** (`p_raw` / `p_holm`) | **`interaction (on - off)` [95% CI]** (`p_raw` / `p_holm`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in res["cells"]:
        t = c["telemetry"]
        goff = c["edit_gain_off"]
        gon = c["edit_gain_on"]
        mi = c["mode_interaction"]
        s_on = "*" if gon["sig_holm_05"] else ""
        s_int = "*" if mi["sig_holm_05"] else ""
        lines.append(
            f"| **{c['size']}** | {PART2_LABELS[c['benchmark']]} (`{c['n']}`) "
            f"| `{t['instruct_off']['acc']*100:.1f}% → {t['edited_off']['acc']*100:.1f}%` "
            f"| `{goff['diff_pp']:+.2f}` `[{goff['boot_ci95_pp'][0]:+.2f}, {goff['boot_ci95_pp'][1]:+.2f}]` "
            f"| `{t['instruct_on']['acc']*100:.1f}% → {t['edited_on']['acc']*100:.1f}%` "
            f"| **`{gon['diff_pp']:+.2f}{s_on}`** `[{gon['boot_ci95_pp'][0]:+.2f}, {gon['boot_ci95_pp'][1]:+.2f}]` (`{gon['p_mcnemar']:.3g}` / `{gon['p_holm_16']:.3g}`) "
            f"| **`{mi['diff_pp']:+.2f}{s_int}`** `[{mi['boot_ci95_pp'][0]:+.2f}, {mi['boot_ci95_pp'][1]:+.2f}]` (`{mi['p_sign_flip']:.3g}` / `{mi['p_holm_16']:.3g}`) |"
        )

    lines += [
        "",
        "### Extension (two benchmarks) and full Part 2 (five benchmarks) averages",
        "",
        "| Size | Extension Eq-Wt `gain_on` (`MMLU+GPQA`) | **Combined 5-Bench Eq-Wt `gain_off`** | **Combined 5-Bench Eq-Wt `gain_on`** | **Combined 5-Bench Eq-Wt `interaction`** | Combined 5-Bench Item-Wt `gain_on` (`n=1,849`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sz in SIZES:
        c2 = res["part2_composites_by_size"][sz]
        c5 = res["combined_5bench_composites_by_size"][sz]
        lines.append(
            f"| **{sz}** "
            f"| `{c2['on']['equal_weight_pp']:+.2f} pp` `[{c2['on']['equal_weight_ci95_pp'][0]:+.2f}, {c2['on']['equal_weight_ci95_pp'][1]:+.2f}]` "
            f"| `{c5['off']['equal_weight_pp']:+.2f} pp` `[{c5['off']['equal_weight_ci95_pp'][0]:+.2f}, {c5['off']['equal_weight_ci95_pp'][1]:+.2f}]` "
            f"| **`{c5['on']['equal_weight_pp']:+.2f} pp`** `[{c5['on']['equal_weight_ci95_pp'][0]:+.2f}, {c5['on']['equal_weight_ci95_pp'][1]:+.2f}]` "
            f"| **`{c5['interaction']['equal_weight_pp']:+.2f} pp`** `[{c5['interaction']['equal_weight_ci95_pp'][0]:+.2f}, {c5['interaction']['equal_weight_ci95_pp'][1]:+.2f}]` "
            f"| `{c5['on']['item_weight_pp']:+.2f} pp` `[{c5['on']['item_weight_ci95_pp'][0]:+.2f}, {c5['on']['item_weight_ci95_pp'][1]:+.2f}]` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Scaling Slopes (`pp / 10×` Parameters, Question-Paired Benchmark-Stratified Bootstrap)",
        "",
        "| Target | `thinking=off` Slope `[95% CI]` | `thinking=on` Slope `[95% CI]` | `mode_interaction` Slope `[95% CI]` |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for b in PART2_BENCHMARKS:
        s_off = res["part2_scaling_slopes"]["off"]["per_benchmark"][b]
        s_on = res["part2_scaling_slopes"]["on"]["per_benchmark"][b]
        s_in = res["part2_scaling_slopes"]["interaction"]["per_benchmark"][b]
        lines.append(
            f"| **{PART2_LABELS[b]}** "
            f"| `{s_off['slope_pp_per_10x']:+.2f}` `[{s_off['boot_ci95_pp_per_10x'][0]:+.2f}, {s_off['boot_ci95_pp_per_10x'][1]:+.2f}]` "
            f"| `{s_on['slope_pp_per_10x']:+.2f}` `[{s_on['boot_ci95_pp_per_10x'][0]:+.2f}, {s_on['boot_ci95_pp_per_10x'][1]:+.2f}]` "
            f"| `{s_in['slope_pp_per_10x']:+.2f}` `[{s_in['boot_ci95_pp_per_10x'][0]:+.2f}, {s_in['boot_ci95_pp_per_10x'][1]:+.2f}]` |"
        )
    for label, src, key in [
        ("Extension Equal-Weight Composite (`MMLU+GPQA`)", res["part2_scaling_slopes"], "composite_equal_benchmark_weight"),
        ("**Combined 5-Benchmark Equal-Weight (`1/5` each)**", res["combined_5bench_scaling_slopes"], "composite_equal_benchmark_weight"),
        ("Combined 5-Benchmark Item-Weighted (`n=1,849`)", res["combined_5bench_scaling_slopes"], "composite_item_weighted"),
    ]:
        s_off = src["off"][key]
        s_on = src["on"][key]
        s_in = src["interaction"][key]
        lines.append(
            f"| {label} "
            f"| `{s_off['slope_pp_per_10x']:+.2f}` `[{s_off['boot_ci95_pp_per_10x'][0]:+.2f}, {s_off['boot_ci95_pp_per_10x'][1]:+.2f}]` "
            f"| `{s_on['slope_pp_per_10x']:+.2f}` `[{s_on['boot_ci95_pp_per_10x'][0]:+.2f}, {s_on['boot_ci95_pp_per_10x'][1]:+.2f}]` "
            f"| `{s_in['slope_pp_per_10x']:+.2f}` `[{s_in['boot_ci95_pp_per_10x'][0]:+.2f}, {s_in['boot_ci95_pp_per_10x'][1]:+.2f}]` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Descriptive completion and output-length breakdown (`thinking=on`)",
        "",
        "Separates total `gain_on` into: (a) items where **both** models terminated cleanly (`thinking_closed=True` and `hit_cap=False`), vs. (b) items rescued from or pushed into 32K cap / unclosed-thinking failures. The fourth contribution covers items incomplete in both conditions. All four sum to the primary-score gain (up to rounding). Total output tokens include the entire generated response; these outcome-defined groups do not establish a causal mechanism.",
        "",
        "| Size | Benchmark | 32K Cutoffs (Inst → Edit) | Unclosed `<think>` | Rep Flags | Mean Total Output Tokens (Inst → Edit, `%Δ`) | Jointly Clean `n` | Cond. Acc on Clean (Inst → Edit, `Δ`) | Contrib: Both Clean / Newly Clean / Newly Incomplete / Both Incomplete |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in res["cells"]:
        ti = c["telemetry"]["instruct_on"]
        te = c["telemetry"]["edited_on"]
        tc = c["thinking_token_change_on"]
        dc = c["thinking_on_decomposition"]
        cond_str = (
            f"`{dc['cond_inst_acc_pp']:.1f}% → {dc['cond_edit_acc_pp']:.1f}%` (`{dc['cond_gain_pp']:+.2f} pp`)"
            if dc["n_jointly_clean"] else "`n/a`"
        )
        lines.append(
            f"| **{c['size']}** | {PART2_LABELS[c['benchmark']]} "
            f"| `{ti['hit_cap_count']} → {te['hit_cap_count']}` "
            f"| `{ti['thinking_unclosed_count']} → {te['thinking_unclosed_count']}` "
            f"| `{ti['repetition_count']} → {te['repetition_count']}` "
            f"| `{ti['mean_tokens']:.0f} → {te['mean_tokens']:.0f}` (`{tc['pct_change']:+.1f}%`) "
            f"| `{dc['n_jointly_clean']}/{c['n']}` "
            f"| {cond_str} "
            f"| `{dc['contrib_pp_jointly_clean']:+.2f} / {dc['contrib_pp_rescued_from_cap_or_unclosed']:+.2f} / {dc['contrib_pp_newly_capped_or_unclosed']:+.2f} / {dc['contrib_pp_both_bad']:+.2f} pp` |"
        )

    if res.get("domain_breakdowns"):
        db = res["domain_breakdowns"]
        lines += [
            "",
            "---",
            "",
            "## 4. Exploratory Domain Breakdowns (`thinking=on`, Aggregate Counts Only)",
            "",
            "### GPQA Diamond by Science Domain (`Biology: 19`, `Chemistry: 93`, `Physics: 86`)",
            "",
            "| Size | Biology (`n=19`, Inst → Edit, `Δ`) | Chemistry (`n=93`, Inst → Edit, `Δ`) | Physics (`n=86`, Inst → Edit, `Δ`) |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for sz in SIZES:
            row = db["gpqa_by_domain"][sz]
            cols = []
            for dom in ("Biology", "Chemistry", "Physics"):
                d = row[dom]
                cols.append(f"`{d['on_inst_pp']:.1f}% → {d['on_edit_pp']:.1f}%` (`{d['gain_on_pp']:+.1f} pp`, cap `{d['cap_on_inst']}→{d['cap_on_edit']}`)")
            lines.append(f"| **{sz}** | " + " | ".join(cols) + " |")

        n_stem = db["mmlu_pro_stem_split"]["0.8B"]["STEM"]["n"]
        n_nonstem = db["mmlu_pro_stem_split"]["0.8B"]["Non-STEM"]["n"]
        lines += [
            "",
            f"### MMLU-Pro Fresh: STEM (`n={n_stem}`) vs. Non-STEM (`n={n_nonstem}`)",
            "",
            "| Size | STEM (`thinking=on`, Inst → Edit, `Δ`) | Non-STEM (`thinking=on`, Inst → Edit, `Δ`) |",
            "| :--- | :---: | :---: |",
        ]
        for sz in SIZES:
            row = db["mmlu_pro_stem_split"][sz]
            s = row["STEM"]
            ns = row["Non-STEM"]
            lines.append(
                f"| **{sz}** "
                f"| `{s['on_inst_pp']:.1f}% → {s['on_edit_pp']:.1f}%` (`{s['gain_on_pp']:+.1f} pp`, cap `{s['cap_on_inst']}→{s['cap_on_edit']}`) "
                f"| `{ns['on_inst_pp']:.1f}% → {ns['on_edit_pp']:.1f}%` (`{ns['gain_on_pp']:+.1f} pp`, cap `{ns['cap_on_inst']}→{ns['cap_on_edit']}`) |"
            )

    lines += [
        '',
        '---',
        '',
        '## 5. What the extension adds',
        '',
        'This extension and the earlier math/IFEval/coding batch together form **Part 2** of the study. Historical file names retain “PART2” for the extension; Part 1 in the README means the earlier completion study culminating in v3.',
        '',
        '1. **The five-benchmark average favors the edit more with thinking on.** Equal-weight thinking-on gains are +7.41, +6.48, +1.38 and +1.80 pp across 0.8B, 2B, 4B and 9B. The 4B interval includes zero. At 9B the equal-weight interval is barely above zero, while the item-weighted interval includes zero. These secondary intervals are nominal and do not establish a gain at every size.',
        '2. **Three extension gains pass Holm correction.** MMLU-Pro gains at 0.8B and 2B (both +6.20 pp) and GPQA at 2B (+11.62 pp) survive the 16-test correction. The 0.8B MMLU-Pro result crosses the threshold after the scoring correction (adjusted p = 0.0301). No extension mode-interaction test survives correction.',
        '3. **Larger-model results are mixed.** Thinking-on MMLU-Pro differences are −0.80/−1.80 pp at 4B/9B; GPQA differences are +1.52/+4.55 pp. These point estimates do not identify a general change in factual knowledge or establish which weight group caused it.',
        '4. **Token-limit hits remain relevant beyond math.** At 9B on GPQA, cap hits fall from 49 to 33 of 198 and total generated tokens fall by 13.6% on average. A cap hit is not necessarily a repetition loop. The decomposition describes where score differences occur, rather than proving a causal mechanism.',
        '5. **The overall trend declines, but not at every step.** The five-benchmark thinking-on slope is −6.24 pp per tenfold increase in parameters, with a nominal interval of [−8.77, −3.68]. The 9B point estimate exceeds 4B. MMLU-Pro adds evidence beyond high-scoring MATH, but does not remove all ceiling effects or isolate parameter count as a cause.',
        '',
        'An edit benefit within thinking-on mode is not evidence that enabling thinking is better than leaving it off. For example, 9B edited GPQA thinking-on accuracy (70.71%) remains below unedited thinking-off accuracy (78.28%).',
        '',
        'The extension protocol was written after inspecting the first batch; its separate correction family and combined analysis should be read in that sequence. All intervals condition on one sampling seed. Hardware is recorded above for reproducibility; the question pairing and evaluation settings are shared.',
        '',
        'All statistics above were recomputed with the first batch’s cap/closure rule applied uniformly to the extension, whose protocol labels grading settings identical. This removes credit from 10 extension outputs, in addition to 23 first-batch outputs. The [review](PRESENTATION_REVIEW.md) records that interpretation of the abbreviated extension specification. Historical grader-score JSON is archived separately; raw generations and locked protocols remain unchanged.',
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part2-dir", default=str(WSP_DIR / "results" / "v4_thinking" / "part2_a100"))
    ap.add_argument("--part2-manifest", default=str(WSP_DIR / "results" / "v4_thinking" / "part2_manifest.json"))
    ap.add_argument("--part1-dir", default=str(WSP_DIR / "results" / "v4_thinking" / "option_a_h100"))
    ap.add_argument("--part1-manifest", default=str(WSP_DIR / "results" / "v4_thinking" / "option_a_manifest.json"))
    ap.add_argument("--data-v4-dir", default=str(WSP_DIR / "data_v4"))
    ap.add_argument("--out-json", default=str(WSP_DIR / "results" / "v4_thinking" / "V4_PART2_SUMMARY.json"))
    ap.add_argument("--out-md", default=str(WSP_DIR / "results" / "v4_thinking" / "V4_PART2_SUMMARY.md"))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=50000)
    args = ap.parse_args()

    res = analyze_part2(
        part2_dir=Path(args.part2_dir),
        part2_manifest=Path(args.part2_manifest),
        part1_dir=Path(args.part1_dir),
        part1_manifest=Path(args.part1_manifest),
        data_v4_dir=Path(args.data_v4_dir),
        n_boot=args.n_boot,
        n_perm=args.n_perm,
    )
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    md = render_markdown(res)
    Path(args.out_md).write_text(md)
    print(f"Wrote {args.out_json} and {args.out_md}", flush=True)
    print("\n" + md)


if __name__ == "__main__":
    main()
