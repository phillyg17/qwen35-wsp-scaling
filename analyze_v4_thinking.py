"""
Pre-specified Statistical Analysis for v4_thinking (Option A, 1,151 items x 4 sizes x 4 conditions).

Implements every analysis locked in `results/v4_thinking/PROTOCOL.md` (v2.0):
  1. Exact item-ID pairing verification against `option_a_manifest.json` (18,416 records).
  2. Per-(size, benchmark) paired `edit_gain_off`, `edit_gain_on`, and direct
     `mode_interaction = edit_gain_on - edit_gain_off`.
  3. 95% paired item-bootstrap CIs (10,000 resamples), Newcombe-Wilson paired CIs,
     exact two-sided McNemar p-values, and two-sided paired sign-flip permutation p-values.
  4. Primary 24-test Holm-Bonferroni correction family (12 `edit_gain_on` + 12 `mode_interaction`).
  5. Official IFEval non-inferiority check against prespecified `-4.0 pp` margin
     (plus secondary loose prompt / strict & loose instruction metrics) and
     HumanEval+ base-only vs base+plus metrics.
  6. Separate question-paired, benchmark-stratified scaling slopes (`pp / 10x`) for
     `thinking=off`, `thinking=on`, and `mode_interaction` (per-benchmark,
     equal-benchmark-weight composite, and item-weighted composite).
  7. Failure-mode & efficiency decomposition: 32K cap-hit rate, unclosed `<think>` rate,
     missing-answer rate, repetition rate, token mean/median/p90/max + paired token delta,
     runtime, and conditional accuracy on jointly non-capped items.
"""
import argparse, json, math, os
from pathlib import Path
import numpy as np
from v4_scoring import apply_primary_scoring, completion_eligible, PRIMARY_SCORE_RULE, SCORING_VERSION

WSP_DIR = Path(__file__).resolve().parent
SIZES = ("0.8B", "2B", "4B", "9B")
PARAM_COUNTS = {"0.8B": 0.8e9, "2B": 2.0e9, "4B": 4.0e9, "9B": 9.0e9}
BENCHMARKS = ("math500", "ifeval", "humaneval_plus")
BENCH_LABELS = {
    "math500": "MATH-500",
    "ifeval": "Official IFEval",
    "humaneval_plus": "HumanEval+",
}
FROZEN_EDIT = "tv_asym_fa1.10_mlp0.75_dn0.80"
IFEVAL_NI_MARGIN_PP = -4.0


def newcombe_paired_ci(b_edit_only: int, c_inst_only: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Paired Newcombe-Wilson 95% CI for p_edit - p_inst (in proportion units)."""
    # Tango / Newcombe paired score approximation via discordant Wilson bounds
    # Standard exact-midpoint / Wald-Wilson hybrid matching stats.py in this repo
    diff = (b_edit_only - c_inst_only) / n
    # Use Wilson intervals for marginal proportions with correlation correction (Newcombe Method 10)
    # Wait: compute exact marginal counts when full 2x2 table is passed in helper below.
    se = math.sqrt(max((b_edit_only + c_inst_only) - ((b_edit_only - c_inst_only) ** 2) / n, 0.0)) / n
    return diff - z * se, diff + z * se


def newcombe_method10_ci(a_both: int, b_edit_only: int, c_inst_only: int, d_neither: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Newcombe (1998) Method 10 paired Wilson score interval for p_edit - p_inst."""
    n = a_both + b_edit_only + c_inst_only + d_neither
    if n == 0:
        return 0.0, 0.0
    p1 = (a_both + b_edit_only) / n
    p2 = (a_both + c_inst_only) / n

    def _wilson(k):
        p = k / n
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
        return max(0.0, center - half), min(1.0, center + half)

    l1, u1 = _wilson(a_both + b_edit_only)
    l2, u2 = _wilson(a_both + c_inst_only)

    # Phi correlation coefficient with continuity correction per Newcombe (1998) Eq. 10
    denom_phi = math.sqrt(
        (a_both + b_edit_only) * (c_inst_only + d_neither) * (a_both + c_inst_only) * (b_edit_only + d_neither)
    )
    if denom_phi == 0.0:
        phi = 0.0
    else:
        num = a_both * d_neither - b_edit_only * c_inst_only
        if num > 0:
            num = max(num - n / 2.0, 0.0)
        phi = num / denom_phi

    delta_lo = math.sqrt(max((p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0.0))
    delta_hi = math.sqrt(max((u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0.0))
    diff = p1 - p2
    return max(-1.0, diff - delta_lo), min(1.0, diff + delta_hi)


def exact_mcnemar_p(b_edit_only: int, c_inst_only: int) -> float:
    disc = b_edit_only + c_inst_only
    if disc == 0:
        return 1.0
    # Exact two-sided binomial tail at p=1/2; integer arithmetic avoids
    # an otherwise unnecessary SciPy dependency for saved-result analysis.
    tail = sum(math.comb(disc, k) for k in range(min(b_edit_only, c_inst_only) + 1))
    return min(1.0, (2 * tail) / (2 ** disc))


def paired_sign_flip_p(diffs: np.ndarray, n_perm: int = 50000, seed: int = 20261206) -> float:
    """Two-sided paired sign-flip permutation p-value (exact conditional test on paired differences)."""
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 1.0
    obs = abs(float(np.sum(nz)))
    rng = np.random.default_rng(seed)
    # Vectorized in blocks to keep memory low
    ge = 0
    block = 10000
    done = 0
    while done < n_perm:
        m = min(block, n_perm - done)
        signs = rng.choice((-1, 1), size=(m, len(nz)))
        sums = np.abs(signs @ nz)
        ge += int(np.sum(sums >= obs - 1e-12))
        done += m
    return float((ge + 1) / (n_perm + 1))


def paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 20261206) -> tuple[float, float]:
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    return float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))


def load_paired_records(results_dir: Path, manifest_path: Path) -> tuple[dict, dict]:
    manifest = json.loads(manifest_path.read_text())
    ordered_ids = {b: [str(x) for x in manifest["benchmarks"][b]["ordered_item_ids"]] for b in BENCHMARKS}
    data = {}
    provenance_meta = {}
    for sz in SIZES:
        s_path = results_dir / f"v4_final_{sz}.json"
        s_obj = json.loads(s_path.read_text())
        provenance_meta[sz] = {
            "run_id": s_obj["run_id"],
            "protocol_sha256": s_obj["provenance"].get("protocol_sha256"),
            "gpu_name": s_obj["provenance"]["effective_settings"].get("gpu_name"),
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
                by_b = {b: {} for b in BENCHMARKS}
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
                for b in BENCHMARKS:
                    ids = ordered_ids[b]
                    if set(by_b[b].keys()) != set(ids):
                        raise ValueError(f"Item mismatch for {sz} {cond_key} {b}")
                    aligned[b] = [by_b[b][iid] for iid in ids]
                data[sz][(ckpt, mode)] = aligned
    return data, provenance_meta


def summarize_condition_telemetry(recs: list[dict], bench: str) -> dict:
    recs = [apply_primary_scoring(r) for r in recs]
    n = len(recs)
    toks = np.array([r["n_tokens"] for r in recs], dtype=float)
    ok = np.array([int(r["ok"]) for r in recs], dtype=int)
    caps = np.array([int(r["hit_cap"]) for r in recs], dtype=int)
    unclosed = np.array([int(not r["thinking_closed"]) for r in recs], dtype=int)
    missing = np.array([int(not r["has_final_answer"]) for r in recs], dtype=int)
    rep = np.array([int(r["repetition_flag"]) for r in recs], dtype=int)
    tot_s = float(sum(r["elapsed_s"] for r in recs))
    out = {
        "n": n,
        "correct": int(ok.sum()),
        "grader_correct": sum(r["grader_ok"] for r in recs),
        "recorded_correct": sum(r["recorded_ok"] for r in recs),
        "primary_score_overrides": sum(r["grader_ok"] != r["primary_ok"] for r in recs),
        "acc": float(ok.mean()),
        "hit_cap_count": int(caps.sum()),
        "hit_cap_rate": float(caps.mean()),
        "thinking_unclosed_count": int(unclosed.sum()),
        "thinking_unclosed_rate": float(unclosed.mean()),
        "missing_answer_count": int(missing.sum()),
        "missing_answer_rate": float(missing.mean()),
        "repetition_count": int(rep.sum()),
        "repetition_rate": float(rep.mean()),
        "mean_tokens": float(toks.mean()),
        "median_tokens": float(np.median(toks)),
        "p90_tokens": float(np.quantile(toks, 0.90)),
        "max_tokens": int(toks.max()),
        "total_elapsed_s": round(tot_s, 2),
        "tokens_per_sec": round(float(toks.sum()) / max(tot_s, 1e-6), 1),
    }
    if bench == "ifeval":
        loose_p = [int(r["grader_result"].get("loose_prompt_acc", 0)) * completion_eligible(r) for r in recs]
        s_list = [bool(x) and completion_eligible(r) for r in recs for x in r["grader_result"].get("strict_instruction_list", [])]
        l_list = [bool(x) and completion_eligible(r) for r in recs for x in r["grader_result"].get("loose_instruction_list", [])]
        out["ifeval_loose_prompt_acc"] = float(np.mean(loose_p))
        out["ifeval_strict_inst_acc"] = float(sum(s_list) / max(len(s_list), 1))
        out["ifeval_loose_inst_acc"] = float(sum(l_list) / max(len(l_list), 1))
    elif bench == "humaneval_plus":
        base_ok = [int(r["grader_result"].get("base_pass", 0)) * completion_eligible(r) for r in recs]
        out["humaneval_base_acc"] = float(np.mean(base_ok))
    return out


def analyze(results_dir: Path, manifest_path: Path, n_boot: int = 10000, n_perm: int = 50000) -> dict:
    data, prov_meta = load_paired_records(results_dir, manifest_path)
    cells = []
    primary_pvals = []
    primary_keys = []

    for sz in SIZES:
        for b in BENCHMARKS:
            r_inst_off = data[sz][("instruct", "off")][b]
            r_edit_off = data[sz][(FROZEN_EDIT, "off")][b]
            r_inst_on = data[sz][("instruct", "on")][b]
            r_edit_on = data[sz][(FROZEN_EDIT, "on")][b]
            n = len(r_inst_off)

            y_ioff = np.array([int(r["ok"]) for r in r_inst_off], dtype=int)
            y_eoff = np.array([int(r["ok"]) for r in r_edit_off], dtype=int)
            y_ion = np.array([int(r["ok"]) for r in r_inst_on], dtype=int)
            y_eon = np.array([int(r["ok"]) for r in r_edit_on], dtype=int)

            d_off = y_eoff - y_ioff
            d_on = y_eon - y_ion
            d_int = d_on - d_off

            # 2x2 contingency tables for off and on
            def _table(yi, ye):
                a = int(np.sum((yi == 1) & (ye == 1)))
                b_eo = int(np.sum((yi == 0) & (ye == 1)))
                c_io = int(np.sum((yi == 1) & (ye == 0)))
                d = int(np.sum((yi == 0) & (ye == 0)))
                return a, b_eo, c_io, d

            t_off = _table(y_ioff, y_eoff)
            t_on = _table(y_ion, y_eon)

            nw_off = newcombe_method10_ci(*t_off)
            nw_on = newcombe_method10_ci(*t_on)
            boot_off = paired_bootstrap_ci(d_off, n_boot=n_boot, seed=20261206)
            boot_on = paired_bootstrap_ci(d_on, n_boot=n_boot, seed=20261207)
            boot_int = paired_bootstrap_ci(d_int, n_boot=n_boot, seed=20261208)

            p_off = exact_mcnemar_p(t_off[1], t_off[2])
            p_on = exact_mcnemar_p(t_on[1], t_on[2])
            p_int = paired_sign_flip_p(d_int, n_perm=n_perm, seed=20261209)

            # Token delta (paired)
            tok_ion = np.array([r["n_tokens"] for r in r_inst_on], dtype=float)
            tok_eon = np.array([r["n_tokens"] for r in r_edit_on], dtype=float)
            tok_diff_on = tok_eon - tok_ion
            tok_diff_ci_on = paired_bootstrap_ci(tok_diff_on, n_boot=n_boot, seed=20261210)
            tok_pct_on = float((tok_eon.mean() - tok_ion.mean()) / max(tok_ion.mean(), 1e-6) * 100.0)

            # Conditional accuracy on jointly clean (non-capped & closed) items in thinking=on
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
                clean_ci_on = paired_bootstrap_ci((y_eon - y_ion)[clean_mask_on], n_boot=n_boot, seed=20261211)
            else:
                clean_inst_on = clean_edit_on = clean_gain_on = float("nan")
                clean_ci_on = (float("nan"), float("nan"))

            # Decomposition of total gain_on into (a) termination/cap-status flips vs (b) jointly clean accuracy shift
            # Every item belongs to one of 4 cap-closure quadrants (both_clean, only_edit_clean, only_inst_clean, both_bad)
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
            if b == "ifeval":
                cell["ifeval_non_inferiority"] = {
                    "margin_pp": IFEVAL_NI_MARGIN_PP,
                    "off_boot_lower_pp": cell["edit_gain_off"]["boot_ci95_pp"][0],
                    "off_newcombe_lower_pp": cell["edit_gain_off"]["newcombe_ci95_pp"][0],
                    "off_ni_established": bool(
                        cell["edit_gain_off"]["boot_ci95_pp"][0] > IFEVAL_NI_MARGIN_PP
                        and cell["edit_gain_off"]["newcombe_ci95_pp"][0] > IFEVAL_NI_MARGIN_PP
                    ),
                    "on_boot_lower_pp": cell["edit_gain_on"]["boot_ci95_pp"][0],
                    "on_newcombe_lower_pp": cell["edit_gain_on"]["newcombe_ci95_pp"][0],
                    "on_ni_established": bool(
                        cell["edit_gain_on"]["boot_ci95_pp"][0] > IFEVAL_NI_MARGIN_PP
                        and cell["edit_gain_on"]["newcombe_ci95_pp"][0] > IFEVAL_NI_MARGIN_PP
                    ),
                }
            cells.append(cell)
            primary_keys.append((len(cells) - 1, "edit_gain_on"))
            primary_pvals.append(p_on)
            primary_keys.append((len(cells) - 1, "mode_interaction"))
            primary_pvals.append(p_int)

    # Apply Holm-Bonferroni across the prespecified 24-test primary family
    adj_p = holm_bonferroni(primary_pvals)
    for (cell_idx, field), pa in zip(primary_keys, adj_p):
        cells[cell_idx][field]["p_holm_24"] = pa
        cells[cell_idx][field]["sig_holm_05"] = bool(pa < 0.05)

    # Question-paired, benchmark-stratified scaling slopes (pp per 10x params)
    # Resample item indices within each benchmark identically across all 4 sizes, both checkpoints, both modes
    log_n = np.array([math.log10(PARAM_COUNTS[sz]) for sz in SIZES], dtype=float)
    rng = np.random.default_rng(20261212)

    # Pre-extract arrays shape (4_sizes, n_bench) for each benchmark and contrast
    diff_arrays = {contrast: {} for contrast in ("off", "on", "interaction")}
    for b in BENCHMARKS:
        arr_off, arr_on, arr_int = [], [], []
        for sz in SIZES:
            y_ioff = np.array([int(r["ok"]) for r in data[sz][("instruct", "off")][b]], dtype=float)
            y_eoff = np.array([int(r["ok"]) for r in data[sz][(FROZEN_EDIT, "off")][b]], dtype=float)
            y_ion = np.array([int(r["ok"]) for r in data[sz][("instruct", "on")][b]], dtype=float)
            y_eon = np.array([int(r["ok"]) for r in data[sz][(FROZEN_EDIT, "on")][b]], dtype=float)
            arr_off.append((y_eoff - y_ioff) * 100.0)
            arr_on.append((y_eon - y_ion) * 100.0)
            arr_int.append(((y_eon - y_ion) - (y_eoff - y_ioff)) * 100.0)
        diff_arrays["off"][b] = np.stack(arr_off, axis=0)   # (4, n_b)
        diff_arrays["on"][b] = np.stack(arr_on, axis=0)
        diff_arrays["interaction"][b] = np.stack(arr_int, axis=0)

    # Draw shared benchmark-stratified bootstrap indices
    boot_indices = {b: rng.integers(0, diff_arrays["off"][b].shape[1], size=(n_boot, diff_arrays["off"][b].shape[1])) for b in BENCHMARKS}

    def _slope_summary(vals_4: np.ndarray, boot_4: np.ndarray) -> dict:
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

    scaling_slopes = {}
    weights_item = {b: diff_arrays["off"][b].shape[1] / 1151.0 for b in BENCHMARKS}
    weights_eq = {b: 1.0 / 3.0 for b in BENCHMARKS}

    for contrast in ("off", "on", "interaction"):
        per_b = {}
        boot_means_by_b = {}
        pt_means_by_b = {}
        for b in BENCHMARKS:
            arr = diff_arrays[contrast][b]  # (4, n_b)
            pt_4 = arr.mean(axis=1)
            # (n_boot, 4)
            idx = boot_indices[b]
            b_means = np.stack([arr[s][idx].mean(axis=1) for s in range(4)], axis=1)
            pt_means_by_b[b] = pt_4
            boot_means_by_b[b] = b_means
            per_b[b] = _slope_summary(pt_4, b_means)

        # Equal-benchmark-weight composite (primary composite per PROTOCOL.md)
        pt_eq = sum(weights_eq[b] * pt_means_by_b[b] for b in BENCHMARKS)
        boot_eq = sum(weights_eq[b] * boot_means_by_b[b] for b in BENCHMARKS)
        # Item-weighted composite (sensitivity per PROTOCOL.md)
        pt_iw = sum(weights_item[b] * pt_means_by_b[b] for b in BENCHMARKS)
        boot_iw = sum(weights_item[b] * boot_means_by_b[b] for b in BENCHMARKS)

        scaling_slopes[contrast] = {
            "per_benchmark": per_b,
            "composite_equal_benchmark_weight": _slope_summary(pt_eq, boot_eq),
            "composite_item_weighted": _slope_summary(pt_iw, boot_iw),
        }

    # Equal-weight & item-weight composite paired gains per size (for summary tables)
    composites_by_size = {}
    for s_idx, sz in enumerate(SIZES):
        composites_by_size[sz] = {}
        for contrast in ("off", "on", "interaction"):
            idx_m, idx_i, idx_h = boot_indices["math500"], boot_indices["ifeval"], boot_indices["humaneval_plus"]
            bm_m = diff_arrays[contrast]["math500"][s_idx][idx_m].mean(axis=1)
            bm_i = diff_arrays[contrast]["ifeval"][s_idx][idx_i].mean(axis=1)
            bm_h = diff_arrays[contrast]["humaneval_plus"][s_idx][idx_h].mean(axis=1)
            b_eq = (bm_m + bm_i + bm_h) / 3.0
            b_iw = (480 * bm_m + 521 * bm_i + 150 * bm_h) / 1151.0
            pt_eq = float((diff_arrays[contrast]["math500"][s_idx].mean() + diff_arrays[contrast]["ifeval"][s_idx].mean() + diff_arrays[contrast]["humaneval_plus"][s_idx].mean()) / 3.0)
            pt_iw = float((480 * diff_arrays[contrast]["math500"][s_idx].mean() + 521 * diff_arrays[contrast]["ifeval"][s_idx].mean() + 150 * diff_arrays[contrast]["humaneval_plus"][s_idx].mean()) / 1151.0)
            composites_by_size[sz][contrast] = {
                "equal_weight_pp": round(pt_eq, 2),
                "equal_weight_ci95_pp": [round(float(np.quantile(b_eq, 0.025)), 2), round(float(np.quantile(b_eq, 0.975)), 2)],
                "item_weight_pp": round(pt_iw, 2),
                "item_weight_ci95_pp": [round(float(np.quantile(b_iw, 0.025)), 2), round(float(np.quantile(b_iw, 0.975)), 2)],
            }

    batch_parity_path = results_dir / "h100_vllm_batch_parity_0.8B.json"
    batch_parity = json.loads(batch_parity_path.read_text()) if batch_parity_path.exists() else None

    return {
        "protocol_version": "v2.0 (Option A full pools, 32K standard budget, vLLM BF16)",
        "primary_score_rule": PRIMARY_SCORE_RULE,
        "scoring_version": SCORING_VERSION,
        "frozen_edit": FROZEN_EDIT,
        "frozen_alphas": {"deltanet": 0.80, "full_attn": 1.10, "mlp": 0.75, "other_lm": 0.85},
        "total_generations": 18416,
        "n_bootstrap": n_boot,
        "n_permutations": n_perm,
        "ifeval_non_inferiority_margin_pp": IFEVAL_NI_MARGIN_PP,
        "batch_parity_check": batch_parity,
        "provenance_by_size": prov_meta,
        "cells": cells,
        "composites_by_size": composites_by_size,
        "scaling_slopes": scaling_slopes,
    }


def render_markdown(res: dict) -> str:
    lines = [
        "# Part 2 — first batch: math, instruction following and coding",
        "",
        "> **Corrected primary scores (December 7, 2026).** Capped or unclosed responses count as incorrect. All statistics below were recomputed from the unchanged generations. See [the correction record](PRESENTATION_REVIEW.md#scoring-correction) and [archived grader-score summaries](recorded_scores/README.md).",
        "",
        f"- **Protocol:** {res['protocol_version']} (`results/v4_thinking/PROTOCOL.md`, committed prior to Option A inference at commit `9017111`)",
        f"- **Hardware / Backend:** `{res['provenance_by_size']['0.8B']['gpu_name']}`, `vLLM {res['provenance_by_size']['0.8B']['vllm_version']}`, `PyTorch {res['provenance_by_size']['0.8B']['torch_version']}`, native `bfloat16`, `--language-model-only`, `max_model_len=36864`, `max_tokens=32768`, `temp=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=42`",
        f"- **Frozen Edit (Zero DEV Search):** `{res['frozen_edit']}` (`DeltaNet=0.80`, `FullAttn=1.10`, `MLP=0.75`, `Other LM=0.85`; vision/MTP untouched)",
        "- **Benchmarks (100% of disjoint Option A final pools = `1,151` items/size × `4` sizes × `4` conditions = `18,416` generations):** `480` MATH-500 (`math-verify 0.9.0`), `521` Official Google IFEval (strict prompt-level primary), `150` EvalPlus HumanEval+ (`base+plus` Pass@1)",
        "",
        "---",
        "",
        "## 1. Primary 2×2 Results & 24-Test Holm-Bonferroni Family",
        "",
        "Primary family (`24` tests, family-wise `α = 0.05`): all `12` `(size × benchmark)` tests of `edit_gain_on` (exact McNemar) and all `12` tests of `mode_interaction = edit_gain_on - edit_gain_off` (paired sign-flip permutation, `50,000` resamples). `95%` CIs are nominal, not multiplicity-adjusted, paired item-bootstrap (`10,000` resamples); `*` marks `p_holm < 0.05`.",
        "",
        "| Size | Benchmark (`n`) | `off`: Inst → Edit | `gain_off` [95% CI] | `on`: Inst → Edit | **`gain_on` [95% CI]** (`p_holm`) | **`interaction (on - off)` [95% CI]** (`p_holm`) |",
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
            f"| **{c['size']}** | {BENCH_LABELS[c['benchmark']]} (`{c['n']}`) "
            f"| `{t['instruct_off']['acc']*100:.1f}% → {t['edited_off']['acc']*100:.1f}%` "
            f"| `{goff['diff_pp']:+.2f}` `[{goff['boot_ci95_pp'][0]:+.2f}, {goff['boot_ci95_pp'][1]:+.2f}]` "
            f"| `{t['instruct_on']['acc']*100:.1f}% → {t['edited_on']['acc']*100:.1f}%` "
            f"| **`{gon['diff_pp']:+.2f}{s_on}`** `[{gon['boot_ci95_pp'][0]:+.2f}, {gon['boot_ci95_pp'][1]:+.2f}]` (`{gon['p_holm_24']:.4g}`) "
            f"| **`{mi['diff_pp']:+.2f}{s_int}`** `[{mi['boot_ci95_pp'][0]:+.2f}, {mi['boot_ci95_pp'][1]:+.2f}]` (`{mi['p_holm_24']:.4g}`) |"
        )

    lines += [
        "",
        "### Equal-Benchmark-Weight (`1/3` each) & Item-Weighted Composite Gains",
        "",
        "| Size | Composite `gain_off` (Eq-Wt) | Composite `gain_on` (Eq-Wt) | Composite `interaction` (Eq-Wt) | Composite `gain_on` (Item-Wt) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for sz in SIZES:
        co = res["composites_by_size"][sz]
        lines.append(
            f"| **{sz}** "
            f"| `{co['off']['equal_weight_pp']:+.2f} pp` `[{co['off']['equal_weight_ci95_pp'][0]:+.2f}, {co['off']['equal_weight_ci95_pp'][1]:+.2f}]` "
            f"| **`{co['on']['equal_weight_pp']:+.2f} pp`** `[{co['on']['equal_weight_ci95_pp'][0]:+.2f}, {co['on']['equal_weight_ci95_pp'][1]:+.2f}]` "
            f"| **`{co['interaction']['equal_weight_pp']:+.2f} pp`** `[{co['interaction']['equal_weight_ci95_pp'][0]:+.2f}, {co['interaction']['equal_weight_ci95_pp'][1]:+.2f}]` "
            f"| `{co['on']['item_weight_pp']:+.2f} pp` `[{co['on']['item_weight_ci95_pp'][0]:+.2f}, {co['on']['item_weight_ci95_pp'][1]:+.2f}]` |"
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
    for b in BENCHMARKS:
        s_off = res["scaling_slopes"]["off"]["per_benchmark"][b]
        s_on = res["scaling_slopes"]["on"]["per_benchmark"][b]
        s_in = res["scaling_slopes"]["interaction"]["per_benchmark"][b]
        lines.append(
            f"| **{BENCH_LABELS[b]}** "
            f"| `{s_off['slope_pp_per_10x']:+.2f}` `[{s_off['boot_ci95_pp_per_10x'][0]:+.2f}, {s_off['boot_ci95_pp_per_10x'][1]:+.2f}]` "
            f"| `{s_on['slope_pp_per_10x']:+.2f}` `[{s_on['boot_ci95_pp_per_10x'][0]:+.2f}, {s_on['boot_ci95_pp_per_10x'][1]:+.2f}]` "
            f"| `{s_in['slope_pp_per_10x']:+.2f}` `[{s_in['boot_ci95_pp_per_10x'][0]:+.2f}, {s_in['boot_ci95_pp_per_10x'][1]:+.2f}]` |"
        )
    for label, key in [
        ("**Equal-Benchmark-Weight Composite**", "composite_equal_benchmark_weight"),
        ("Item-Weighted Composite (sensitivity)", "composite_item_weighted"),
    ]:
        s_off = res["scaling_slopes"]["off"][key]
        s_on = res["scaling_slopes"]["on"][key]
        s_in = res["scaling_slopes"]["interaction"][key]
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
        "## 3. Official IFEval Non-Inferiority Check (Prespecified Margin: `-4.0 pp`) & Secondary Metrics",
        "",
        "| Size | Mode | Strict Prompt `gain` | Paired 95% CI (Boot / Newcombe) | NI `> -4.0 pp`? | Loose Prompt (Inst → Edit) | Strict Inst (Inst → Edit) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in res["cells"]:
        if c["benchmark"] != "ifeval":
            continue
        ni = c["ifeval_non_inferiority"]
        t = c["telemetry"]
        for mode, gkey, ok_key, t_i, t_e in [
            ("`off`", "edit_gain_off", "off_ni_established", t["instruct_off"], t["edited_off"]),
            ("`on`", "edit_gain_on", "on_ni_established", t["instruct_on"], t["edited_on"]),
        ]:
            g = c[gkey]
            status = "**PASS**" if ni[ok_key] else "INCONCLUSIVE"
            lines.append(
                f"| **{c['size']}** | {mode} | `{g['diff_pp']:+.2f} pp` "
                f"| `[{g['boot_ci95_pp'][0]:+.2f}, {g['boot_ci95_pp'][1]:+.2f}]` / `[{g['newcombe_ci95_pp'][0]:+.2f}, {g['newcombe_ci95_pp'][1]:+.2f}]` "
                f"| {status} "
                f"| `{t_i['ifeval_loose_prompt_acc']*100:.1f}% → {t_e['ifeval_loose_prompt_acc']*100:.1f}%` "
                f"| `{t_i['ifeval_strict_inst_acc']*100:.1f}% → {t_e['ifeval_strict_inst_acc']*100:.1f}%` |"
            )

    lines += [
        "",
        "---",
        "",
        "## 4. Descriptive completion and output-length breakdown (`thinking=on`)",
        "",
        "Separates total `gain_on` into: (a) items where **both** models terminated cleanly (`thinking_closed=True` and `hit_cap=False`), vs. (b) items rescued from or pushed into 32K cap / unclosed-thinking failures, alongside token-usage and repetition telemetry. The final contribution covers items incomplete in both conditions. These four contributions sum to the primary-score gain (up to rounding); this is an outcome-defined description, not a causal mechanism.",
        "",
        "| Size | Benchmark | 32K Cutoffs (Inst → Edit) | Unclosed `<think>` | Rep Flags | Mean Total Output Tokens (Inst → Edit, `%Δ`) | Jointly Clean `n` | Cond. Acc on Clean (Inst → Edit, `Δ`) | Contrib: Both Clean / Newly Clean / Newly Incomplete / Both Incomplete |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in res["cells"]:
        ti = c["telemetry"]["instruct_on"]
        te = c["telemetry"]["edited_on"]
        tc = c["thinking_token_change_on"]
        dc = c["thinking_on_decomposition"]
        lines.append(
            f"| **{c['size']}** | {BENCH_LABELS[c['benchmark']]} "
            f"| `{ti['hit_cap_count']} → {te['hit_cap_count']}` "
            f"| `{ti['thinking_unclosed_count']} → {te['thinking_unclosed_count']}` "
            f"| `{ti['repetition_count']} → {te['repetition_count']}` "
            f"| `{ti['mean_tokens']:.0f} → {te['mean_tokens']:.0f}` (`{tc['pct_change']:+.1f}%`) "
            f"| `{dc['n_jointly_clean']}/{c['n']}` "
            f"| `{dc['cond_inst_acc_pp']:.1f}% → {dc['cond_edit_acc_pp']:.1f}%` (`{dc['cond_gain_pp']:+.2f} pp`) "
            f"| `{dc['contrib_pp_jointly_clean']:+.2f} / {dc['contrib_pp_rescued_from_cap_or_unclosed']:+.2f} / {dc['contrib_pp_newly_capped_or_unclosed']:+.2f} / {dc['contrib_pp_both_bad']:+.2f} pp` |"
        )

    lines += [
        "",
        "### HumanEval+ Base-Only vs. Augmented Base+Plus Pass@1 (`thinking=on`)",
        "",
        "| Size | Base Pass@1 (Inst → Edit) | Augmented Base+Plus Pass@1 (Inst → Edit) |",
        "| :--- | :---: | :---: |",
    ]
    for c in res["cells"]:
        if c["benchmark"] != "humaneval_plus":
            continue
        ti = c["telemetry"]["instruct_on"]
        te = c["telemetry"]["edited_on"]
        lines.append(
            f"| **{c['size']}** | `{ti['humaneval_base_acc']*100:.1f}% → {te['humaneval_base_acc']*100:.1f}%` (`{(te['humaneval_base_acc']-ti['humaneval_base_acc'])*100:+.1f} pp`) "
            f"| `{ti['acc']*100:.1f}% → {te['acc']*100:.1f}%` (`{(te['acc']-ti['acc'])*100:+.1f} pp`) |"
        )

    lines += [
        '',
        '---',
        '',
        '## 5. How to read these results',
        '',
        'This is the first batch of **Part 2**: math, instruction following and coding with thinking off and on. The [extension and combined results](V4_PART2_SUMMARY.md) add MMLU-Pro and GPQA. Part 1 of the study is the earlier completion evaluation culminating in v3.',
        '',
        '1. **The strongest corrected gains are on small-model math.** The 0.8B and 2B MATH thinking-on gains and their on-minus-off interactions survive the 24-test Holm correction. Positive averages or unadjusted intervals elsewhere do not establish that every benchmark or size improves.',
        '2. **Finishing an answer matters.** Small-model math gains coincide with fewer token-limit hits and unclosed thinking blocks. These are distinct from repetition flags. The clean-answer subset is defined by the outcomes, so its accuracy is descriptive, not evidence that the edit causes a particular reasoning mechanism.',
        '3. **Coding is promising but uncertain.** HumanEval+ thinking-on gains are +8.67, +4.00, +5.33 and +5.33 pp. None survives the primary Holm correction. At 4B/9B neither checkpoint hits the cap, so those point estimates cannot be explained by changing cap-hit counts alone.',
        '4. **Instruction following is not uniformly settled.** The per-cell −4 pp non-inferiority check passes at 0.8B, 4B and 9B in both modes. Both 2B comparisons remain inconclusive. Passing allows a bounded loss; it does not prove unchanged capability.',
        '5. **The scaling result is descriptive.** The thinking-on three-benchmark slope is −6.20 pp per tenfold increase in size, with a nominal interval of [−9.55, −2.81]. Four checkpoints, one sampling seed and near-ceiling larger-model math scores do not establish a general scaling law.',
        '',
        'The primary score requires a correct grader outcome, no token-cap hit and closed thinking. This correction removes credit from 23 first-batch outputs; all intervals, tests, non-inferiority decisions and summaries above were recomputed. Secondary IFEval and HumanEval metrics use the same completion eligibility. Raw grader outcomes remain preserved. The [review](PRESENTATION_REVIEW.md) documents verification scope and the limited batching check (8/10 item grades matched).',
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(WSP_DIR / "results" / "v4_thinking" / "option_a_h100"))
    ap.add_argument("--manifest-path", default=str(WSP_DIR / "results" / "v4_thinking" / "option_a_manifest.json"))
    ap.add_argument("--out-json", default=str(WSP_DIR / "results" / "v4_thinking" / "V4_THINKING_SUMMARY.json"))
    ap.add_argument("--out-md", default=str(WSP_DIR / "results" / "v4_thinking" / "V4_THINKING_SUMMARY.md"))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=50000)
    args = ap.parse_args()

    res = analyze(Path(args.results_dir), Path(args.manifest_path), n_boot=args.n_boot, n_perm=args.n_perm)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    md = render_markdown(res)
    Path(args.out_md).write_text(md)
    print(f"Wrote {args.out_json} and {args.out_md}", flush=True)
    print("\n" + md)


if __name__ == "__main__":
    main()
