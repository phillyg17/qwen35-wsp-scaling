"""
Aggregates all completed model reports in wsp_scaling/results/ into:
  1. Master Markdown scaling table (Scale x Base/Instruct x WSP Family)
  2. Pre-edit structural telemetry table (effective rank, plateau cosine, Base->Instruct dW)
  3. Deployable selector (with no-edit & hard PPL guard) vs Best-in-family diagnostic
  4. Holm-Bonferroni corrected p-values (within-family and global) + log-scale OLS trend summary
  5. Chat & Instruction-Following control benchmark summary (when available)
"""
import argparse, glob, hashlib, json, math, os
import numpy as np
from provenance import DATA_DIR, _item_id, sha256_file

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Exact two-sided 95% t critical values for small df = n - 2
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}


def ols_log_slope(sizes_b: list[float], vals: list[float]) -> dict:
    """OLS slope per 10x scale (log10(params)), standard error, 95% t-CI, and Pearson r."""
    n = len(sizes_b)
    if n < 2:
        return {"slope": 0.0, "se": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "r": 0.0}
    x = np.log10(np.array(sizes_b, dtype=np.float64))
    y = np.array(vals, dtype=np.float64)
    xm, ym = x - x.mean(), y - y.mean()
    sxx = float((xm * xm).sum())
    syy = float((ym * ym).sum())
    if sxx < 1e-12:
        return {"slope": 0.0, "se": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "r": 0.0}
    slope = float((xm * ym).sum() / sxx)
    intercept = float(y.mean() - slope * x.mean())
    r = float((xm * ym).sum() / (math.sqrt(sxx * syy) + 1e-12))
    if n > 2:
        resid = y - (intercept + slope * x)
        s2 = float((resid * resid).sum()) / (n - 2)
        se = math.sqrt(max(0.0, s2 / sxx))
        t_crit = _T95.get(n - 2, 1.96)
        ci_lo, ci_hi = slope - t_crit * se, slope + t_crit * se
    else:
        se = ci_lo = ci_hi = float("nan")
    return {"slope": slope, "se": se, "ci_lo": ci_lo, "ci_hi": ci_hi, "r": r}


def parse_tag(tag: str):
    parts = tag.split("_")
    size_str = parts[1] if len(parts) > 1 else "0b"
    variant = parts[2] if len(parts) > 2 else "unknown"
    try:
        size_b = float(size_str.lower().replace("b", ""))
    except ValueError:
        size_b = 0.0
    return size_b, size_str.upper(), variant


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj


def paired_stratified_slope_bootstrap(size_to_diff: dict[float, np.ndarray], strata_slices: list[tuple[int, int]], n_boot: int = 5000, seed: int = 42) -> dict:
    """
    Paired cross-size stratified bootstrap for the OLS log10(size) scaling slope (in pp per 10x params).
    Resamples the EXACT SAME question indices within each benchmark stratum across ALL sizes
    simultaneously, preserving cross-size question pairing!
    Conditional on the DEV-selected edits at each size.
    """
    sizes = sorted(size_to_diff.keys())
    if len(sizes) < 2 or any(s <= 0 for s in sizes) or n_boot < 2:
        raise ValueError("Bootstrap requires two positive sizes and at least two draws")
    x = np.log10(np.array(sizes, dtype=np.float64))
    xm = x - x.mean()
    sxx = float((xm * xm).sum())
    diffs = np.stack([np.asarray(size_to_diff[s], dtype=np.float64) for s in sizes], axis=0)  # (K, N)
    n_total = diffs.shape[1]
    if not n_total or not np.isfinite(diffs).all():
        raise ValueError("Empty or non-finite outcomes")
    covered = [i for lo, hi in strata_slices for i in range(lo, hi)]
    if covered != list(range(n_total)):
        raise ValueError("Strata must partition the ordered questions exactly")
    obs_y = diffs.mean(axis=1) * 100.0
    obs_slope = float((xm * (obs_y - obs_y.mean())).sum() / sxx)

    rng = np.random.default_rng(seed)
    boot_slopes = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = np.concatenate([rng.integers(lo, hi, size=hi - lo) for lo, hi in strata_slices])
        yb = diffs[:, sampled].mean(axis=1) * 100.0
        boot_slopes[b] = float((xm * (yb - yb.mean())).sum() / sxx)

    return {
        "slope_pp_per_10x": round(obs_slope, 3),
        "boot_se": round(float(boot_slopes.std(ddof=1)), 3),
        "ci95_lo": round(float(np.quantile(boot_slopes, 0.025)), 3),
        "ci95_hi": round(float(np.quantile(boot_slopes, 0.975)), 3),
        "n_questions": n_total,
        "n_sizes": len(sizes),
    }


def _resolve_unique_bench_keys(bench: str, items: list, fingerprint: dict | None) -> list:
    """
    Verifies question-ID uniqueness for paired bootstrap.
    If upstream dataset IDs collide on distinct items (e.g. HellaSwag `ind` across subsets),
    disambiguates strictly via the SHA256-verified dataset file on disk; fails closed otherwise.
    """
    if not items:
        raise ValueError(f"missing or duplicate question IDs in {bench}")
    if len(set(items)) == len(items):
        return list(items)
    fname = "gsm8k_splits.json" if bench == "gsm8k" else f"{bench}_test.json"
    expected_sha = (fingerprint or {}).get(fname)
    fpath = os.path.join(DATA_DIR, fname)
    if not expected_sha or sha256_file(fpath) != expected_sha:
        raise ValueError(f"missing or duplicate question IDs in {bench}")
    with open(fpath) as f:
        loaded = json.load(f)
    records = loaded.get("test", [])[: len(items)] if bench == "gsm8k" else loaded
    if len(records) != len(items) or [_item_id(x) for x in records] != list(items):
        raise ValueError(f"missing or duplicate question IDs in {bench}")
    content_keys = [
        hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()[:16]
        for x in records
    ]
    if len(set(content_keys)) != len(content_keys):
        raise ValueError(f"missing or duplicate question IDs in {bench}")
    return content_keys


def task_vector_bootstrap(results_dir, tv_list):
    """Fail closed on legacy/misaligned artifacts; never infer question pairing."""
    aligned, reference, slices = {}, None, None
    for size, report in tv_list:
        path = os.path.join(results_dir, "artifacts", f"task_vector_{report['size']}_raw.json")
        if not os.path.exists(path):
            raise ValueError(f"missing raw artifact for {report['size']}")
        with open(path) as f:
            raw = json.load(f)
        if not report.get("run_id") or raw.get("run_id") != report["run_id"]:
            raise ValueError("raw/report run IDs do not match")
        if raw.get("selected") != report.get("selected"):
            raise ValueError("raw/report selected edits do not match")
        manifest = raw.get("provenance", {}).get("dataset_manifest", {})
        ids = manifest.get("test_item_ids", {})
        fingerprint = manifest.get("dataset_files_sha256")
        if not fingerprint:
            raise ValueError("missing dataset content hashes")
        keys, bounds, offset = [], [], 0
        for bench in ("arc_challenge", "mmlu_pro", "hellaswag", "winogrande", "gsm8k"):
            items = ids.get(bench, [])
            if bench == "gsm8k" and not items:
                continue
            resolved = _resolve_unique_bench_keys(bench, items, fingerprint)
            keys.extend((bench, item) for item in resolved)
            bounds.append((offset, offset + len(resolved)))
            offset += len(resolved)
        if reference is None:
            reference, slices = (keys, fingerprint), bounds
        elif (keys, fingerprint) != reference:
            raise ValueError("question order or dataset contents differ across sizes")
        base, edit = np.asarray(raw["base_flags"]), np.asarray(raw["edited_flags"])
        if base.shape != (offset,) or edit.shape != base.shape:
            raise ValueError("flag counts do not match question manifest")
        if not np.isin(base, [0, 1]).all() or not np.isin(edit, [0, 1]).all():
            raise ValueError("nonbinary outcomes")
        if size in aligned:
            raise ValueError("duplicate model size")
        aligned[size] = edit.astype(float) - base.astype(float)
    return paired_stratified_slope_bootstrap(aligned, slices)


def build_summary(results_dir: str = RESULTS_DIR):
    files = sorted(glob.glob(os.path.join(results_dir, "qwen35_*.json")))
    tv_files = sorted(glob.glob(os.path.join(results_dir, "task_vector_*.json")))
    chat_files = sorted(glob.glob(os.path.join(results_dir, "chat_if_*.json")))
    if not files and not tv_files and not chat_files:
        print("No completed study JSONs found yet in", results_dir)
        return

    rows = []
    base_lookup = {}
    inst_lookup = {}
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        size_b, size_lbl, variant = parse_tag(d["tag"])
        rows.append((size_b, variant, size_lbl, d))
        if variant == "base":
            base_lookup[size_lbl] = d
        elif variant == "inst":
            inst_lookup[size_lbl] = d
    rows.sort(key=lambda x: (x[0], x[1]))

    # Collect all aggregate p-values for global Holm correction
    all_entries = []  # (key, pval)
    for _, variant, size_lbl, d in rows:
        for fam, info in d.get("test_selected", {}).items():
            all_entries.append((f"{size_lbl}_{variant}_{fam}", info["test_comparison"]["aggregate_all"]["mcnemar_p"]))
    tv_list = []
    for fp in tv_files:
        with open(fp) as f:
            tv = json.load(f)
        sb = float(tv["size"].upper().replace("B", ""))
        tv_list.append((sb, tv))
    tv_list.sort(key=lambda x: x[0])
    for _, tv in tv_list:
        all_entries.append((f"TV_{tv['size']}", tv["test_comparison"]["aggregate_all"]["mcnemar_p"]))

    global_holm = dict(zip([k for k, _ in all_entries], holm_bonferroni([p for _, p in all_entries])))
    tv_holm = dict(zip([tv["size"] for _, tv in tv_list], holm_bonferroni([tv["test_comparison"]["aggregate_all"]["mcnemar_p"] for _, tv in tv_list])))

    lines = []
    lines.append("# Qwen3.5 Weight-Space Programming Scaling Study (Held-Out-From-DEV TEST Summary)\n")
    lines.append(
        "*Protocol note: Candidate selection uses DEV splits only; TEST splits are held out from selection within each run. "
        "Where a directory is a corrected, harmonized rerun (e.g., `v2_uniform`) over previously examined cached TEST items, "
        "treat it as a harmonized protocol rerun rather than fresh independent confirmation on never-before-seen data.*\n"
    )
    if rows:
        lines.append("## 1. Pre-Edit Structural & Spectral Predictors\n")
        lines.append("| Model | Layers (Lin/FA) | Hidden | $d/L$ | MLP `down_proj` erank/d | DeltaNet `out_proj` erank/d | FullAttn `o_proj` erank/d | Late Plateau Cos | TEST Base Micro Acc | TEST Base WT2 PPL |")
        lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, variant, size_lbl, d in rows:
            diag = d["diagnostics"]
            s = diag["summary"]
            tb = d["test_baseline"]
            dl = diag["hidden_size"] / diag["num_layers"]
            lines.append(
                f"| Qwen3.5-{size_lbl} ({variant}) | {diag['num_layers']} ({diag['num_linear_layers']}/{diag['num_full_attn_layers']}) | "
                f"{diag['hidden_size']} | {dl:.1f} | {s['mean_mlp_down_erank_frac']} | {s['mean_deltanet_out_erank_frac']} | "
                f"{s['mean_fullattn_out_erank_frac']} | {s['mean_late_plateau_cos']} | "
                f"{tb['micro_acc']*100:.2f}% | {tb['wikitext2']['ppl']:.3f} |"
            )

        lines.append("\n## 2. Out-of-Sample TEST Impact by Intervention Family (Selected Strictly on DEV)\n")
        lines.append("*Note: `Deployable?` indicates whether a selector with an explicit `no_edit` option and hard `ΔWT2 ≤ +0.50` guard would deploy the edit vs retain the original model.*\n")
        lines.append("| Model | Family | Selected Edit | Deployable? | TEST Δ Acc | 95% CI | ERR (%) | McNemar $p$ (Holm) | Flips (+/−) | TEST Δ WT2 PPL (z) |")
        lines.append("| :--- | :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | ---: |")
        for _, variant, size_lbl, d in rows:
            for fam, info in d.get("test_selected", {}).items():
                agg = info["test_comparison"]["aggregate_all"]
                wt = info["test_comparison"]["wikitext2"]
                sig = "*" if agg["sig_05"] else ""
                hp = global_holm[f"{size_lbl}_{variant}_{fam}"]
                dev_score = info.get("dev_d_macro", 0.0) - 0.03 * max(0.0, info.get("dev_d_ppl", 0.0)) - 0.005 * info.get("dev_d_ppl", 0.0)
                dev_ok = (info.get("dev_d_ppl", 0.0) <= 0.50) and (dev_score > 0.0)
                dep_str = "Yes" if dev_ok else "No (`no_edit`)"
                lines.append(
                    f"| Qwen3.5-{size_lbl} ({variant}) | `{fam}` | `{info['selected_name']}` | {dep_str} | "
                    f"{agg['delta_acc']*100:+.2f}%{sig} | [{agg['ci95_lo']*100:+.2f}, {agg['ci95_hi']*100:+.2f}] | "
                    f"{agg['err']*100:+.2f}% | {agg['mcnemar_p']:.4f} ({hp:.3f}) | +{agg['w2r']}/−{agg['r2w']} | "
                    f"{wt['delta_ppl']:+.4f} ({wt['paired_z']:+.1f}) |"
                )

    if tv_list:
        has_base_ctrl = all(tv["size"].upper() in base_lookup for _, tv in tv_list)
        if has_base_ctrl:
            lines.append("\n## 3. Family 5: Base → Instruct Weight Diff & Task-Vector Scaling (with Explicit Base Control)\n")
            lines.append("| Size | Rel `||dW||/||W||` (DN / FA / MLP) | Base Acc | Inst Acc | Edited Inst Acc (`Edit`) | Δ vs Inst (95% CI) | McNemar $p$ (Fam Holm / Global) | TEST Δ WT2 PPL |")
            lines.append("| :--- | :---: | ---: | ---: | :--- | :---: | :---: | ---: |")
        else:
            lines.append("\n## 3. Family 5: Base → Instruct Weight Diff & Task-Vector Scaling (Paired Reference: Instruct)\n")
            lines.append(
                "*Note: No harmonized standard-benchmark Base reports are present in this directory; the paired reference below is "
                "unedited Instruct (historical Base runs from an earlier protocol are intentionally not mixed in).*\n"
            )
            lines.append("| Size | Rel `||dW||/||W||` (DN / FA / MLP) | Inst Acc | Edited Inst Acc (`Edit`) | Δ vs Inst (95% CI) | McNemar $p$ (Fam Holm / Global) | TEST Δ WT2 PPL |")
            lines.append("| :--- | :---: | ---: | :--- | :---: | :---: | ---: |")

        bs_notes = []
        for _, tv in tv_list:
            sz = tv["size"].upper()
            bm = tv["diff_stats"]["by_module"]
            agg = tv["test_comparison"]["aggregate_all"]
            wt = tv["test_comparison"]["wikitext2"]
            gh_p = global_holm[f"TV_{tv['size']}"]
            es = tv.get("provenance", {}).get("effective_settings", {})
            if es:
                bs_notes.append(f"{sz}: MC={es.get('mc_bs','?')}/MMLU={es.get('mmlu_bs','?')}/WG={es.get('wg_bs','?')}")
            if has_base_ctrl:
                b_acc = base_lookup[sz]["test_baseline"]["micro_acc"] * 100
                lines.append(
                    f"| Qwen3.5-{sz} | {bm.get('linear_deltanet',0):.4f} / {bm.get('full_attn',0):.4f} / {bm.get('mlp',0):.4f} | "
                    f"{b_acc:.2f}% | {agg['base_acc']*100:.2f}% | **{agg['new_acc']*100:.2f}%** (`{tv['selected']['name']}`) | "
                    f"**{agg['delta_acc']*100:+.2f}%** [{agg['ci95_lo']*100:+.2f}, {agg['ci95_hi']*100:+.2f}] | "
                    f"{agg['mcnemar_p']:.4f} ({tv_holm[tv['size']]:.4f} / {gh_p:.3f}) | "
                    f"{wt['delta_ppl']:+.4f} ({wt['rel_ppl_pct']:+.1f}%) |"
                )
            else:
                lines.append(
                    f"| Qwen3.5-{sz} | {bm.get('linear_deltanet',0):.4f} / {bm.get('full_attn',0):.4f} / {bm.get('mlp',0):.4f} | "
                    f"{agg['base_acc']*100:.2f}% | **{agg['new_acc']*100:.2f}%** (`{tv['selected']['name']}`) | "
                    f"**{agg['delta_acc']*100:+.2f}%** [{agg['ci95_lo']*100:+.2f}, {agg['ci95_hi']*100:+.2f}] | "
                    f"{agg['mcnemar_p']:.4f} ({tv_holm[tv['size']]:.4f} / {gh_p:.3f}) | "
                    f"{wt['delta_ppl']:+.4f} ({wt['rel_ppl_pct']:+.1f}%) |"
                )
        if bs_notes:
            lines.append(f"\n*Batch sizes recorded per size: {', '.join(bs_notes)}.*\n")

    # Section 4: Formal log-scale scaling trends with SE & 95% t-interval
    def _fmt_ols(st: dict, unit: str = "", prec: int = 3) -> str:
        s = f"{st['slope']:+.{prec}f}{unit}"
        if not math.isnan(st["se"]):
            return f"{s} ± {st['se']:.{prec}f} | [{st['ci_lo']:+.{prec}f}, {st['ci_hi']:+.{prec}f}] | {st['r']:+.3f}"
        return f"{s} | n/a | {st['r']:+.3f}"

    lines.append("\n## 4. Log-Scale Scaling Trends (Descriptive OLS Regression-Residual Intervals; Slope per 10× Params)\n")
    lines.append("*Note: OLS SE & 95% $t$-CI are descriptive regression-residual intervals and do not model cross-size question pairing or DEV-selection variability. When paired raw flags exist in `artifacts/`, a question-paired stratified bootstrap CI is reported below.*\n")
    lines.append("| Scaling Quantity | Data Points (0.8B → 9B) | Slope ± SE | Descriptive 95% $t$-CI | Pearson $r$ |")
    lines.append("| :--- | :--- | ---: | :---: | ---: |")
    base_rows = [(sb, d) for sb, v, _, d in rows if v == "base"]
    inst_rows = [(sb, d) for sb, v, _, d in rows if v == "inst"]
    if len(base_rows) >= 2:
        sb_l = [x[0] for x in base_rows]
        rys_wt2_b = [x[1]["test_selected"]["rys"]["test_comparison"]["wikitext2"]["delta_ppl"] for x in base_rows]
        lines.append(f"| Base RYS TEST ΔWT2 PPL | {', '.join(f'{v:+.3f}' for v in rys_wt2_b)} | {_fmt_ols(ols_log_slope(sb_l, rys_wt2_b), '', 3)} |")
        cos_b = [x[1]["diagnostics"]["summary"]["mean_late_plateau_cos"] for x in base_rows]
        lines.append(f"| Base Late Plateau Cosine | {', '.join(f'{v:.4f}' for v in cos_b)} | {_fmt_ols(ols_log_slope(sb_l, cos_b), '', 4)} |")
    if len(inst_rows) >= 2:
        si_l = [x[0] for x in inst_rows]
        rys_wt2_i = [x[1]["test_selected"]["rys"]["test_comparison"]["wikitext2"]["delta_ppl"] for x in inst_rows]
        lines.append(f"| Instruct RYS TEST ΔWT2 PPL | {', '.join(f'{v:+.3f}' for v in rys_wt2_i)} | {_fmt_ols(ols_log_slope(si_l, rys_wt2_i), '', 3)} |")
    if len(tv_list) >= 2:
        st_l = [x[0] for x in tv_list]
        tv_dacc = [x[1]["test_comparison"]["aggregate_all"]["delta_acc"] * 100 for x in tv_list]
        lines.append(f"| Task-Vector TEST ΔAcc (pp) | {', '.join(f'{v:+.2f}%' for v in tv_dacc)} | {_fmt_ols(ols_log_slope(st_l, tv_dacc), ' pp', 2)} |")
        tv_mlp = [x[1]["diff_stats"]["by_module"]["mlp"] * 100 for x in tv_list]
        lines.append(f"| Base→Inst MLP `||dW||/||W||` (%) | {', '.join(f'{v:.2f}%' for v in tv_mlp)} | {_fmt_ols(ols_log_slope(st_l, tv_mlp), '%', 2)} |")

    if len(tv_list) >= 2:
        try:
            boot = task_vector_bootstrap(results_dir, tv_list)
        except (ValueError, KeyError) as exc:
            lines.append(f"\nPaired task-vector bootstrap unavailable: {exc}. Rerun with matching raw artifacts and manifests.\n")
        else:
            lines.append(f"\nQuestion-paired, benchmark-stratified bootstrap (5,000 draws; seed 42; micro accuracy): slope {boot['slope_pp_per_10x']:+.3f} pp/10×; 95% percentile CI [{boot['ci95_lo']:+.3f}, {boot['ci95_hi']:+.3f}]; SE {boot['boot_se']:.3f}; {boot['n_questions']} questions across {boot['n_sizes']} sizes. Conditional on DEV-selected edits; excludes discovery variability.\n")
        # Benchmark-specific descriptive slopes + equal-weight sensitivity
        benches = ("arc_challenge", "mmlu_pro", "hellaswag", "winogrande", "gsm8k")
        if all(all(b in tv["test_comparison"] for b in benches) for _, tv in tv_list):
            st_l = [x[0] for x in tv_list]
            b_slopes = []
            for b in benches:
                bv = [tv["test_comparison"][b]["delta_acc"] * 100 for _, tv in tv_list]
                b_slopes.append(f"{b} {ols_log_slope(st_l, bv)['slope']:+.3f}")
            macro_vals = [float(np.mean([tv["test_comparison"][b]["delta_acc"] * 100 for b in benches])) for _, tv in tv_list]
            macro_slope = ols_log_slope(st_l, macro_vals)["slope"]
            lines.append(
                f"*Descriptive benchmark-specific slopes (pp/10×): {'; '.join(b_slopes)}. "
                f"Equal-benchmark-weight sensitivity slope: {macro_slope:+.3f} pp/10× (micro weighting reflects benchmark sample sizes, e.g. GSM8K = 100/3,572).*\n"
            )

    # Section 5: Chat & Custom-IF-40 Control Benchmark (if completed)
    if chat_files:
        chat_rows = []
        for fp in chat_files:
            with open(fp) as f:
                cd = json.load(f)
            chat_rows.append((float(cd["size"].upper().replace("B", "")), cd))
        chat_rows.sort(key=lambda x: x[0])

        # Load matching raw cap-hit counts if available
        cap_lookup = {}
        for _, cd in chat_rows:
            raw_fp = os.path.join(results_dir, "artifacts", f"chat_if_{cd['size']}_raw.json")
            if os.path.exists(raw_fp):
                with open(raw_fp) as f:
                    rg = json.load(f)
                if rg.get("run_id") == cd.get("run_id") and "full_results" in rg:
                    cap_lookup[cd["size"]] = {}
                    for cname, fr in rg["full_results"].items():
                        if_k = "custom_if_40" if "custom_if_40" in fr else "ifeval"
                        gsm_k = "chat_gsm8k_50" if "chat_gsm8k_50" in fr else "chat_gsm8k"
                        if_c = sum(1 for x in fr.get(if_k, {}).get("records", []) if x.get("stop_reason") == "length")
                        gsm_c = sum(1 for x in fr.get(gsm_k, {}).get("records", []) if x.get("stop_reason") == "length")
                        cap_lookup[cd["size"]][cname] = (if_c, gsm_c)

        es0 = chat_rows[0][1].get("provenance", {}).get("effective_settings", {})
        if_cap_tok = es0.get("if_max_tokens", 256)
        gsm_cap_tok = es0.get("gsm_max_tokens", "?")
        think_flag = es0.get("enable_thinking", False)
        ni_margin = chat_rows[0][1].get("non_inferiority_margin", -0.05) * 100
        lines.append("\n## 5. Chat & Custom Instruction-Following Control (`custom_if_40` + `chat_gsm8k_50`)\n")
        lines.append(
            f"*Settings: `custom_if_40` max_tokens={if_cap_tok}, `chat_gsm8k_50` max_tokens={gsm_cap_tok}, "
            f"`temperature=0.0`, `enable_thinking={think_flag}`, Newcombe-Wilson non-inferiority margin={ni_margin:+.1f} pp. "
            "Cap hits (`stop_reason == \"length\"`) reflect generation-budget exhaustion and do not necessarily imply a missing answer. "
            "These are small task-specific controls (40 IF + 50 GSM per size); per-size non-inferiority is reported separately for IF, GSM, and Combined.*\n"
        )
        lines.append("| Size | Model / Edit | Custom-IF-40 (Cap) | Chat-GSM8K (Cap) | Combined | Δ vs Instruct ($p$, Comb NI; IF/GSM NI) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | :---: |")
        for _, cd in chat_rows:
            caps_sz = cap_lookup.get(cd["size"], {})
            for name, r in cd["results"].items():
                if_key = "custom_if_40" if "custom_if_40" in r else "ifeval"
                gsm_key = "chat_gsm8k_50" if "chat_gsm8k_50" in r else "chat_gsm8k"
                if name in caps_sz:
                    if_c, gsm_c = caps_sz[name]
                    if_cell = f"{r[if_key]['acc']*100:.1f}% ({if_c}/40)"
                    gsm_cell = f"{r[gsm_key]['acc']*100:.1f}% ({gsm_c}/50)"
                else:
                    if_cell = f"{r[if_key]['acc']*100:.1f}%"
                    gsm_cell = f"{r[gsm_key]['acc']*100:.1f}%"
                if name == "instruct":
                    dstr = "*(baseline)*"
                else:
                    vi = cd["vs_instruct"][name]
                    c = vi["combined"]
                    ni_c = "Yes" if c.get("non_inferior") else "No"
                    ni_if = "Y" if vi.get(if_key, {}).get("non_inferior") else "N"
                    ni_g = "Y" if vi.get(gsm_key, {}).get("non_inferior") else "N"
                    dstr = f"{c['delta_acc']*100:+.1f}% ($p={c['mcnemar_p']:.3f}$, NI:{ni_c}; IF:{ni_if}/GSM:{ni_g})"
                lines.append(
                    f"| Qwen3.5-{cd['size']} | `{name}` | {if_cell} | {gsm_cell} | {r['combined_acc']*100:.1f}% | {dstr} |"
                )

    # Section 6: Bounded DEV Numerical Sensitivity Check (if completed)
    sens_fp = os.path.join(results_dir, "artifacts", "dev_batch_sensitivity.json")
    if os.path.exists(sens_fp):
        with open(sens_fp) as f:
            sens = json.load(f)
        lines.append("\n## 6. Bounded DEV Batch-Size Numerical Sensitivity (`bs_run` vs `bs=1` Reference)\n")
        lines.append(
            f"*Frozen DEV slice ({sens.get('n_items_per_bench','?')} items per benchmark across ARC-C, MMLU-Pro, HellaSwag, and WinoGrande) "
            "comparing actual run batch sizes against `bs=1` on both unedited Instruct and the DEV-selected edit (`tv_asym_fa1.10_mlp0.75_dn0.80`).*\n"
        )
        lines.append("| Size | Model | Batch (MC/MMLU/WG) | ARC-C Flips (Max ΔScore) | MMLU-Pro Flips (Max ΔScore) | HellaSwag Flips (Max ΔScore) | WinoGrande Flips (Max ΔScore) | DEV ΔAcc Drift (pp) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: |")
        for rec in sens.get("records", []):
            bs = rec["batch_settings"]
            bstr = f"{bs['mc_bs']}/{bs['mmlu_bs']}/{bs['wg_bs']}"
            def _fc(bk):
                p = rec["paths"][bk]
                return f"{p['n_option_flips']}/{p['n_items']} ({p['max_abs_opt_score_diff']:.3f})"
            lines.append(
                f"| Qwen3.5-{rec['size']} | `{rec['model_state']}` | {bstr} | "
                f"{_fc('arc_challenge')} | {_fc('mmlu_pro')} | {_fc('hellaswag')} | {_fc('winogrande')} | "
                f"{rec['macro_acc_drift_pp']:+.3f} |"
            )

        paired_recs = [r for r in sens.get("records", []) if "paired_treatment_effect_vs_bs1" in r]
        if paired_recs:
            lines.append("\n### Paired DEV Edit-Benefit Drift (`Δ(edit − instruct)` at `bs_run` minus `bs=1`)\n")
            lines.append("| Size | DEV Δ(edit−inst) @ `bs=1` | DEV Δ(edit−inst) @ `bs_run` | Edit-Benefit Drift (`bs_run − bs=1`) | Per-Benchmark Drift (ARC / MMLU / HS / WG, pp) |")
            lines.append("| :--- | ---: | ---: | ---: | :---: |")
            for rec in paired_recs:
                pt = rec["paired_treatment_effect_vs_bs1"]
                bb = pt["by_benchmark"]
                b_str = " / ".join(f"{bb[k]['treatment_drift_pp']:+.2f}" for k in ("arc_challenge", "mmlu_pro", "hellaswag", "winogrande"))
                lines.append(
                    f"| Qwen3.5-{rec['size']} | {pt['macro_delta_bs1_pp']:+.3f} pp | {pt['macro_delta_run_pp']:+.3f} pp | "
                    f"**{pt['macro_treatment_drift_pp']:+.3f} pp** | {b_str} |"
                )
            lines.append(
                "\n*Interpretation: Real BF16 batching differences occur on batched MC/MMLU paths (most notably MMLU-Pro near-ties/ties, "
                "producing a `+0.781 pp` DEV edit-benefit drift at 4B and `−0.391 pp` at 2B). These DEV figures cannot be applied as corrections "
                "to TEST outcomes and prevent claiming full-benchmark numerical invariance without direct `bs=1` TEST verification.*\n"
            )

    # Section 7: Frozen-Edit Full 3-Path bs=1 TEST Sensitivity (if completed)
    bs1_sum_fp = os.path.join(results_dir, "bs1_sensitivity", "test_bs1_summary.json")
    if os.path.exists(bs1_sum_fp):
        with open(bs1_sum_fp) as f:
            bs1s = json.load(f)
        lines.append("\n## 7. Frozen-Edit Full 3-Path `bs=1` TEST Verification (Original Batched vs Exact `bs=1`)\n")
        lines.append(
            "*Frozen unedited Instruct and DEV-selected edit (`tv_asym_fa1.10_mlp0.75_dn0.80`; no new DEV selection) evaluated at exact `bs=1` on "
            "all three previously batched TEST paths (ARC-C [1,172], MMLU-Pro [700], HellaSwag [600]), combined with provenance-verified reused "
            "single-item WinoGrande (`wg_bs=1`, 1,000), GSM8K (100), and WikiText-2 (100 chunks) from `v2_uniform`.*\n"
        )
        lines.append("| Size | Orig Batched ΔAcc (95% CI, Holm $p$) | Exact `bs=1` ΔAcc (95% CI, Holm $p$) | Drift (`orig − bs=1`) | Flag Flips (Inst / Edit) | Per-Bench Drift (ARC / MMLU / HS, pp) |")
        lines.append("| :--- | :---: | :---: | ---: | :---: | :---: |")
        for row in bs1s.get("per_size", []):
            oa, ba = row["orig_agg"], row["bs1_agg"]
            ds = row["diff_summary"]
            ag_d = ds["aggregate_all"]
            b_d = " / ".join(f"{ds[k]['edit_benefit_drift_orig_minus_bs1_pp']:+.3f}" for k in ("arc_challenge", "mmlu_pro", "hellaswag"))
            lines.append(
                f"| Qwen3.5-{row['size']} | **{oa['delta_acc']*100:+.2f}%** [{oa['ci95_lo']*100:+.2f}, {oa['ci95_hi']*100:+.2f}] ($p_H={row['orig_holm_p']:.4f}$) | "
                f"**{ba['delta_acc']*100:+.2f}%** [{ba['ci95_lo']*100:+.2f}, {ba['ci95_hi']*100:+.2f}] ($p_H={row['bs1_holm_p']:.4f}$) | "
                f"{ag_d['edit_benefit_drift_orig_minus_bs1_pp']:+.3f} pp | {ag_d['inst_flag_flips']} / {ag_d['edit_flag_flips']} | {b_d} |"
            )
        pb = bs1s["paired_slope_bootstrap"]
        bo, bb = pb["original_batched"], pb["exact_bs1"]
        lines.append(
            f"\n- **Original batched paired slope (5,000 draws; seed 42):** `{bo['slope_pp_per_10x']:+.3f} pp/10×`, 95% CI `[{bo['ci95_lo']:+.3f}, {bo['ci95_hi']:+.3f}]` (SE `{bo['boot_se']:.3f}`)\n"
            f"- **Exact `bs=1` paired slope (5,000 draws; seed 42):** `{bb['slope_pp_per_10x']:+.3f} pp/10×`, 95% CI `[{bb['ci95_lo']:+.3f}, {bb['ci95_hi']:+.3f}]` (SE `{bb['boot_se']:.3f}`)\n"
            f"- **Slope difference (`orig − bs=1`):** `{pb['slope_diff_orig_minus_bs1_pp_per_10x']:+.4f} pp/10×`\n"
        )

    report = "\n".join(lines) + "\n"
    out_md = os.path.join(results_dir, "SCALING_SUMMARY.md")
    with open(out_md, "w") as f:
        f.write(report)
    print(report)
    print(f"Saved -> {out_md}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    args = ap.parse_args()
    build_summary(args.results_dir)
