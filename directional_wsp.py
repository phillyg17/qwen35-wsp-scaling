"""
Family 6: Pathology-Targeted Contrastive Directional Weight-Space Programming (WSP)
in native Apple Silicon MLX (inspired by arXiv:2611.09382 & MIT CSAIL's Sparks of WSP).

Zero gradient descent. Strictly zero-leakage DEV -> UNTOUCHED TEST protocol:
  1. Diagnose thinking-mode reasoning loops / truncation on GSM8K-DEV (n=50, max_tokens=1024).
  2. Extract contrastive internal residual activations (looping tail vs. clean pre-</think> states)
     across all layers to automatically locate peak pathology layers and direction v_l.
  3. Apply closed-form directional weight edits directly to mlp.down_proj:
       - Rank-1 directional ablation:  W' = W - alpha * v_l (v_l^T W)
       - Sparse top-k neuron surgery:  damp only top-k columns of W_down most aligned with v_l
  4. Select best edit strictly on GSM8K-DEV (subject to WikiText-2 DEV PPL guard).
  5. Evaluate once on UNTOUCHED GSM8K-TEST (n=100, thinking mode) + FULL UNTOUCHED cross-task
     TEST suite (ARC 1,172 + MMLU-Pro 700 + HellaSwag 600 + WinoGrande 1,000 + WT2 51.2k toks)
     measuring both target pathology cure AND cross-task generalization / collateral damage!
"""
import argparse, json, os, re, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm.utils import load_model, load_tokenizer
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

from benchmarks import ensure_all_benchmarks, load_split
from interventions import WeightBackup, get_layers
from mlx_eval import eval_mc, eval_mmlu_pro, eval_winogrande, eval_wikitext2, verify_batch_invariance
from provenance import collect_run_provenance
from stats import compare_binary_flags, compare_chunk_nlls

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def format_thinking_prompt(question: str) -> str:
    return (
        "<|im_start|>user\n"
        "Solve the following math problem step by step. Put your final numeric answer after '#### '.\n\n"
        f"{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )


def extract_numeric_answer(text: str) -> str | None:
    # Prefer answer after </think> if present
    body = text.split("</think>")[-1] if "</think>" in text else text
    m = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", body)
    if m:
        return m.group(1).replace(",", "")
    m2 = re.search(r"\\boxed\{([^}]+)\}", body)
    if m2:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", m2.group(1))
        if nums:
            return nums[-1].replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", body)
    return nums[-1].replace(",", "") if nums else None


def detect_repetition_loop(text: str) -> bool:
    """Detects degenerate n-gram repetition loops in generated reasoning."""
    words = text.split()
    if len(words) < 60:
        return False
    tail = words[-120:]
    # Check if any 8-gram repeats >= 3 times in the tail
    counts = {}
    for i in range(len(tail) - 7):
        g = tuple(tail[i : i + 8])
        counts[g] = counts.get(g, 0) + 1
        if counts[g] >= 3:
            return True
    return False


def eval_gsm8k_thinking(model, tokenizer, split: str = "dev", limit: int = 50, max_tokens: int = 1024):
    data = load_split("gsm8k_splits")
    items = data[split][:limit]
    sampler = make_sampler(temp=0.0)
    flags, truncated, looped, closed_think, tok_lens = [], [], [], [], []
    trajectories = []
    t0 = time.time()

    for idx, it in enumerate(items):
        prompt = format_thinking_prompt(it["question"])
        parts = []
        n_tok = 0
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
            parts.append(resp.text)
            n_tok += 1
        gen = "".join(parts)
        has_close = "</think>" in gen
        stop_reason = "length" if n_tok >= max_tokens else "eos"
        is_trunc = (stop_reason == "length") and (not has_close)
        is_trunc_answer = (stop_reason == "length") and has_close
        is_rep_loop = detect_repetition_loop(gen)
        pred = extract_numeric_answer(gen) if has_close else None
        try:
            ok = (pred is not None and abs(float(pred) - float(it["gold"])) < 1e-6)
        except ValueError:
            ok = False

        flags.append(int(ok))
        truncated.append(int(is_trunc))
        looped.append(int(is_rep_loop))
        closed_think.append(int(has_close))
        tok_lens.append(n_tok)
        trajectories.append({
            "prompt": prompt,
            "gen": gen,
            "gold": it["gold"],
            "pred": pred,
            "ok": ok,
            "closed_think": has_close,
            "truncated": is_trunc,
            "truncated_answer": is_trunc_answer,
            "stop_reason": stop_reason,
            "rep_looped": is_rep_loop,
            "looped": is_rep_loop,
            "n_tok": n_tok,
        })

    n = len(items)
    return {
        "n": n,
        "acc": sum(flags) / n,
        "correct": sum(flags),
        "trunc_rate": sum(truncated) / n,
        "rep_loop_rate": sum(looped) / n,
        "loop_rate": sum(looped) / n,
        "close_rate": sum(closed_think) / n,
        "mean_tokens": sum(tok_lens) / n,
        "flags": flags,
        "trajectories": trajectories,
        "time": round(time.time() - t0, 1),
    }


SYNTH_CLEAN_EXAMPLES = [
    ("What is 15 + 27?", "15 + 27 = 42.", "42"),
    ("A store sells apples for $2 each. If Maria buys 5 apples, how much does she pay?", "5 * 2 = 10 dollars.", "10"),
    ("What is 144 divided by 12?", "144 / 12 = 12.", "12"),
    ("A box has 20 pens. You give away 7 pens. How many pens remain?", "20 - 7 = 13 pens.", "13"),
    ("A rectangle has length 8 and width 5. What is its area?", "Area = 8 * 5 = 40.", "40"),
    ("If 3 notebooks cost $12, how much does 1 notebook cost?", "12 / 3 = 4 dollars.", "4"),
    ("A train travels at 60 mph for 3 hours. How many miles does it travel?", "60 * 3 = 180 miles.", "180"),
    ("What is 9 * 8 - 10?", "9 * 8 = 72; 72 - 10 = 62.", "62"),
    ("Tom has 35 marbles and buys 19 more. How many does he have now?", "35 + 19 = 54 marbles.", "54"),
    ("A shirt costs $40 and is 25% off. What is the sale price?", "25% of 40 is 10; 40 - 10 = 30.", "30"),
]


def extract_contrastive_directions(model, tokenizer, trajectories: list[dict], max_seqs: int = 16, contrast_mode: str = "repetition_only", chunk_size: int = 512):
    """
    Processes the FULL prompt + trajectory via layer caches (KV + DeltaNet recurrent state)
    in chunks of `chunk_size` so tail activations retain 100% of original prompt & prefix context!

    Contrast modes:
      - 'repetition_only': strictly contrasts genuinely repetitive traces (`rep_looped`) vs clean
        terminating traces. Never silently substitutes budget-only truncations; returns
        (None, None, {applicable: False, ...}) if < 4 genuine repetitions exist.
      - 'termination_budget': explicitly contrasts non-closing/truncated traces vs clean-closing
        traces, flagging any synthetic fallback explicitly as exploratory.
    """
    lm = getattr(model, "language_model", model)
    inner = lm.model
    layers = inner.layers
    n_layers = len(layers)

    rep_only = [t for t in trajectories if t.get("rep_looped")]
    if contrast_mode == "repetition_only":
        if len(rep_only) < 4:
            meta = {"applicable": False, "contrast_mode": contrast_mode, "reason": f"Only {len(rep_only)} genuine repetition traces (< 4); refusing to substitute budget truncation.", "n_rep": len(rep_only)}
            return None, None, meta
        loop_trajs = rep_only[:max_seqs]
        contrast_source = "repetition_only"
    elif contrast_mode == "termination_budget":
        loop_trajs = [t for t in trajectories if t.get("rep_looped") or t.get("truncated")][:max_seqs]
        contrast_source = "termination_budget_nonclosing"
    else:
        raise ValueError(f"Unknown contrast_mode: {contrast_mode}")

    clean_trajs = [t for t in trajectories if t["ok"] and t["closed_think"] and not t.get("rep_looped") and not t.get("truncated")][:max_seqs]
    if contrast_mode == "repetition_only" and len(clean_trajs) < 4:
        return None, None, {"applicable": False, "contrast_mode": contrast_mode,
                            "reason": "Fewer than four correct natural nonrepetitive controls; synthetic fallback disabled."}
    if len(clean_trajs) < 4:
        clean_trajs = [t for t in trajectories if t["closed_think"] and not t.get("rep_looped") and not t.get("truncated")][:max_seqs]

    used_synthetic_clean = False
    if len(clean_trajs) < 4:
        used_synthetic_clean = True
        data = load_split("gsm8k_splits")
        clean_trajs = []
        for ex in data["few_shot"]:
            p = format_thinking_prompt(ex["question"])
            g = f"Thinking Process:\n{ex['answer'].split('####')[0].strip()}\n</think>\n\n#### {ex['gold']}"
            clean_trajs.append({"prompt": p, "gen": g, "closed_think": True, "ok": True})
        for q, step, ans in SYNTH_CLEAN_EXAMPLES:
            p = format_thinking_prompt(q)
            g = f"Thinking Process:\n1. {step}\n</think>\n\n#### {ans}"
            clean_trajs.append({"prompt": p, "gen": g, "closed_think": True, "ok": True})

    print(f"  Extracting full-context contrastive activations ({contrast_source}): {len(loop_trajs)} failure vs {len(clean_trajs)} clean (synthetic_clean={used_synthetic_clean}, chunk_size={chunk_size})...", flush=True)
    if len(loop_trajs) < 2:
        meta = {"applicable": False, "contrast_mode": contrast_mode, "reason": f"Only {len(loop_trajs)} failure traces (< 2)."}
        return None, None, meta

    fa_idx = next((i for i, l in enumerate(layers) if not l.is_linear), 0)
    ssm_idx = next((i for i, l in enumerate(layers) if l.is_linear), 0)

    def collect_layer_states_full_context(traj_list, is_loop: bool):
        per_layer_vecs = [[] for _ in range(n_layers)]
        for t in traj_list:
            if is_loop:
                full_text = t["prompt"] + t["gen"]
                ids = tokenizer.encode(full_text, add_special_tokens=False)
                s0 = max(0, len(ids) - 64)
                s1 = len(ids)
            else:
                pre_close = t["gen"].split("</think>")[0] + "</think>"
                full_text = t["prompt"] + pre_close
                ids = tokenizer.encode(full_text, add_special_tokens=False)
                s0 = max(0, len(ids) - 64)
                s1 = len(ids)

            # Process ENTIRE sequence with stateful layer caches so prompt & prefix context are 100% preserved!
            cache = lm.make_cache()
            sums = [None] * n_layers
            counts = [0] * n_layers
            for c0 in range(0, len(ids), chunk_size):
                c1 = min(len(ids), c0 + chunk_size)
                h = inner.embed_tokens(mx.array([ids[c0:c1]], dtype=mx.int32))
                fa_mask = create_attention_mask(h, cache[fa_idx])
                ssm_mask = create_ssm_mask(h, cache[ssm_idx])
                ov0 = max(c0, s0)
                ov1 = min(c1, s1)
                for i, layer in enumerate(layers):
                    mask = ssm_mask if layer.is_linear else fa_mask
                    h = layer(h, mask=mask, cache=cache[i])
                    if ov1 > ov0:
                        sl = h[0, ov0 - c0 : ov1 - c0, :].astype(mx.float32).sum(axis=0)
                        mx.eval(sl)
                        arr = np.array(sl)
                        sums[i] = arr if sums[i] is None else (sums[i] + arr)
                        counts[i] += (ov1 - ov0)
                mx.eval(*[c.state for c in cache if hasattr(c, "state")])
            for i in range(n_layers):
                per_layer_vecs[i].append(sums[i] / max(1, counts[i]))
            del cache
            mx.clear_cache()
        return [np.stack(v, axis=0) for v in per_layer_vecs]  # list of (N, D)

    loop_states = collect_layer_states_full_context(loop_trajs, is_loop=True)
    clean_states = collect_layer_states_full_context(clean_trajs, is_loop=False)

    layer_info = []
    directions = []
    for i in range(n_layers):
        mu_l = loop_states[i].mean(axis=0)
        mu_c = clean_states[i].mean(axis=0)
        diff = mu_l - mu_c
        norm = float(np.linalg.norm(diff)) + 1e-12
        v = diff / norm
        proj_l = loop_states[i] @ v
        proj_c = clean_states[i] @ v
        sep = float(abs(proj_l.mean() - proj_c.mean()) / (np.sqrt(proj_l.var() + proj_c.var()) + 1e-8))
        directions.append(v)
        layer_info.append({
            "layer": i,
            "rel_depth": round(i / max(n_layers - 1, 1), 3),
            "type": "linear_deltanet" if layers[i].is_linear else "full_attn",
            "diff_norm": round(norm, 4),
            "fisher_sep": round(sep, 4),
        })

    meta = {
        "applicable": True,
        "contrast_mode": contrast_mode,
        "contrast_source": contrast_source,
        "n_loop": len(loop_trajs),
        "n_clean": len(clean_trajs),
        "used_synthetic_clean": used_synthetic_clean,
        "exploratory_synthetic_clean": used_synthetic_clean,
        "full_context_chunk_size": chunk_size,
        "tail_pool_tokens": 64,
        "interpretation": "Exploratory contrast: questions, total lengths and styles are not matched; does not establish a repetition-specific causal direction.",
    }
    return directions, layer_info, meta


def _compute_readout_subspace(model, k: int = 32) -> np.ndarray:
    """Top-k right singular basis (k, D) of the LM readout matrix to protect vocabulary logits."""
    lm = getattr(model, "language_model", model)
    if hasattr(lm, "lm_head") and hasattr(lm.lm_head, "weight"):
        w = lm.lm_head.weight
    else:
        w = lm.model.embed_tokens.weight
    wf = np.array(w.astype(mx.float32))  # (V, D)
    # Fast randomized SVD via (D, D) Gram matrix or thin subsample
    rng = np.random.default_rng(42)
    idx = rng.choice(wf.shape[0], size=min(wf.shape[0], 8192), replace=False)
    sub = wf[idx]
    _, _, vh = np.linalg.svd(sub, full_matrices=False)
    return vh[:k].astype(np.float32)  # (k, D)


def select_directional_candidates(dev_results: list[dict], ppl_guard: float = 2.0) -> tuple[dict, dict | None]:
    """
    Pure, unit-testable selection helper separating:
      - diagnostic_candidate: highest composite score among non-control edits (preferring guarded)
      - deployable_candidate: highest composite score among non-control edits that pass ALL constraints
        (d_ppl <= ppl_guard AND d_acc >= 0.0 AND score > 0.0), or None (meaning `no_edit`).
    """
    non_ctrl = [r for r in dev_results if not r["mode"].startswith("random_control")]
    def _sel_score(r):
        return r["d_acc"] - 0.1 * r["d_trunc"] - 0.05 * r["d_rep_loop"] - 0.01 * max(0.0, r["d_ppl"])

    guarded = [r for r in non_ctrl if r["d_ppl"] <= ppl_guard]
    diag_cand = max(guarded if guarded else non_ctrl, key=_sel_score)
    dep_pool = [r for r in non_ctrl if r["d_ppl"] <= ppl_guard and r["d_acc"] >= 0.0 and _sel_score(r) > 0.0]
    dep_cand = max(dep_pool, key=_sel_score) if dep_pool else None
    return diag_cand, dep_cand


def apply_directional_edit(model, bak: WeightBackup, directions: list[np.ndarray], layer_idxs: list[int], mode: str, alpha: float, top_k: int = 64, readout_basis: np.ndarray | None = None, target_fro_norm: float | None = None):
    """
    Closed-form directional edits on mlp.down_proj:
      - 'rank1':           W' = W - alpha * v (v^T W)
      - 'rank1_protected': rank-1 ablation after projecting v orthogonal to top-32 sampled LM readout SVD basis
                           (approximate readout subspace ignoring final RMSNorm; verify logits empirically)
      - 'random_control' / 'random_control_protected': matched null perturbation (if target_fro_norm is given,
                           scales delta W so ||dW_rand||_F == target_fro_norm exactly!)
      - 'sparse':          damp ONLY top-k columns aligned with +v
      - 'asymmetric':      one-sided damp loop-driving columns & boost termination-driving columns
    Returns (nominal_edited_params, actual_changed_bf16_params, total_delta_fro_norm).
    """
    layers = get_layers(model)
    nominal_params = 0
    changed_bf16_params = 0
    deltas = []
    origs = []
    for i in layer_idxs:
        l = layers[i]
        bak.save(l.mlp.down_proj, "weight")
        w = l.mlp.down_proj.weight
        wf = np.array(w.astype(mx.float32))  # (D, D_ff)
        if mode in ("random_control", "random_control_protected"):
            rng = np.random.default_rng(12345 + i)
            v = rng.standard_normal(wf.shape[0]).astype(np.float32)
            v /= (float(np.linalg.norm(v)) + 1e-12)
        else:
            v = directions[i].astype(np.float32)

        if mode in ("rank1_protected", "random_control_protected") and readout_basis is not None:
            v_prot = v - (readout_basis.T @ (readout_basis @ v))
            nrm = float(np.linalg.norm(v_prot))
            if nrm > 1e-8:
                v = v_prot / nrm

        if mode in ("rank1", "rank1_protected", "random_control", "random_control_protected"):
            proj = v @ wf
            dw = -alpha * np.outer(v, proj)
            nominal_params += wf.size
        elif mode == "sparse":
            col_norms = np.linalg.norm(wf, axis=0) + 1e-12
            scores = (v @ wf) / col_norms
            k = min(top_k, wf.shape[1])
            top_cols = np.argsort(np.abs(scores))[-k:]
            dw = np.zeros_like(wf)
            proj_k = v @ wf[:, top_cols]
            dw[:, top_cols] = -alpha * np.outer(v, proj_k)
            nominal_params += k * wf.shape[0]
        elif mode == "asymmetric":
            col_norms = np.linalg.norm(wf, axis=0) + 1e-12
            scores = (v @ wf) / col_norms
            k = min(top_k, wf.shape[1] // 4)
            loop_cols = np.argsort(scores)[-k:]
            term_cols = np.argsort(scores)[:k]
            dw = np.zeros_like(wf)
            dw[:, loop_cols] = wf[:, loop_cols] * (max(0.0, 1.0 - alpha) - 1.0)
            dw[:, term_cols] = wf[:, term_cols] * (0.5 * alpha)
            nominal_params += 2 * k * wf.shape[0]
        else:
            raise ValueError(mode)
        origs.append((i, w, wf))
        deltas.append(dw)

    cur_fro = float(np.sqrt(sum(float(np.sum(d * d)) for d in deltas)))
    scale = (target_fro_norm / cur_fro) if (target_fro_norm is not None and cur_fro > 1e-12) else 1.0
    final_fro = cur_fro * scale
    for (i, w, wf), dw in zip(origs, deltas):
        w_new_mx = mx.array(wf + scale * dw).astype(w.dtype)
        changed_bf16_params += int((w_new_mx != w).sum().item())
        layers[i].mlp.down_proj.weight = w_new_mx
    mx.eval(model.parameters())
    return nominal_params, changed_bf16_params, round(final_fro, 6)


def run_directional_study(tag: str, model_dir: str, dev_n: int = 40, test_n: int = 100, max_tokens: int = 1536, mc_bs: int = 32, mmlu_bs: int = 16, out_dir: str = RESULTS_DIR, contrast_mode: str = "repetition_only"):
    print(f"\n======================================================================", flush=True)
    print(f"  FAMILY 6 (CONTRASTIVE DIRECTIONAL WSP v2): {tag} [max_tokens={max_tokens}, contrast={contrast_mode}]", flush=True)
    print(f"======================================================================", flush=True)
    prov = collect_run_provenance(
        runner_name="directional_wsp",
        model_dirs={"model": model_dir},
        effective_settings={
            "tag": tag, "dev_n": dev_n, "test_n": test_n, "max_tokens": max_tokens,
            "mc_bs": mc_bs, "mmlu_bs": mmlu_bs, "contrast_mode": contrast_mode, "temperature": 0.0,
        },
        include_dataset_manifest=True,
    )
    p = Path(model_dir)
    model, _ = load_model(p, strict=False)
    tokenizer = load_tokenizer(p)
    inv = verify_batch_invariance(model, tokenizer, mc_bs=mc_bs, mmlu_bs=mmlu_bs)
    print(f"Preflight batch invariance verified: {inv}", flush=True)
    n_layers = len(get_layers(model))
    readout_basis = _compute_readout_subspace(model, k=32)

    # 1. Baseline GSM8K-DEV in thinking mode + WT2-DEV guard
    base_dev_gsm = eval_gsm8k_thinking(model, tokenizer, split="dev", limit=dev_n, max_tokens=max_tokens)
    base_dev_wt2 = eval_wikitext2(model, tokenizer, split="dev", num_chunks=10)
    print(f"[DEV BASE THINKING] acc={base_dev_gsm['acc']*100:.1f}% ({base_dev_gsm['correct']}/{base_dev_gsm['n']}) "
          f"| close={base_dev_gsm['close_rate']*100:.1f}% trunc={base_dev_gsm['trunc_rate']*100:.1f}% rep_loop={base_dev_gsm['rep_loop_rate']*100:.1f}% "
          f"| avg_toks={base_dev_gsm['mean_tokens']:.0f} | WT2={base_dev_wt2['ppl']:.3f} ({base_dev_gsm['time']}s)", flush=True)

    # 2. Extract full-context contrastive directions
    directions, layer_info, extract_meta = extract_contrastive_directions(
        model, tokenizer, base_dev_gsm["trajectories"], contrast_mode=contrast_mode
    )
    if not extract_meta.get("applicable", False):
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"directional_{tag}.json")
        with open(out_path, "w") as f:
            json.dump({
                "run_id": prov["run_id"], "tag": tag, "provenance": prov, "batch_invariance": inv,
                "applicable": False, "extraction_meta": extract_meta,
                "dev_baseline": {k: v for k, v in base_dev_gsm.items() if k not in ("flags", "trajectories")},
                "dev_wt2_base": round(base_dev_wt2["ppl"], 4),
            }, f, indent=2)
        print(f"Directional contrast not applicable ({extract_meta['reason']}); saved -> {out_path}", flush=True)
        return

    # Rank mid-to-final layers (rel_depth 0.45..1.00, explicitly INCLUDING final layer L_{N-1}!)
    mid_late = [r for r in layer_info if 0.45 <= r["rel_depth"] <= 1.00]
    mid_late_sorted = sorted(mid_late, key=lambda r: r["fisher_sep"], reverse=True)
    top2_layers = sorted([r["layer"] for r in mid_late_sorted[:2]])
    top4_layers = sorted([r["layer"] for r in mid_late_sorted[:4]])
    fa_late = [r["layer"] for r in mid_late if r["type"] == "full_attn"]
    final1 = [n_layers - 1]
    print(f"  Top mid-final pathology layers by Fisher sep: {[(r['layer'], r['type'][:3], r['fisher_sep']) for r in mid_late_sorted[:6]]}", flush=True)
    print(f"  Target layer sets: final1={final1}, top2={top2_layers}, top4={top4_layers}, fa_late={fa_late}", flush=True)

    # 3. Sweep clean closed-form directional edits on DEV
    grid = [
        ("rank1_final1_prot_a0.8", final1, "rank1_protected", 0.8, 0),
        ("rank1_final1_prot_a1.2", final1, "rank1_protected", 1.2, 0),
        ("rank1_top2_prot_a0.8", top2_layers, "rank1_protected", 0.8, 0),
        ("rank1_top2_a0.8", top2_layers, "rank1", 0.8, 0),
        ("rank1_falate_prot_a1.0", fa_late, "rank1_protected", 1.0, 0),
        ("asym_final1_k64_a0.6", final1, "asymmetric", 0.6, 64),
        ("asym_top2_k64_a0.5", top2_layers, "asymmetric", 0.5, 64),
        ("asym_top4_k64_a0.5", top4_layers, "asymmetric", 0.5, 64),
        ("asym_falate_k64_a0.6", fa_late, "asymmetric", 0.6, 64),
        ("random_ctrl_final1_prot_a0.8", final1, "random_control_protected", 0.8, 0),
    ]

    bak = WeightBackup()
    dev_results = []
    for name, lidxs, mode, alpha, topk in grid:
        if not lidxs:
            continue
        n_nom, n_changed, d_fro = apply_directional_edit(model, bak, directions, lidxs, mode, alpha, topk, readout_basis=readout_basis)
        r_gsm = eval_gsm8k_thinking(model, tokenizer, split="dev", limit=dev_n, max_tokens=max_tokens)
        r_wt2 = eval_wikitext2(model, tokenizer, split="dev", num_chunks=10)
        bak.restore()
        mx.clear_cache()

        d_acc = r_gsm["acc"] - base_dev_gsm["acc"]
        d_trunc = r_gsm["trunc_rate"] - base_dev_gsm["trunc_rate"]
        d_rep = r_gsm["rep_loop_rate"] - base_dev_gsm["rep_loop_rate"]
        d_ppl = r_wt2["ppl"] - base_dev_wt2["ppl"]
        rec = {
            "name": name, "layers": lidxs, "mode": mode, "alpha": alpha, "top_k": topk,
            "edited_params": n_nom, "changed_bf16_params": n_changed, "delta_fro_norm": d_fro,
            "acc": r_gsm["acc"], "d_acc": round(d_acc, 4),
            "close_rate": r_gsm["close_rate"],
            "trunc_rate": r_gsm["trunc_rate"], "d_trunc": round(d_trunc, 4),
            "rep_loop_rate": r_gsm["rep_loop_rate"], "d_rep_loop": round(d_rep, 4),
            "loop_rate": r_gsm["rep_loop_rate"], "mean_tokens": round(r_gsm["mean_tokens"], 1),
            "wt2_ppl": round(r_wt2["ppl"], 4), "d_ppl": round(d_ppl, 4),
        }
        dev_results.append(rec)
        print(f"  {name:28s} ({n_changed:>9,} bf16, dFro={d_fro:.3f}) | acc={r_gsm['acc']*100:5.1f}% ({d_acc*100:+5.1f}%) "
              f"| trunc={r_gsm['trunc_rate']*100:4.1f}% ({d_trunc*100:+5.1f}%) rep={r_gsm['rep_loop_rate']*100:4.1f}% "
              f"| toks={r_gsm['mean_tokens']:5.0f} | WT2={r_wt2['ppl']:6.3f} ({d_ppl:+6.3f})", flush=True)

    # Separate diagnostic vs deployable selection cleanly
    diag_cand, dep_cand = select_directional_candidates(dev_results, ppl_guard=2.0)
    dep_name = dep_cand["name"] if dep_cand is not None else "no_edit"
    print(f"  -> Diagnostic winner: {diag_cand['name']} (DEV d_acc={diag_cand['d_acc']*100:+.1f}%, d_ppl={diag_cand['d_ppl']:+.3f}) | Deployable winner: {dep_name}", flush=True)

    # 4. UNTOUCHED TEST EVALUATION: Baseline + each distinct selected candidate + norm-matched held-out random control!
    print(f"\n--- RUNNING UNTOUCHED TEST SUITE FOR DIRECTIONAL WSP ({tag}) ---", flush=True)
    def eval_all_test():
        g = eval_gsm8k_thinking(model, tokenizer, split="test", limit=test_n, max_tokens=max_tokens)
        arc = eval_mc(model, tokenizer, "arc_challenge", split="test", seq_batch_size=mc_bs)
        mmlu = eval_mmlu_pro(model, tokenizer, split="test", batch_size=mmlu_bs)
        hs = eval_mc(model, tokenizer, "hellaswag", split="test", seq_batch_size=mc_bs)
        wg = eval_winogrande(model, tokenizer, split="test", seq_batch_size=mc_bs)
        wt2 = eval_wikitext2(model, tokenizer, split="test", num_chunks=100)
        return {"gsm8k_think": g, "arc_challenge": arc, "mmlu_pro": mmlu, "hellaswag": hs, "winogrande": wg, "wikitext2": wt2}

    def _compare_test(tb, te):
        return {
            "gsm8k_think": compare_binary_flags(tb["gsm8k_think"]["flags"], te["gsm8k_think"]["flags"]),
            "gsm8k_close_base": tb["gsm8k_think"]["close_rate"],
            "gsm8k_close_edit": te["gsm8k_think"]["close_rate"],
            "gsm8k_trunc_base": tb["gsm8k_think"]["trunc_rate"],
            "gsm8k_trunc_edit": te["gsm8k_think"]["trunc_rate"],
            "gsm8k_rep_loop_base": tb["gsm8k_think"]["rep_loop_rate"],
            "gsm8k_rep_loop_edit": te["gsm8k_think"]["rep_loop_rate"],
            "gsm8k_toks_base": round(tb["gsm8k_think"]["mean_tokens"], 1),
            "gsm8k_toks_edit": round(te["gsm8k_think"]["mean_tokens"], 1),
            "arc_challenge": compare_binary_flags(tb["arc_challenge"]["flags_norm"], te["arc_challenge"]["flags_norm"]),
            "mmlu_pro": compare_binary_flags(tb["mmlu_pro"]["flags"], te["mmlu_pro"]["flags"]),
            "hellaswag": compare_binary_flags(tb["hellaswag"]["flags_norm"], te["hellaswag"]["flags_norm"]),
            "winogrande": compare_binary_flags(tb["winogrande"]["flags"], te["winogrande"]["flags"]),
            "cross_task_3472": compare_binary_flags(
                tb["arc_challenge"]["flags_norm"] + tb["mmlu_pro"]["flags"] + tb["hellaswag"]["flags_norm"] + tb["winogrande"]["flags"],
                te["arc_challenge"]["flags_norm"] + te["mmlu_pro"]["flags"] + te["hellaswag"]["flags_norm"] + te["winogrande"]["flags"],
            ),
            "wikitext2": compare_chunk_nlls(tb["wikitext2"]["chunk_nlls"], te["wikitext2"]["chunk_nlls"]),
        }

    t_base = eval_all_test()
    print(f"[TEST BASE] GSM8K_think={t_base['gsm8k_think']['acc']*100:.1f}% (close={t_base['gsm8k_think']['close_rate']*100:.1f}%, trunc={t_base['gsm8k_think']['trunc_rate']*100:.1f}%, rep={t_base['gsm8k_think']['rep_loop_rate']*100:.1f}%, avg_toks={t_base['gsm8k_think']['mean_tokens']:.0f}) "
          f"| ARC={t_base['arc_challenge']['acc_norm']*100:.2f} MMLU={t_base['mmlu_pro']['acc']*100:.2f} HS={t_base['hellaswag']['acc_norm']*100:.2f} WG={t_base['winogrande']['acc']*100:.2f} "
          f"| WT2={t_base['wikitext2']['ppl']:.4f}", flush=True)

    # Evaluate each distinct candidate ONCE (cache by name; no_edit reuses t_base without redundant inference!)
    eval_cache = {"no_edit": t_base}
    comp_by_id = {"no_edit": _compare_test(t_base, t_base)}
    cands_to_run = [diag_cand]
    if dep_cand is not None and dep_cand["name"] != diag_cand["name"]:
        cands_to_run.append(dep_cand)

    for cand in cands_to_run:
        apply_directional_edit(model, bak, directions, cand["layers"], cand["mode"], cand["alpha"], cand["top_k"], readout_basis=readout_basis)
        te = eval_all_test()
        bak.restore()
        mx.clear_cache()
        eval_cache[cand["name"]] = te
        comp_by_id[cand["name"]] = _compare_test(t_base, te)
        gt = comp_by_id[cand["name"]]["gsm8k_think"]
        ct = comp_by_id[cand["name"]]["cross_task_3472"]
        wt = comp_by_id[cand["name"]]["wikitext2"]
        print(f"[TEST EDIT] {cand['name']}: GSM8K_think={gt['new_acc']*100:.1f}% ({gt['delta_acc']*100:+.1f}%, p={gt['mcnemar_p']:.4f}) | Cross-Task={ct['delta_acc']*100:+.2f}% (p={ct['mcnemar_p']:.4f}) | WT2={wt['delta_ppl']:+.4f} (z={wt['paired_z']:+.2f})", flush=True)

    # Norm-matched held-out random control (matches diagnostic winner's exact layers, readout projection, and Frobenius ||dW||!)
    rand_mode = "random_control_protected" if "protected" in diag_cand["mode"] else "random_control"
    rand_id = f"random_matched_to_{diag_cand['name']}"
    _, rand_bf16, rand_fro = apply_directional_edit(
        model, bak, directions, diag_cand["layers"], rand_mode, diag_cand["alpha"], 0,
        readout_basis=readout_basis, target_fro_norm=diag_cand["delta_fro_norm"],
    )
    t_rand = eval_all_test()
    bak.restore()
    mx.clear_cache()
    eval_cache[rand_id] = t_rand
    comp_by_id[rand_id] = _compare_test(t_base, t_rand)
    print(f"[TEST RAND] {rand_id} (dFro={rand_fro:.3f}): GSM8K_think={comp_by_id[rand_id]['gsm8k_think']['delta_acc']*100:+.1f}% | Cross-Task={comp_by_id[rand_id]['cross_task_3472']['delta_acc']*100:+.2f}% | WT2={comp_by_id[rand_id]['wikitext2']['delta_ppl']:+.4f}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"directional_{tag}.json")
    with open(out_path, "w") as f:
        json.dump({
            "run_id": prov["run_id"],
            "tag": tag, "model_dir": model_dir,
            "applicable": True,
            "provenance": prov,
            "batch_invariance": inv,
            "extraction_meta": extract_meta,
            "layer_pathology_profile": layer_info,
            "dev_baseline": {k: v for k, v in base_dev_gsm.items() if k not in ("flags", "trajectories")},
            "dev_wt2_base": round(base_dev_wt2["ppl"], 4),
            "dev_grid": dev_results,
            "diagnostic_candidate": diag_cand,
            "deployable_candidate": dep_cand if dep_cand is not None else {"name": "no_edit"},
            "random_control_id": rand_id,
            "test_comparisons_by_candidate": comp_by_id,
            # Backward-compatible aliases explicitly pointing to diagnostic winner
            "selected": diag_cand,
            "deployable_selected": dep_name,
            "test_comparison": comp_by_id[diag_cand["name"]],
        }, f, indent=2)

    art_dir = os.path.join(out_dir, "artifacts")
    os.makedirs(art_dir, exist_ok=True)
    np.savez_compressed(os.path.join(art_dir, f"directional_{tag}_directions.npz"), directions=np.stack(directions, axis=0))
    raw_path = os.path.join(art_dir, f"directional_{tag}_raw.json")
    def _pack_flags(te):
        return {
            "gsm8k_think": te["gsm8k_think"]["flags"],
            "arc_challenge": te["arc_challenge"]["flags_norm"],
            "mmlu_pro": te["mmlu_pro"]["flags"],
            "hellaswag": te["hellaswag"]["flags_norm"],
            "winogrande": te["winogrande"]["flags"],
            "wt2_chunk_nlls": te["wikitext2"]["chunk_nlls"],
        }
    with open(raw_path, "w") as f:
        json.dump({
            "run_id": prov["run_id"], "tag": tag, "provenance": prov,
            "extraction_meta": extract_meta,
            "dev_base_trajectories": base_dev_gsm["trajectories"],
            "flags_by_candidate": {cid: _pack_flags(te) for cid, te in eval_cache.items()},
            "gsm8k_trajectories_by_candidate": {cid: te["gsm8k_think"]["trajectories"] for cid, te in eval_cache.items()},
        }, f, indent=2)
    print(f"Saved directional WSP report -> {out_path} (raw artifacts -> {raw_path})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dev-n", type=int, default=40)
    ap.add_argument("--test-n", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--mc-bs", type=int, default=32)
    ap.add_argument("--mmlu-bs", type=int, default=16)
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    ap.add_argument("--contrast-mode", default="repetition_only", choices=["repetition_only", "termination_budget"])
    args = ap.parse_args()
    ensure_all_benchmarks()
    run_directional_study(args.tag, args.model_dir, args.dev_n, args.test_n, args.max_tokens, args.mc_bs, args.mmlu_bs, out_dir=args.out_dir, contrast_mode=args.contrast_mode)
