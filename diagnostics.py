"""
Pre-edit structural, spectral, residual-stream, and Base->Instruct weight-diff telemetry
for Qwen3.5 scaling studies across normalized depth (0.0 -> 1.0).
"""
import math, time
import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask, create_ssm_mask


def _effective_rank_np(w_np: np.ndarray) -> dict:
    """Fast exact Gram spectrum (eigvalsh on min(m, n) x min(m, n)) in FP64."""
    w = w_np.astype(np.float32)
    m, n = w.shape
    g = (w @ w.T) if m <= n else (w.T @ w)
    evals = np.linalg.eigvalsh(g.astype(np.float64))[::-1]
    evals = np.clip(evals, 0.0, None)
    total = float(evals.sum()) + 1e-12
    p = evals / total
    ent = float(-(p * np.log(p + 1e-12)).sum())
    erank = math.exp(ent)
    cum = np.cumsum(evals) / total
    r90 = int((cum < 0.90).sum()) + 1
    r99 = int((cum < 0.99).sum()) + 1
    return {
        "min_dim": int(min(m, n)),
        "erank": round(erank, 1),
        "erank_frac": round(erank / min(m, n), 4),
        "r90_frac": round(r90 / min(m, n), 4),
        "r99_frac": round(r99 / min(m, n), 4),
        "top1_frac": round(float(evals[0] / total), 5),
        "fro": round(math.sqrt(total), 3),
    }


def profile_model_structure(model, tokenizer, sample_texts=None) -> dict:
    """
    Computes pre-edit structural predictors across all layers:
      - Layer type (linear GatedDeltaNet vs full GatedAttention)
      - Residual stream cos(h_in, h_out), ||dAttn||/||h||, ||dMLP||/||h||
      - Norm weight stats (mean, std, max/median ratio)
      - GatedDeltaNet A_log & dt_bias stats
      - Sampled spectral stats (8 evenly spaced layers covering depth 0..1)
    """
    t0 = time.time()
    lm = getattr(model, "language_model", model)
    inner = lm.model
    layers = inner.layers
    n_layers = len(layers)

    if sample_texts is None:
        sample_texts = [
            "Question: A store sells apples for $2 and oranges for $3. Maria buys 5 apples and 4 oranges. Total cost is 5*2 + 4*3 = 22.",
            "Superconductivity occurs below a critical temperature when electrical resistance drops to zero and magnetic fields are expelled via the Meissner effect.",
            "def binary_search(arr, x):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == x: return mid\n        elif arr[mid] < x: lo = mid + 1\n        else: hi = mid - 1\n    return -1\n",
        ]

    # 1. Residual-stream profiling
    cos_acc = [[] for _ in range(n_layers)]
    attn_rat = [[] for _ in range(n_layers)]
    mlp_rat = [[] for _ in range(n_layers)]
    h_norms = [[] for _ in range(n_layers)]

    for text in sample_texts:
        ids = mx.array([tokenizer.encode(text, add_special_tokens=True)], dtype=mx.int32)
        h = inner.embed_tokens(ids)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)
        for i, layer in enumerate(layers):
            h_in = h.astype(mx.float32)
            h_in_n = mx.sqrt((h_in * h_in).sum(axis=-1) + 1e-12)
            if layer.is_linear:
                d_a = layer.linear_attn(layer.input_layernorm(h), ssm_mask, None)
            else:
                d_a = layer.self_attn(layer.input_layernorm(h), fa_mask, None)
            h_mid = h + d_a
            d_m = layer.mlp(layer.post_attention_layernorm(h_mid))
            h_out_raw = h_mid + d_m
            h_out = h_out_raw.astype(mx.float32)

            da_n = mx.sqrt((d_a.astype(mx.float32) ** 2).sum(axis=-1) + 1e-12)
            dm_n = mx.sqrt((d_m.astype(mx.float32) ** 2).sum(axis=-1) + 1e-12)
            hm_n = mx.sqrt((h_mid.astype(mx.float32) ** 2).sum(axis=-1) + 1e-12)
            ho_n = mx.sqrt((h_out * h_out).sum(axis=-1) + 1e-12)
            cos = ((h_in * h_out).sum(axis=-1) / (h_in_n * ho_n + 1e-12)).mean()
            r_a = (da_n / (h_in_n + 1e-12)).mean()
            r_m = (dm_n / (hm_n + 1e-12)).mean()
            hn = ho_n.mean()
            mx.eval(cos, r_a, r_m, hn)
            cos_acc[i].append(float(cos.item()))
            attn_rat[i].append(float(r_a.item()))
            mlp_rat[i].append(float(r_m.item()))
            h_norms[i].append(float(hn.item()))
            h = h_out_raw

    # 2. Spectral audit on 8 evenly spaced layers (always including first, last linear, last full)
    spec_idxs = sorted(set(
        [int(round(k * (n_layers - 1) / 7)) for k in range(8)]
        + [n_layers - 2, n_layers - 1]
    ))

    layer_rows = []
    for i, layer in enumerate(layers):
        row = {
            "layer": i,
            "rel_depth": round(i / max(n_layers - 1, 1), 3),
            "type": "linear_deltanet" if layer.is_linear else "full_attn",
            "cos_in_out": round(float(np.mean(cos_acc[i])), 4),
            "d_attn_ratio": round(float(np.mean(attn_rat[i])), 4),
            "d_mlp_ratio": round(float(np.mean(mlp_rat[i])), 4),
            "h_out_norm": round(float(np.mean(h_norms[i])), 2),
        }
        in_w = np.array(layer.input_layernorm.weight.astype(mx.float32))
        pa_w = np.array(layer.post_attention_layernorm.weight.astype(mx.float32))
        row["in_ln_mean"] = round(float(np.abs(in_w).mean()), 4)
        row["pa_ln_mean"] = round(float(np.abs(pa_w).mean()), 4)

        if layer.is_linear:
            alog = np.array(layer.linear_attn.A_log.astype(mx.float32))
            dtb = np.array(layer.linear_attn.dt_bias.astype(mx.float32))
            row["A_log_mean"] = round(float(alog.mean()), 4)
            row["dt_bias_mean"] = round(float(dtb.mean()), 4)
        else:
            qn = np.array(layer.self_attn.q_norm.weight.astype(mx.float32))
            kn = np.array(layer.self_attn.k_norm.weight.astype(mx.float32))
            row["q_norm_mean"] = round(float(np.abs(qn).mean()), 4)
            row["q_norm_std"] = round(float(qn.std()), 4)
            row["k_norm_mean"] = round(float(np.abs(kn).mean()), 4)

        if i in spec_idxs:
            row["mlp_down_spec"] = _effective_rank_np(np.array(layer.mlp.down_proj.weight.astype(mx.float32)))
            if layer.is_linear:
                row["attn_out_spec"] = _effective_rank_np(np.array(layer.linear_attn.out_proj.weight.astype(mx.float32)))
            else:
                row["attn_out_spec"] = _effective_rank_np(np.array(layer.self_attn.o_proj.weight.astype(mx.float32)))
        layer_rows.append(row)

    # Aggregate summary predictors for scaling plots
    mlp_eranks = [r["mlp_down_spec"]["erank_frac"] for r in layer_rows if "mlp_down_spec" in r]
    lin_eranks = [r["attn_out_spec"]["erank_frac"] for r in layer_rows if "attn_out_spec" in r and r["type"] == "linear_deltanet"]
    fa_eranks = [r["attn_out_spec"]["erank_frac"] for r in layer_rows if "attn_out_spec" in r and r["type"] == "full_attn"]
    late_cos = [r["cos_in_out"] for r in layer_rows if 0.5 <= r["rel_depth"] <= 0.9]

    return {
        "num_layers": n_layers,
        "hidden_size": int(lm.args.hidden_size),
        "intermediate_size": int(lm.args.intermediate_size),
        "num_linear_layers": sum(1 for l in layers if l.is_linear),
        "num_full_attn_layers": sum(1 for l in layers if not l.is_linear),
        "summary": {
            "mean_mlp_down_erank_frac": round(float(np.mean(mlp_eranks)), 4) if mlp_eranks else None,
            "mean_deltanet_out_erank_frac": round(float(np.mean(lin_eranks)), 4) if lin_eranks else None,
            "mean_fullattn_out_erank_frac": round(float(np.mean(fa_eranks)), 4) if fa_eranks else None,
            "mean_late_plateau_cos": round(float(np.mean(late_cos)), 4) if late_cos else None,
        },
        "layers": layer_rows,
        "time": round(time.time() - t0, 2),
    }


def compute_base_to_instruct_diff(base_model, inst_model) -> dict:
    """
    Measures exact ||W_inst - W_base|| / ||W_base|| across layer depth and module type
    (GatedDeltaNet vs FullAttention vs MLP vs Norms vs Embeddings).
    """
    from mlx.utils import tree_flatten
    b_map = dict(tree_flatten(base_model.parameters()))
    i_map = dict(tree_flatten(inst_model.parameters()))

    buckets = {
        "linear_deltanet": [],
        "full_attn": [],
        "mlp": [],
        "norms": [],
        "embeddings": [],
        "other": [],
    }
    per_layer = {}

    for k, bw in b_map.items():
        if k not in i_map:
            continue
        iw = i_map[k]
        if bw.shape != iw.shape:
            continue
        diff = (iw.astype(mx.float32) - bw.astype(mx.float32))
        d_norm = mx.sqrt((diff * diff).sum())
        b_norm = mx.sqrt((bw.astype(mx.float32) ** 2).sum()) + 1e-12
        rel = d_norm / b_norm
        mx.eval(rel, d_norm)
        rval = float(rel.item())

        if "linear_attn." in k:
            cat = "linear_deltanet"
        elif "self_attn." in k:
            cat = "full_attn"
        elif ".mlp." in k:
            cat = "mlp"
        elif "layernorm" in k or k.endswith(".norm.weight"):
            cat = "norms"
        elif "embed_tokens" in k or "lm_head" in k:
            cat = "embeddings"
        else:
            cat = "other"
        buckets[cat].append(rval)

        if ".layers." in k:
            parts = k.split(".")
            li = int(parts[parts.index("layers") + 1])
            per_layer.setdefault(li, {"linear_deltanet": [], "full_attn": [], "mlp": []})
            if cat in per_layer[li]:
                per_layer[li][cat].append(rval)

    summary = {k: round(float(np.mean(v)), 5) for k, v in buckets.items() if v}
    layer_summary = []
    for li in sorted(per_layer.keys()):
        d = per_layer[li]
        layer_summary.append({
            "layer": li,
            "deltanet_rel_diff": round(float(np.mean(d["linear_deltanet"])), 5) if d["linear_deltanet"] else None,
            "full_attn_rel_diff": round(float(np.mean(d["full_attn"])), 5) if d["full_attn"] else None,
            "mlp_rel_diff": round(float(np.mean(d["mlp"])), 5) if d["mlp"] else None,
        })
    return {"by_module": summary, "by_layer": layer_summary}
