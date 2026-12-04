"""
Standardized, depth-normalized Weight-Space Programming (WSP) intervention library
for Qwen3.5 hybrid models (0.8B -> 2B -> 4B -> 9B -> 27B) in native MLX.

All interventions are defined by relative depth (0.0 -> 1.0) so every edit maps
apples-to-apples across models with different layer counts!

5 Families:
  1. residual_gain : Scaling MLP (down_proj), Full-Attn (o_proj), and DeltaNet (out_proj)
                     across depth quartiles (Q1, Q2, Q3, Q4) and all layers.
  2. attn_decay    : Full-Attention q_norm temperature scaling AND GatedDeltaNet A_log / dt_bias
                     memory-retention decay shifts.
  3. spectral      : LASER truncated SVD (keep=0.75, 0.88) and smooth norm-preserving spectral
                     re-weighting (S^0.94, S^1.06) on late-quartile (Q3+Q4) MLP / Full-Attn / DeltaNet.
  4. rys           : Period-aligned layer recirculation (repeating contiguous 4-layer hybrid blocks
                     preserving the 3:1 DeltaNet:FullAttn cycle).
  5. task_vector   : Base + alpha * (Instruct - Base) scaling globally and per module type
                     (DeltaNet vs Full-Attn vs MLP).
"""
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask, create_ssm_mask


def get_layers(model):
    lm = getattr(model, "language_model", model)
    return lm.model.layers


def depth_band_indices(n_layers: int, lo: float, hi: float) -> list[int]:
    """Layers whose normalized depth i/(n-1) falls in [lo, hi]."""
    if n_layers <= 1:
        return [0]
    return [i for i in range(n_layers) if lo <= (i / (n_layers - 1)) <= hi]


class WeightBackup:
    """Clean, exact backup/restore of modified MLX parameter arrays."""
    def __init__(self):
        self._saved = []  # list of (obj, attr, orig_mx_array)
        self._seen = set()

    def save(self, obj, attr: str):
        key = (id(obj), attr)
        if key not in self._seen:
            self._seen.add(key)
            val = getattr(obj, attr)
            mx.eval(val)
            self._saved.append((obj, attr, mx.array(val)))

    def restore(self):
        for obj, attr, orig in self._saved:
            setattr(obj, attr, orig)
        mx.eval(*[orig for _, _, orig in self._saved])
        self._saved.clear()
        self._seen.clear()


def _svd_edit_mx(w: mx.array, mode: str, val: float) -> mx.array:
    """Exact CPU FP32 SVD edit returning MLX array in original dtype."""
    orig_dtype = w.dtype
    wf = np.array(w.astype(mx.float32))
    U, S, Vh = np.linalg.svd(wf, full_matrices=False)
    if mode == "trunc":
        k = max(1, int(round(len(S) * val)))
        recon = (U[:, :k] * S[:k][None, :]) @ Vh[:k, :]
    elif mode == "sharp":
        S_new = np.power(np.maximum(S, 1e-12), val)
        S_new = S_new * (np.linalg.norm(S) / (np.linalg.norm(S_new) + 1e-12))
        recon = (U * S_new[None, :]) @ Vh
    else:
        raise ValueError(mode)
    out = mx.array(recon).astype(orig_dtype)
    mx.eval(out)
    return out


def build_single_model_interventions(model) -> list[dict]:
    """
    Returns a standardized list of intervention specs for a single model:
      {"family": str, "name": str, "apply": callable(model, backup), "is_rys": bool, ...}
    Every model size receives the EXACT same standardized grid!
    """
    layers = get_layers(model)
    n = len(layers)
    q1 = depth_band_indices(n, 0.00, 0.25)
    q2 = depth_band_indices(n, 0.25, 0.50)
    q3 = depth_band_indices(n, 0.50, 0.75)
    q4 = depth_band_indices(n, 0.75, 1.00)
    late = depth_band_indices(n, 0.55, 0.95)
    all_l = list(range(n))

    lin_all = [i for i in all_l if layers[i].is_linear]
    fa_all = [i for i in all_l if not layers[i].is_linear]
    lin_late = [i for i in late if layers[i].is_linear]
    fa_late = [i for i in late if not layers[i].is_linear]

    specs = []

    def add_scale(family, name, layer_idxs, target_type, scale):
        def _apply(m, bak: WeightBackup):
            ls = get_layers(m)
            for i in layer_idxs:
                l = ls[i]
                if target_type == "mlp_down":
                    bak.save(l.mlp.down_proj, "weight")
                    l.mlp.down_proj.weight = (l.mlp.down_proj.weight * scale).astype(l.mlp.down_proj.weight.dtype)
                elif target_type == "full_o" and not l.is_linear:
                    bak.save(l.self_attn.o_proj, "weight")
                    l.self_attn.o_proj.weight = (l.self_attn.o_proj.weight * scale).astype(l.self_attn.o_proj.weight.dtype)
                elif target_type == "deltanet_out" and l.is_linear:
                    bak.save(l.linear_attn.out_proj, "weight")
                    l.linear_attn.out_proj.weight = (l.linear_attn.out_proj.weight * scale).astype(l.linear_attn.out_proj.weight.dtype)
                elif target_type == "q_norm" and not l.is_linear:
                    bak.save(l.self_attn.q_norm, "weight")
                    l.self_attn.q_norm.weight = (l.self_attn.q_norm.weight * scale).astype(l.self_attn.q_norm.weight.dtype)
                elif target_type == "final_norm":
                    lm = getattr(m, "language_model", m)
                    bak.save(lm.model.norm, "weight")
                    lm.model.norm.weight = (lm.model.norm.weight * scale).astype(lm.model.norm.weight.dtype)
            mx.eval(m.parameters())
        specs.append({"family": family, "name": name, "apply": _apply, "is_rys": False})

    def add_deltanet_decay_shift(name, layer_idxs, delta_a_log: float):
        """Shifts GatedDeltaNet A_log (negative shift -> slower decay / longer memory; positive -> faster forgetting)."""
        def _apply(m, bak: WeightBackup):
            ls = get_layers(m)
            for i in layer_idxs:
                l = ls[i]
                if l.is_linear:
                    bak.save(l.linear_attn, "A_log")
                    l.linear_attn.A_log = l.linear_attn.A_log + delta_a_log
            mx.eval(m.parameters())
        specs.append({"family": "attn_decay", "name": name, "apply": _apply, "is_rys": False})

    def add_svd(name, layer_idxs, target_type, mode, val):
        def _apply(m, bak: WeightBackup):
            ls = get_layers(m)
            for i in layer_idxs:
                l = ls[i]
                if target_type == "mlp_down":
                    bak.save(l.mlp.down_proj, "weight")
                    l.mlp.down_proj.weight = _svd_edit_mx(l.mlp.down_proj.weight, mode, val)
                elif target_type == "full_o" and not l.is_linear:
                    bak.save(l.self_attn.o_proj, "weight")
                    l.self_attn.o_proj.weight = _svd_edit_mx(l.self_attn.o_proj.weight, mode, val)
                elif target_type == "deltanet_out" and l.is_linear:
                    bak.save(l.linear_attn.out_proj, "weight")
                    l.linear_attn.out_proj.weight = _svd_edit_mx(l.linear_attn.out_proj.weight, mode, val)
            mx.eval(m.parameters())
        specs.append({"family": "spectral", "name": name, "apply": _apply, "is_rys": False})

    # --- Family 1: Residual Branch Gain Surgery (MLP, Full-Attn, DeltaNet) ---
    for sc in [0.92, 1.08, 1.15]:
        add_scale("residual_gain", f"mlp_late_x{sc:.2f}", late, "mlp_down", sc)
    for sc in [0.94, 1.08]:
        add_scale("residual_gain", f"mlp_all_x{sc:.2f}", all_l, "mlp_down", sc)
    for bname, bidxs in [("late", late), ("all", all_l)]:
        for sc in [0.90, 1.10]:
            add_scale("residual_gain", f"full_attn_{bname}_x{sc:.2f}", bidxs, "full_o", sc)
            add_scale("residual_gain", f"deltanet_{bname}_x{sc:.2f}", bidxs, "deltanet_out", sc)
    for sc in [0.92, 1.08]:
        add_scale("residual_gain", f"final_norm_x{sc:.2f}", [0], "final_norm", sc)

    # --- Family 2: Attention Temperature (q_norm) & DeltaNet Memory-Decay (A_log) ---
    for sc in [0.85, 0.92, 1.08, 1.15]:
        add_scale("attn_decay", f"q_norm_all_x{sc:.2f}", fa_all, "q_norm", sc)
    for shift in [-0.25, -0.10, +0.10, +0.25]:
        add_deltanet_decay_shift(f"deltanet_Alog_all_{shift:+.2f}", lin_all, shift)

    # --- Family 3: Spectral Surgery (LASER truncated SVD & smooth S^p re-weighting) ---
    q4_fa = [i for i in q4 if not layers[i].is_linear]
    q4_lin = [i for i in q4 if layers[i].is_linear]
    for keep in [0.75, 0.88]:
        add_svd(f"LASER_mlp_Q4_k{keep:.2f}", q4, "mlp_down", "trunc", keep)
    add_svd("LASER_full_Q4_k0.80", q4_fa, "full_o", "trunc", 0.80)
    add_svd("LASER_deltanet_Q4_k0.80", q4_lin, "deltanet_out", "trunc", 0.80)
    for pwr in [0.94, 1.06]:
        add_svd(f"SPEC_mlp_Q4_p{pwr:.2f}", q4, "mlp_down", "sharp", pwr)
    add_svd("SPEC_deltanet_Q4_p0.94", q4_lin, "deltanet_out", "sharp", 0.94)

    # --- Family 4: Period-Aligned Layer Recirculation (RYS) ---
    period = 4
    n_blocks = n // period
    if n_blocks >= 4:
        mid_b = n_blocks // 2
        candidates_rys = [
            (f"RYS_blk{mid_b-1}", (mid_b - 1) * period, mid_b * period - 1),
            (f"RYS_blk{mid_b}", mid_b * period, (mid_b + 1) * period - 1),
            (f"RYS_blk{mid_b-1}_{mid_b}", (mid_b - 1) * period, (mid_b + 1) * period - 1),
        ]
        for rname, ls, le in candidates_rys:
            specs.append({
                "family": "rys",
                "name": f"{rname}_L{ls}_{le}",
                "loop_start": ls,
                "loop_end": le,
                "is_rys": True,
            })

    return specs


class RYSContext:
    """Temporarily patches Qwen3_5TextModel.__call__ to loop layers [loop_start..loop_end] once."""
    def __init__(self, model, loop_start: int, loop_end: int):
        self.lm = getattr(model, "language_model", model)
        self.inner = self.lm.model
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.orig_call = None

    def __enter__(self):
        inner = self.inner
        ls, le = self.loop_start, self.loop_end
        n = len(inner.layers)
        seq = list(range(0, le + 1)) + list(range(ls, n))
        self.orig_call = type(inner).__call__

        def rys_call(self_inner, inputs, cache=None, input_embeddings=None):
            h = input_embeddings if input_embeddings is not None else self_inner.embed_tokens(inputs)
            if cache is None:
                cache_list = [None] * len(seq)
            else:
                # For RYS generation with cache, allocate fresh per-step cache slots if needed
                cache_list = cache
            fa_mask = create_attention_mask(h, cache_list[self_inner.fa_idx] if cache_list else None)
            ssm_mask = create_ssm_mask(h, cache_list[self_inner.ssm_idx] if cache_list else None)
            for step_i, layer_i in enumerate(seq):
                layer = self_inner.layers[layer_i]
                mask = ssm_mask if layer.is_linear else fa_mask
                c = cache_list[step_i] if step_i < len(cache_list) else None
                h = layer(h, mask=mask, cache=c)
            return self_inner.norm(h)

        # Bind only on this instance's class temporarily (restored cleanly in __exit__)
        type(inner).__call__ = rys_call
        # Also patch make_cache so GSM8K generation works with RYS!
        self.orig_make_cache = self.lm.make_cache
        from mlx_lm.models.cache import ArraysCache, KVCache
        self.lm.make_cache = lambda: [ArraysCache(size=2) if inner.layers[li].is_linear else KVCache() for li in seq]
        return self

    def __exit__(self, *args):
        type(self.inner).__call__ = self.orig_call
        self.lm.make_cache = self.orig_make_cache


def apply_task_vector_scaling(inst_model, base_weights: dict, inst_weights: dict, alpha_lin: float, alpha_fa: float, alpha_mlp: float, alpha_other: float = 1.0):
    """
    Sets inst_model parameters to W_base + alpha_type * (W_inst - W_base) per module type!
    """
    updates = []
    for k, iw in inst_weights.items():
        if k not in base_weights or base_weights[k].shape != iw.shape:
            updates.append((k, iw))
            continue
        bw = base_weights[k]
        if "linear_attn." in k:
            a = alpha_lin
        elif "self_attn." in k:
            a = alpha_fa
        elif ".mlp." in k:
            a = alpha_mlp
        else:
            a = alpha_other
        if abs(a - 1.0) < 1e-6:
            updates.append((k, iw))
        else:
            w_new = (bw.astype(mx.float32) + a * (iw.astype(mx.float32) - bw.astype(mx.float32))).astype(iw.dtype)
            mx.eval(w_new)
            updates.append((k, w_new))
    inst_model.update(tree_unflatten(updates))
    mx.eval(inst_model.parameters())
    mx.clear_cache()


def save_weight_chunks(model, cache_dir: str, prefix: str, n_chunks: int = 6):
    """Save sanitized MLX model parameters into n_chunks safetensors files for low-RAM Task-Vector scaling."""
    import os
    os.makedirs(cache_dir, exist_ok=True)
    flat = sorted(tree_flatten(model.parameters()), key=lambda kv: kv[0])
    step = max(1, (len(flat) + n_chunks - 1) // n_chunks)
    paths = []
    for ci in range(n_chunks):
        sub = dict(flat[ci * step : (ci + 1) * step])
        if not sub:
            continue
        p = os.path.join(cache_dir, f"{prefix}_{ci}.safetensors")
        mx.save_safetensors(p, sub)
        paths.append(p)
    return len(paths)


def compute_diff_from_chunks(cache_dir: str, n_chunks: int) -> dict:
    """Compute exact Base->Instruct relative ||dW||/||W|| stats chunk-by-chunk with minimal RAM."""
    import os
    buckets = {"linear_deltanet": [], "full_attn": [], "mlp": [], "norms": [], "embeddings": [], "other": []}
    per_layer = {}
    for ci in range(n_chunks):
        b_map = mx.load(os.path.join(cache_dir, f"base_{ci}.safetensors"))
        i_map = mx.load(os.path.join(cache_dir, f"inst_{ci}.safetensors"))
        for k, bw in b_map.items():
            if k not in i_map or bw.shape != i_map[k].shape:
                continue
            iw = i_map[k]
            diff = iw.astype(mx.float32) - bw.astype(mx.float32)
            rel = mx.sqrt((diff * diff).sum()) / (mx.sqrt((bw.astype(mx.float32) ** 2).sum()) + 1e-12)
            mx.eval(rel)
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
        del b_map, i_map
        mx.clear_cache()
    summary = {k: round(float(np.mean(v)), 5) for k, v in buckets.items() if v}
    layer_summary = [
        {
            "layer": li,
            "deltanet_rel_diff": round(float(np.mean(per_layer[li]["linear_deltanet"])), 5) if per_layer[li]["linear_deltanet"] else None,
            "full_attn_rel_diff": round(float(np.mean(per_layer[li]["full_attn"])), 5) if per_layer[li]["full_attn"] else None,
            "mlp_rel_diff": round(float(np.mean(per_layer[li]["mlp"])), 5) if per_layer[li]["mlp"] else None,
        }
        for li in sorted(per_layer.keys())
    ]
    return {"by_module": summary, "by_layer": layer_summary}


def apply_task_vector_scaling_chunked(inst_model, cache_dir: str, n_chunks: int, alpha_lin: float, alpha_fa: float, alpha_mlp: float, alpha_other: float = 1.0):
    """Low-RAM Task-Vector scaling streaming 1 chunk (~3 GB on 9B) at a time from disk."""
    import os
    for ci in range(n_chunks):
        b_map = mx.load(os.path.join(cache_dir, f"base_{ci}.safetensors"))
        i_map = mx.load(os.path.join(cache_dir, f"inst_{ci}.safetensors"))
        updates = []
        for k, iw in i_map.items():
            if k not in b_map or b_map[k].shape != iw.shape:
                updates.append((k, iw))
                continue
            if "linear_attn." in k:
                a = alpha_lin
            elif "self_attn." in k:
                a = alpha_fa
            elif ".mlp." in k:
                a = alpha_mlp
            else:
                a = alpha_other
            if abs(a - 1.0) < 1e-6:
                mx.eval(iw)
                updates.append((k, iw))
            else:
                bw = b_map[k]
                w_new = (bw.astype(mx.float32) + a * (iw.astype(mx.float32) - bw.astype(mx.float32))).astype(iw.dtype)
                mx.eval(w_new)
                updates.append((k, w_new))
        inst_model.update(tree_unflatten(updates))
        del b_map, i_map, updates
        mx.clear_cache()
    mx.eval(inst_model.parameters())
    mx.clear_cache()
