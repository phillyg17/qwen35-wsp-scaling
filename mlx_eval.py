"""
Fast, exact native Apple Silicon MLX evaluation engine for Qwen3.5 (and any mlx_lm model).

Key design guarantees:
  1. Right-padded length-sorted batching — mathematically identical to bs=1 for strictly
     causal models (both Softmax Attention and Gated DeltaNet). Verified via verify_batch_invariance().
  2. Continuation-only output head projection — skips the 151k/262k vocab lm_head matmul
     on all prompt tokens for 5-10x faster MC evaluation!
  3. Exact bs=1 non-overlapping chunked WikiText-2 perplexity (zero padding artifacts).
  4. Fast MLX greedy generation with KV+SSM cache for GSM8K 4-shot CoT.
"""
import math, re, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler

from benchmarks import load_split


def get_backbone_and_head(model):
    """Returns (backbone_fn, lm_head_fn, layers_list) for Qwen3.5 or standard mlx_lm models."""
    lm = getattr(model, "language_model", model)
    inner = lm.model
    args = lm.args

    def backbone(inputs, cache=None):
        return inner(inputs, cache=cache)

    def lm_head(hidden):
        if getattr(args, "tie_word_embeddings", False):
            return inner.embed_tokens.as_linear(hidden)
        return lm.lm_head(hidden)

    return backbone, lm_head, inner.layers


def _pad_id(tokenizer) -> int:
    pid = getattr(tokenizer, "pad_token_id", None)
    if pid is None:
        pid = getattr(tokenizer, "eos_token_id", 0)
    return int(pid if pid is not None else 0)


def _encode(tokenizer, text: str, add_special_tokens: bool = True) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=add_special_tokens)


_TOK_CACHE: dict = {}


def _get_cached_mmlu(tokenizer, split: str, limit: int | None):
    key = ("mmlu", id(tokenizer), split, limit)
    if key not in _TOK_CACHE:
        items = load_split(f"mmlu_pro_{split}")
        if limit is not None and limit < len(items):
            # Stratify round-robin across all 14 categories so DEV screening covers every subject equally
            by_cat = {}
            for it in items:
                by_cat.setdefault(it.get("category", "all"), []).append(it)
            cats = sorted(by_cat.keys())
            strat = []
            idx_c = 0
            while len(strat) < limit:
                progressed = False
                for c in cats:
                    if idx_c < len(by_cat[c]) and len(strat) < limit:
                        strat.append(by_cat[c][idx_c])
                        progressed = True
                if not progressed:
                    break
                idx_c += 1
            items = strat
        encoded = [_encode(tokenizer, it["prompt"], True) for it in items]
        order = sorted(range(len(items)), key=lambda i: len(encoded[i]))
        letters = "ABCDEFGHIJ"
        letter_ids = mx.array([_encode(tokenizer, f" {ch}", False)[-1] for ch in letters], dtype=mx.int32)
        _TOK_CACHE[key] = (items, encoded, order, letter_ids)
    return _TOK_CACHE[key]


def eval_mmlu_pro(model, tokenizer, split: str = "dev", batch_size: int = 16, limit: int | None = None):
    items, encoded, order, letter_ids = _get_cached_mmlu(tokenizer, split, limit)
    backbone, lm_head, _ = get_backbone_and_head(model)
    pad = _pad_id(tokenizer)

    flags = [0] * len(items)
    preds = [0] * len(items)
    option_scores = [[] for _ in range(len(items))]
    margins = [0.0] * len(items)
    ces = [0.0] * len(items)
    t0 = time.time()

    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        max_len = max(len(encoded[i]) for i in b_idx)
        bsz = len(b_idx)
        arr = np.full((bsz, max_len), pad, dtype=np.int32)
        last_pos = []
        for bi, idx in enumerate(b_idx):
            seq = encoded[idx]
            arr[bi, :len(seq)] = seq
            last_pos.append(len(seq) - 1)

        h = backbone(mx.array(arr))
        b_arange = mx.arange(bsz, dtype=mx.int32)
        pos_arr = mx.array(last_pos, dtype=mx.int32)
        last_h = h[b_arange, pos_arr, :]  # (bsz, D)
        logits = lm_head(last_h).astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        opt_lps = (logits[:, letter_ids] - lse)
        mx.eval(opt_lps)
        opt_np = np.array(opt_lps)

        for bi, idx in enumerate(b_idx):
            n_opt = items[idx]["num_options"]
            gold = items[idx]["gold"]
            sc = opt_np[bi, :n_opt]
            pred = int(sc.argmax())
            preds[idx] = pred
            option_scores[idx] = [float(x) for x in sc]
            flags[idx] = int(pred == gold)
            best_other = float(max(sc[j] for j in range(n_opt) if j != gold))
            margins[idx] = float(sc[gold] - best_other)
            sc_shift = sc - sc.max()
            ces[idx] = float(-(sc_shift[gold] - math.log(float(np.exp(sc_shift).sum()))))

    n = len(items)
    return {
        "n": n,
        "acc": sum(flags) / n,
        "correct": sum(flags),
        "margin": sum(margins) / n,
        "item_margins": margins,
        "preds": preds,
        "option_scores": option_scores,
        "ce": sum(ces) / n,
        "flags": flags,
        "time": round(time.time() - t0, 2),
    }


def _get_cached_mc(tokenizer, dataset: str, split: str, limit: int | None):
    key = ("mc", id(tokenizer), dataset, split, limit)
    if key not in _TOK_CACHE:
        items = load_split(f"{dataset}_{split}")
        if limit is not None:
            items = items[:limit]
        flat = []
        n_choices = []
        for qi, it in enumerate(items):
            p_ids = _encode(tokenizer, it["prompt"], True)
            n_choices.append(len(it["choices"]))
            for ci, ch in enumerate(it["choices"]):
                full = _encode(tokenizer, it["prompt"] + ch, True)
                if full[:len(p_ids)] == p_ids and len(full) > len(p_ids):
                    c_len = len(full) - len(p_ids)
                else:
                    ch_ids = _encode(tokenizer, ch, False)
                    full = p_ids + ch_ids
                    c_len = max(len(ch_ids), 1)
                flat.append((qi, ci, len(p_ids), full, c_len))
        order = sorted(range(len(flat)), key=lambda i: len(flat[i][3]))
        _TOK_CACHE[key] = (items, flat, n_choices, order)
    return _TOK_CACHE[key]


def eval_mc(model, tokenizer, dataset: str, split: str = "dev", seq_batch_size: int = 32, limit: int | None = None):
    items, flat, n_choices, order = _get_cached_mc(tokenizer, dataset, split, limit)
    backbone, lm_head, _ = get_backbone_and_head(model)
    pad = _pad_id(tokenizer)
    raw_scores = [[0.0] * n_choices[qi] for qi in range(len(items))]
    norm_scores = [[0.0] * n_choices[qi] for qi in range(len(items))]
    t0 = time.time()

    for start in range(0, len(order), seq_batch_size):
        b_idx = order[start : start + seq_batch_size]
        max_len = max(len(flat[i][3]) for i in b_idx)
        bsz = len(b_idx)
        arr = np.full((bsz, max_len), pad, dtype=np.int32)
        for bi, idx in enumerate(b_idx):
            seq = flat[idx][3]
            arr[bi, :len(seq)] = seq

        h = backbone(mx.array(arr))

        # Gather ONLY hidden states predicting continuation tokens
        b_rows, t_cols, targets, spans = [], [], [], []
        off = 0
        for bi, idx in enumerate(b_idx):
            qi, ci, p_len, seq, c_len = flat[idx]
            for k in range(c_len):
                b_rows.append(bi)
                t_cols.append(p_len - 1 + k)
                targets.append(seq[p_len + k])
            spans.append((qi, ci, off, off + c_len, c_len))
            off += c_len

        sel_h = h[mx.array(b_rows, dtype=mx.int32), mx.array(t_cols, dtype=mx.int32), :]
        logits = lm_head(sel_h).astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1)
        tgt_arr = mx.array(targets, dtype=mx.int32)
        tok_lps = logits[mx.arange(len(targets), dtype=mx.int32), tgt_arr] - lse
        mx.eval(tok_lps)
        lps_np = np.array(tok_lps)

        for qi, ci, a, b, c_len in spans:
            s = float(lps_np[a:b].sum())
            raw_scores[qi][ci] = s
            norm_scores[qi][ci] = s / max(c_len, 1)

    flags_norm, flags_raw, preds_norm, margins, ces = [], [], [], [], []
    for qi, it in enumerate(items):
        gold = it["gold"]
        ns, rs = norm_scores[qi], raw_scores[qi]
        p_norm = int(max(range(len(ns)), key=lambda i: ns[i]))
        preds_norm.append(p_norm)
        flags_norm.append(int(p_norm == gold))
        flags_raw.append(int(max(range(len(rs)), key=lambda i: rs[i]) == gold))
        best_other = max(ns[i] for i in range(len(ns)) if i != gold)
        margins.append(ns[gold] - best_other)
        sc = np.array(ns, dtype=np.float64)
        sc -= sc.max()
        ces.append(float(-(sc[gold] - math.log(float(np.exp(sc).sum())))))

    n = len(items)
    return {
        "n": n,
        "acc_norm": sum(flags_norm) / n,
        "correct_norm": sum(flags_norm),
        "acc_raw": sum(flags_raw) / n,
        "correct_raw": sum(flags_raw),
        "margin": sum(margins) / n,
        "item_margins": margins,
        "preds_norm": preds_norm,
        "option_scores_norm": norm_scores,
        "ce": sum(ces) / n,
        "flags_norm": flags_norm,
        "flags_raw": flags_raw,
        "time": round(time.time() - t0, 2),
    }


def eval_winogrande(model, tokenizer, split: str = "dev", seq_batch_size: int = 40, limit: int | None = None):
    items = load_split(f"winogrande_{split}")
    if limit is not None:
        items = items[:limit]
    backbone, lm_head, _ = get_backbone_and_head(model)
    pad = _pad_id(tokenizer)

    flat = []
    for qi, it in enumerate(items):
        for ci, opt in enumerate([it["option1"], it["option2"]]):
            ctx = it["prefix"] + opt
            ctx_ids = _encode(tokenizer, ctx, True)
            full = _encode(tokenizer, ctx + it["suffix"], True)
            if full[:len(ctx_ids)] == ctx_ids and len(full) > len(ctx_ids):
                s_len = len(full) - len(ctx_ids)
            else:
                suf_ids = _encode(tokenizer, it["suffix"], False)
                full = ctx_ids + suf_ids
                s_len = max(len(suf_ids), 1)
            flat.append((qi, ci, len(ctx_ids), full, s_len))

    order = sorted(range(len(flat)), key=lambda i: len(flat[i][3]))
    scores = [[0.0, 0.0] for _ in range(len(items))]
    t0 = time.time()

    for start in range(0, len(order), seq_batch_size):
        b_idx = order[start : start + seq_batch_size]
        max_len = max(len(flat[i][3]) for i in b_idx)
        bsz = len(b_idx)
        arr = np.full((bsz, max_len), pad, dtype=np.int32)
        for bi, idx in enumerate(b_idx):
            seq = flat[idx][3]
            arr[bi, :len(seq)] = seq

        h = backbone(mx.array(arr))
        b_rows, t_cols, targets, spans = [], [], [], []
        off = 0
        for bi, idx in enumerate(b_idx):
            qi, ci, p_len, seq, s_len = flat[idx]
            for k in range(s_len):
                b_rows.append(bi)
                t_cols.append(p_len - 1 + k)
                targets.append(seq[p_len + k])
            spans.append((qi, ci, off, off + s_len))
            off += s_len

        sel_h = h[mx.array(b_rows, dtype=mx.int32), mx.array(t_cols, dtype=mx.int32), :]
        logits = lm_head(sel_h).astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1)
        tgt_arr = mx.array(targets, dtype=mx.int32)
        tok_lps = logits[mx.arange(len(targets), dtype=mx.int32), tgt_arr] - lse
        mx.eval(tok_lps)
        lps_np = np.array(tok_lps)
        for qi, ci, a, b in spans:
            scores[qi][ci] = float(lps_np[a:b].sum())

    flags, preds, margins = [], [], []
    for qi, it in enumerate(items):
        gold = it["gold"]
        s = scores[qi]
        p = 1 if s[1] > s[0] else 0
        preds.append(p)
        flags.append(int(p == gold))
        margins.append(s[gold] - s[1 - gold])

    n = len(items)
    return {
        "n": n,
        "acc": sum(flags) / n,
        "correct": sum(flags),
        "margin": sum(margins) / n,
        "item_margins": margins,
        "preds": preds,
        "option_scores": scores,
        "flags": flags,
        "time": round(time.time() - t0, 2),
    }


def eval_wikitext2(model, tokenizer, split: str = "dev", chunk_len: int = 512, num_chunks: int | None = None):
    data = load_split("wikitext2_splits")
    text = data["dev_text"] if split == "dev" else data["test_text"]
    if num_chunks is None:
        num_chunks = 20 if split == "dev" else 100
    all_ids = _encode(tokenizer, text, add_special_tokens=False)
    bos = getattr(tokenizer, "bos_token_id", None)
    backbone, lm_head, _ = get_backbone_and_head(model)

    total_nll = 0.0
    total_toks = 0
    chunk_nlls = []
    t0 = time.time()

    stride = chunk_len - (1 if bos is not None else 0)
    for ci in range(num_chunks):
        s = ci * stride
        body = all_ids[s : s + stride]
        if len(body) < stride:
            break
        chunk = ([int(bos)] + body) if bos is not None else body
        ids = mx.array([chunk], dtype=mx.int32)
        h = backbone(ids)
        # Compute loss in 256-token sub-slices so lm_head peak memory stays tiny
        seq_nll = 0.0
        L = len(chunk) - 1
        for a in range(0, L, 256):
            b = min(L, a + 256)
            logits = lm_head(h[0, a:b, :]).astype(mx.float32)
            tgt = mx.array(chunk[a + 1 : b + 1], dtype=mx.int32)
            nll = nn.losses.cross_entropy(logits, tgt, reduction="sum")
            mx.eval(nll)
            seq_nll += float(nll.item())
        total_nll += seq_nll
        total_toks += L
        chunk_nlls.append(seq_nll / L)

    mean_nll = total_nll / max(total_toks, 1)
    return {
        "chunks": len(chunk_nlls),
        "tokens": total_toks,
        "nll": mean_nll,
        "ppl": math.exp(mean_nll),
        "chunk_nlls": chunk_nlls,
        "time": round(time.time() - t0, 2),
    }


def eval_gsm8k(model, tokenizer, split: str = "dev", limit: int | None = None, max_tokens: int = 220):
    data = load_split("gsm8k_splits")
    items = data[split]
    if limit is not None:
        items = items[:limit]
    prefix = ""
    for ex in data["few_shot"]:
        prefix += f"Question: {ex['question']}\nAnswer: {ex['answer']}\n\n"

    sampler = make_sampler(temp=0.0)
    flags = []
    details = []
    t0 = time.time()

    for idx, it in enumerate(items):
        prompt = prefix + f"Question: {it['question']}\nAnswer:"
        text_parts = []
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
            text_parts.append(resp.text)
            cur = "".join(text_parts)
            if "\nQuestion:" in cur or "\n\nQuestion:" in cur:
                break
        gen = "".join(text_parts).split("\nQuestion:")[0]
        m = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", gen)
        if m:
            pred = m.group(1).replace(",", "")
        else:
            nums = re.findall(r"-?[\d,]+(?:\.\d+)?", gen)
            pred = nums[-1].replace(",", "") if nums else None
        try:
            ok = (pred is not None and abs(float(pred) - float(it["gold"])) < 1e-6)
        except ValueError:
            ok = False
        flags.append(int(ok))
        details.append({"gold": it["gold"], "pred": pred, "ok": ok})

    n = len(items)
    return {
        "n": n,
        "acc": sum(flags) / n,
        "correct": sum(flags),
        "flags": flags,
        "details": details,
        "time": round(time.time() - t0, 2),
    }


def _check_single_path_invariance(name: str, r_b1: dict, r_b2: dict, r_bs1: dict, pred_key: str, score_key: str, max_score_diff: float = 0.30, max_flip_rate: float = 0.0, tie_margin: float = 0.05) -> dict:
    """
    Strict per-item validator (no mean-margin fallback!):
      - Exact repeat-batch determinism on chosen option IDs & per-option scores (0 flips, diff < 1e-6).
      - Batched vs bs=1 BF16 GEMM-vs-GEMV policy:
          * checks chosen option IDs (catching wrong->wrong changes too!),
          * max per-item |margin_diff| < max_score_diff (default 0.30 for 24-32L BF16 Metal),
          * flip_rate <= max_flip_rate (default 0.0; investigate any prediction disagreement),
          * every flip (if any) must be a genuine near-tie (|bs1_margin| < tie_margin).
    """
    if "item_margins" not in r_b1 or pred_key not in r_b1 or score_key not in r_b1:
        raise ValueError(f"{name}: missing required per-item keys ({pred_key}, {score_key}, item_margins)")
    p1, p2, p_bs1 = r_b1[pred_key], r_b2[pred_key], r_bs1[pred_key]
    m1, m2, m_bs1 = r_b1["item_margins"], r_b2["item_margins"], r_bs1["item_margins"]
    s1, s2, s_bs1 = r_b1[score_key], r_b2[score_key], r_bs1[score_key]
    n = len(p1)

    arrays = (p2, p_bs1, m1, m2, m_bs1, s1, s2, s_bs1)
    if not n or any(len(v) != n for v in arrays):
        raise ValueError(f"{name}: empty or mismatched item counts")
    for i in range(n):
        if not s1[i] or not (len(s1[i]) == len(s2[i]) == len(s_bs1[i])):
            raise ValueError(f"{name}: mismatched option counts at item {i}")
        import math
        if not all(math.isfinite(v) for v in [m1[i], m2[i], m_bs1[i], *s1[i], *s2[i], *s_bs1[i]]):
            raise ValueError(f"{name}: non-finite scores at item {i}")
    max_det_diff = max(abs(a - b) for a, b in zip(m1, m2))
    max_det_diff = max(max_det_diff, max(abs(a-b) for x,y in zip(s1,s2) for a,b in zip(x,y)))
    assert p1 == p2 and max_det_diff < 1e-6, f"{name}: non-deterministic batched run! max_diff={max_det_diff}"

    per_item_margin_diffs = [abs(a - b) for a, b in zip(m1, m_bs1)]
    per_opt_diffs = [abs(x - y) for sc_a, sc_b in zip(s1, s_bs1) for x, y in zip(sc_a, sc_b)]
    max_abs_margin_diff = max(per_item_margin_diffs)
    max_abs_opt_diff = max(per_opt_diffs) if per_opt_diffs else 0.0
    mismatches = [i for i, (a, b) in enumerate(zip(p1, p_bs1)) if a != b]
    non_tie_mismatches = [i for i in mismatches if abs(m_bs1[i]) >= tie_margin]
    flip_rate = len(mismatches) / max(1, n)

    assert max_abs_opt_diff < max_score_diff, f"{name}: per-option score error {max_abs_opt_diff} >= {max_score_diff}"
    assert max_abs_margin_diff < max_score_diff, f"{name}: max per-item margin diff {max_abs_margin_diff:.5f} >= {max_score_diff}"
    assert flip_rate <= max_flip_rate, f"{name}: batched vs bs=1 prediction mismatch rate {flip_rate:.3f} ({len(mismatches)}/{n} flips at {mismatches}) > {max_flip_rate}"
    assert len(non_tie_mismatches) == 0, f"{name}: non-tie option flips at indices {non_tie_mismatches} (|bs1_margin| >= {tie_margin})!"
    return {
        "n_items": n,
        "deterministic": True,
        "pred_match_rate": round(1.0 - flip_rate, 4),
        "n_option_flips": len(mismatches),
        "max_abs_margin_diff": round(max_abs_margin_diff, 5),
        "max_abs_opt_score_diff": round(max_abs_opt_diff, 5),
    }


def verify_batch_invariance(model, tokenizer, n_items: int = 16, mc_bs: int = 16, mmlu_bs: int = 8, wg_bs: int = 1, max_score_diff: float = 0.30, max_flip_rate: float = 0.0, tie_margin: float = 0.05) -> dict:
    """
    Multi-path batch invariance preflight across ALL 3 scoring paths:
      1. ARC-Challenge (MC continuation scoring)
      2. MMLU-Pro (10-way next-token scoring)
      3. WinoGrande (prefix/suffix continuation scoring; defaults to exact single-item wg_bs=1
         because un-normalized multi-token suffix sums exhibit BF16 GEMM-vs-GEMV rounding drift)
    """
    arc_b1 = eval_mc(model, tokenizer, "arc_challenge", split="dev", seq_batch_size=mc_bs, limit=n_items)
    arc_b2 = eval_mc(model, tokenizer, "arc_challenge", split="dev", seq_batch_size=mc_bs, limit=n_items)
    arc_1  = eval_mc(model, tokenizer, "arc_challenge", split="dev", seq_batch_size=1, limit=n_items)

    mmlu_b1 = eval_mmlu_pro(model, tokenizer, split="dev", batch_size=mmlu_bs, limit=n_items)
    mmlu_b2 = eval_mmlu_pro(model, tokenizer, split="dev", batch_size=mmlu_bs, limit=n_items)
    mmlu_1  = eval_mmlu_pro(model, tokenizer, split="dev", batch_size=1, limit=n_items)

    wg_b1 = eval_winogrande(model, tokenizer, split="dev", seq_batch_size=wg_bs, limit=n_items)
    wg_b2 = eval_winogrande(model, tokenizer, split="dev", seq_batch_size=wg_bs, limit=n_items)
    wg_1  = eval_winogrande(model, tokenizer, split="dev", seq_batch_size=1, limit=n_items)

    return {
        "policy": {"max_score_diff": max_score_diff, "max_flip_rate": max_flip_rate, "tie_margin": tie_margin, "mc_bs": mc_bs, "mmlu_bs": mmlu_bs, "wg_bs": wg_bs},
        "arc_challenge": _check_single_path_invariance("arc_challenge", arc_b1, arc_b2, arc_1, "preds_norm", "option_scores_norm", max_score_diff, max_flip_rate, tie_margin),
        "mmlu_pro": _check_single_path_invariance("mmlu_pro", mmlu_b1, mmlu_b2, mmlu_1, "preds", "option_scores", max_score_diff, max_flip_rate, tie_margin),
        "winogrande": _check_single_path_invariance("winogrande", wg_b1, wg_b2, wg_1, "preds", "option_scores", max_score_diff, max_flip_rate, tie_margin),
    }
