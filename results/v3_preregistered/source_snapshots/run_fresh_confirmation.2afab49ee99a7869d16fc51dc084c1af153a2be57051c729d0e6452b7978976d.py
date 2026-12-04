"""
Option 2: Locally preregistered fresh-evaluation runner (`v3_preregistered`).

Evaluates ONLY frozen unedited Qwen3.5-{size} (Instruct) vs frozen
`tv_asym_fa1.10_mlp0.75_dn0.80` (alphas=[0.80, 1.10, 0.75, 0.85]; zero DEV selection)
at exact `bs=1` across all 5 fresh zero-overlap benchmarks (`data_fresh/`) +
100 WikiText-2 test chunks new to this project's evaluation (`100..199`).
Freshness does not establish absence from model pretraining.

Saves full enriched per-size artifacts (predictions, flags, margins, option_scores,
WT2 chunk NLLs, exact fresh item manifests, PREREGISTRATION.md SHA256, and script SHA256)
strictly under `results/v3_preregistered/` without touching `results/` or `results/v2_uniform/`.
"""
import argparse, gc, hashlib, json, math, os, re, shutil, tempfile, time
from pathlib import Path
import numpy as np

from provenance import collect_run_provenance, sha256_file
from stats import compare_binary_flags, compare_chunk_nlls
from summarize_scaling import holm_bonferroni, ols_log_slope, paired_stratified_slope_bootstrap

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(WSP_DIR, "models")
OLD_DATA_DIR = os.path.join(WSP_DIR, "data")
FRESH_DATA_DIR = os.path.join(WSP_DIR, "data_fresh")
V3_DIR = os.path.join(WSP_DIR, "results", "v3_preregistered")
PREREG_PATH = os.path.join(V3_DIR, "PREREGISTRATION.md")

SIZE_MODELS = {
    "0.8B": ("Qwen3.5-0.8B-Base", "Qwen3.5-0.8B"),
    "2B":   ("Qwen3.5-2B-Base",   "Qwen3.5-2B"),
    "4B":   ("Qwen3.5-4B-Base",   "Qwen3.5-4B"),
    "9B":   ("Qwen3.5-9B-Base",   "Qwen3.5-9B"),
}

FROZEN_EDIT_NAME = "tv_asym_fa1.10_mlp0.75_dn0.80"
FROZEN_ALPHAS = (0.80, 1.10, 0.75, 0.85)
FRESH_BENCHES = ("openbookqa_fresh", "mmlu_pro_fresh", "hellaswag_fresh", "commonsenseqa_fresh", "gsm8k_fresh")


def baseline_cache_identity(prov: dict) -> dict:
    """Bind a reusable baseline to the complete recorded evaluation protocol."""
    return {k: prov[k] for k in (
        "checkpoints", "code_sha256", "packages", "effective_settings",
        "preregistration_sha256", "fresh_dataset_manifest",
    )}


def _result_digest(result: dict) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()


def pack_baseline_cache(prov: dict, result: dict) -> dict:
    return {
        "schema_version": 2,
        "baseline_run_id": prov["run_id"],
        "baseline_provenance": json.loads(json.dumps(prov)),
        "identity": json.loads(json.dumps(baseline_cache_identity(prov))),
        "inst_res": result,
        "result_sha256": _result_digest(result),
    }


def baseline_cache_matches(cache: dict, prov: dict) -> bool:
    """Legacy or incomplete caches fail closed; never relabel old provenance."""
    try:
        return (
            cache["schema_version"] == 2
            and cache["identity"] == baseline_cache_identity(prov)
            and cache["identity"] == baseline_cache_identity(cache["baseline_provenance"])
            and bool(cache["baseline_run_id"])
            and cache["baseline_run_id"] == cache["baseline_provenance"]["run_id"]
            and cache["result_sha256"] == _result_digest(cache["inst_res"])
        )
    except (KeyError, TypeError, ValueError):
        return False


def _load_fresh(name: str):
    with open(os.path.join(FRESH_DATA_DIR, f"{name}.json")) as f:
        return json.load(f)


def _round_scores(scores: list[list[float]], ndigits: int = 6) -> list[list[float]]:
    return [[round(float(x), ndigits) for x in row] for row in scores]


def _eval_mc_items_bs1(model, tokenizer, items: list[dict]) -> dict:
    import mlx.core as mx
    from mlx_eval import _encode, get_backbone_and_head

    backbone, lm_head, _ = get_backbone_and_head(model)
    norm_scores = [[0.0] * len(it["choices"]) for it in items]
    t0 = time.time()

    for qi, it in enumerate(items):
        p_ids = _encode(tokenizer, it["prompt"], True)
        p_len = len(p_ids)
        for ci, ch in enumerate(it["choices"]):
            full = _encode(tokenizer, it["prompt"] + ch, True)
            if full[:p_len] == p_ids and len(full) > p_len:
                c_len = len(full) - p_len
            else:
                ch_ids = _encode(tokenizer, ch, False)
                full = p_ids + ch_ids
                c_len = max(len(ch_ids), 1)
            arr = mx.array([full], dtype=mx.int32)
            h = backbone(arr)
            sel_h = h[0, p_len - 1 : p_len - 1 + c_len, :]
            logits = lm_head(sel_h).astype(mx.float32)
            lse = mx.logsumexp(logits, axis=-1)
            tgt = mx.array(full[p_len : p_len + c_len], dtype=mx.int32)
            tok_lps = logits[mx.arange(c_len, dtype=mx.int32), tgt] - lse
            s = mx.sum(tok_lps)
            mx.eval(s)
            norm_scores[qi][ci] = float(s.item()) / max(c_len, 1)

    flags, preds, margins = [], [], []
    for qi, it in enumerate(items):
        gold = it["gold"]
        ns = norm_scores[qi]
        pred = int(max(range(len(ns)), key=lambda i: ns[i]))
        preds.append(pred)
        flags.append(int(pred == gold))
        best_other = max(ns[i] for i in range(len(ns)) if i != gold)
        margins.append(round(float(ns[gold] - best_other), 6))

    n = len(items)
    return {
        "n": n, "correct": sum(flags), "acc": round(sum(flags) / n, 6),
        "preds": preds, "flags": flags, "item_margins": margins,
        "option_scores": _round_scores(norm_scores), "time": round(time.time() - t0, 2),
    }


def _eval_mmlu_items_bs1(model, tokenizer, items: list[dict]) -> dict:
    import mlx.core as mx
    from mlx_eval import _encode, get_backbone_and_head

    backbone, lm_head, _ = get_backbone_and_head(model)
    letter_ids = mx.array([_encode(tokenizer, f" {ch}", False)[-1] for ch in "ABCDEFGHIJ"], dtype=mx.int32)
    flags, preds, margins, option_scores = [], [], [], []
    t0 = time.time()

    for it in items:
        ids = _encode(tokenizer, it["prompt"], True)
        h = backbone(mx.array([ids], dtype=mx.int32))
        last_h = h[0, len(ids) - 1 : len(ids), :]
        logits = lm_head(last_h).astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        opt_lps = (logits[:, letter_ids] - lse)[0]
        mx.eval(opt_lps)
        sc = np.array(opt_lps)[: it["num_options"]]
        pred = int(sc.argmax())
        gold = it["gold"]
        preds.append(pred)
        flags.append(int(pred == gold))
        best_other = float(max(sc[j] for j in range(it["num_options"]) if j != gold))
        margins.append(round(float(sc[gold] - best_other), 6))
        option_scores.append([round(float(x), 6) for x in sc])

    n = len(items)
    return {
        "n": n, "correct": sum(flags), "acc": round(sum(flags) / n, 6),
        "preds": preds, "flags": flags, "item_margins": margins,
        "option_scores": option_scores, "time": round(time.time() - t0, 2),
    }


def _eval_gsm8k_fresh(model, tokenizer, data: dict, max_tokens: int = 220) -> dict:
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    prefix = ""
    for ex in data["few_shot"]:
        prefix += f"Question: {ex['question']}\nAnswer: {ex['answer']}\n\n"
    sampler = make_sampler(temp=0.0)
    flags, details = [], []
    t0 = time.time()

    for idx, it in enumerate(data["test"]):
        prompt = prefix + f"Question: {it['question']}\nAnswer:"
        parts = []
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
            parts.append(resp.text)
            txt = "".join(parts)
            if "\nQuestion:" in txt or "\n\nQuestion:" in txt:
                break
        gen = "".join(parts).split("\nQuestion:")[0]
        m = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", gen)
        if m:
            pred = m.group(1).replace(",", "")
        else:
            nums = re.findall(r"-?[\d,]+(?:\.\d+)?", gen)
            pred = nums[-1].replace(",", "") if nums else None
        try:
            ok = int(pred is not None and abs(float(pred) - float(it["gold"])) < 1e-6)
        except ValueError:
            ok = 0
        flags.append(ok)
        details.append({"id": it["id"], "gold": it["gold"], "pred": pred, "ok": ok, "gen": gen})

    n = len(data["test"])
    return {
        "n": n, "correct": sum(flags), "acc": round(sum(flags) / n, 6),
        "flags": flags, "details": details, "time": round(time.time() - t0, 2),
    }


def _eval_wt2_chunk_range(model, tokenizer, start_chunk: int = 100, num_chunks: int = 100, chunk_len: int = 512) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_eval import _encode, get_backbone_and_head

    with open(os.path.join(OLD_DATA_DIR, "wikitext2_splits.json")) as f:
        text = json.load(f)["test_text"]
    all_ids = _encode(tokenizer, text, add_special_tokens=False)
    bos = getattr(tokenizer, "bos_token_id", None)
    backbone, lm_head, _ = get_backbone_and_head(model)

    total_nll, total_toks = 0.0, 0
    chunk_nlls = []
    t0 = time.time()
    stride = chunk_len - (1 if bos is not None else 0)

    for ci in range(start_chunk, start_chunk + num_chunks):
        s = ci * stride
        body = all_ids[s : s + stride]
        if len(body) < stride:
            raise RuntimeError(f"WikiText-2 test text too short at chunk {ci}")
        chunk = ([int(bos)] + body) if bos is not None else body
        ids = mx.array([chunk], dtype=mx.int32)
        h = backbone(ids)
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
        "start_chunk": start_chunk, "chunks": len(chunk_nlls), "tokens": total_toks,
        "nll": mean_nll, "ppl": math.exp(mean_nll), "chunk_nlls": chunk_nlls,
        "time": round(time.time() - t0, 2),
    }


def _apply_tv_chunked_cpu_safe(inst_model, cache_dir: str, n_chunks: int, alpha_lin: float, alpha_fa: float, alpha_mlp: float, alpha_other: float = 1.0):
    """Exact same float32->bf16 Task-Vector blend executed on MLX CPU stream to avoid Metal GPU watchdog timeouts on 9B vocab tensors."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    gc.collect()
    mx.clear_cache()
    with mx.stream(mx.cpu):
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
            gc.collect()
    mx.eval(inst_model.parameters())
    mx.clear_cache()


def _eval_fresh_suite(model, tokenizer, datasets_map: dict) -> dict:
    import mlx.core as mx
    t0 = time.time()
    obqa = _eval_mc_items_bs1(model, tokenizer, datasets_map["openbookqa_fresh"])
    print(f"    openbookqa_fresh    bs=1: {obqa['acc']*100:.2f}% ({obqa['correct']}/{obqa['n']}) [{obqa['time']:.1f}s]", flush=True)
    gc.collect(); mx.clear_cache()
    mmlu = _eval_mmlu_items_bs1(model, tokenizer, datasets_map["mmlu_pro_fresh"])
    print(f"    mmlu_pro_fresh      bs=1: {mmlu['acc']*100:.2f}% ({mmlu['correct']}/{mmlu['n']}) [{mmlu['time']:.1f}s]", flush=True)
    gc.collect(); mx.clear_cache()
    hs = _eval_mc_items_bs1(model, tokenizer, datasets_map["hellaswag_fresh"])
    print(f"    hellaswag_fresh     bs=1: {hs['acc']*100:.2f}% ({hs['correct']}/{hs['n']}) [{hs['time']:.1f}s]", flush=True)
    gc.collect(); mx.clear_cache()
    csqa = _eval_mc_items_bs1(model, tokenizer, datasets_map["commonsenseqa_fresh"])
    print(f"    commonsenseqa_fresh bs=1: {csqa['acc']*100:.2f}% ({csqa['correct']}/{csqa['n']}) [{csqa['time']:.1f}s]", flush=True)
    gc.collect(); mx.clear_cache()
    gsm = _eval_gsm8k_fresh(model, tokenizer, datasets_map["gsm8k_fresh"], max_tokens=220)
    print(f"    gsm8k_fresh         n={gsm['n']}: {gsm['acc']*100:.2f}% ({gsm['correct']}/{gsm['n']}) [{gsm['time']:.1f}s]", flush=True)
    gc.collect(); mx.clear_cache()
    wt2 = _eval_wt2_chunk_range(model, tokenizer, start_chunk=100, num_chunks=100, chunk_len=512)
    print(f"    wikitext2_fresh 100..199: PPL={wt2['ppl']:.4f} (NLL={wt2['nll']:.5f}) [{wt2['time']:.1f}s]", flush=True)
    gc.collect(); mx.clear_cache()

    by_bench = {
        "openbookqa_fresh": obqa,
        "mmlu_pro_fresh": mmlu,
        "hellaswag_fresh": hs,
        "commonsenseqa_fresh": csqa,
        "gsm8k_fresh": gsm,
    }
    all_flags = [x for b in FRESH_BENCHES for x in by_bench[b]["flags"]]
    return {
        "by_benchmark": by_bench,
        "wikitext2_fresh": wt2,
        "all_flags": all_flags,
        "total_time": round(time.time() - t0, 2),
    }


def run_size(size_label: str, out_dir: str) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model, load_tokenizer
    from interventions import apply_task_vector_scaling, apply_task_vector_scaling_chunked, save_weight_chunks

    base_name, inst_name = SIZE_MODELS[size_label]
    base_dir = os.path.join(MODELS_DIR, base_name)
    inst_dir = os.path.join(MODELS_DIR, inst_name)
    script_path = os.path.abspath(__file__)

    print(f"\n======================================================================", flush=True)
    print(f"  PREREGISTERED FRESH CONFIRMATION (bs=1): Qwen3.5-{size_label}", flush=True)
    print(f"======================================================================", flush=True)

    datasets_map = {b: _load_fresh(b) for b in FRESH_BENCHES}
    fresh_manifest = _load_fresh("fresh_manifest")
    prereg_sha = sha256_file(PREREG_PATH)
    assert fresh_manifest["preregistration_sha256"] == prereg_sha, "PREREGISTRATION.md hash mismatch vs fresh_manifest!"

    fresh_item_ids = {
        b: [x["id"] for x in (datasets_map[b]["test"] if b == "gsm8k_fresh" else datasets_map[b])]
        for b in FRESH_BENCHES
    }
    fresh_files_sha = {
        f"{b}.json": sha256_file(os.path.join(FRESH_DATA_DIR, f"{b}.json")) for b in FRESH_BENCHES
    }
    fresh_files_sha["wikitext2_splits.json"] = sha256_file(os.path.join(OLD_DATA_DIR, "wikitext2_splits.json"))
    assert fresh_files_sha == fresh_manifest["files_sha256"], "Fresh dataset file SHA256 mismatch!"

    prov = collect_run_provenance(
        runner_name="v3_preregistered_fresh_confirmation",
        model_dirs={"base": base_dir, "instruct": inst_dir},
        effective_settings={
            "size": size_label,
            "frozen_edit": FROZEN_EDIT_NAME,
            "frozen_alphas": list(FROZEN_ALPHAS),
            "mc_bs": 1,
            "mmlu_bs": 1,
            "gsm8k_max_tokens": 220,
            "wt2_start_chunk": 100,
            "wt2_num_chunks": 100,
            "no_dev_selection": True,
        },
        include_dataset_manifest=False,
    )
    prov["code_sha256"][os.path.basename(script_path)] = sha256_file(script_path)
    prov["preregistration_sha256"] = prereg_sha
    prov["fresh_dataset_manifest"] = {
        "files_sha256": fresh_files_sha,
        "fresh_item_ids": fresh_item_ids,
        "wikitext2_fresh_chunks": fresh_manifest["wikitext2_fresh_chunks"],
        "zero_overlap_verified": True,
    }
    snapshot_dir = Path(out_dir) / "source_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / f"run_fresh_confirmation.{prov['code_sha256'][os.path.basename(script_path)]}.py"
    snapshot_bytes = Path(script_path).read_bytes()
    if hashlib.sha256(snapshot_bytes).hexdigest() != prov["code_sha256"][os.path.basename(script_path)]:
        raise RuntimeError("Runner changed while collecting provenance; freeze source and restart")
    snapshot_path.write_bytes(snapshot_bytes)
    print(f"Pre-run provenance collected (run_id={prov['run_id']}, prereg={prereg_sha[:12]}...)", flush=True)

    base_model, _ = load_model(Path(base_dir), strict=False)
    n_params = sum(v.size for _, v in tree_flatten(base_model.parameters()))
    use_chunked = (n_params > 5_000_000_000)

    tmp_dir = None
    n_chunks = 0
    base_weights = None
    inst_weights = None
    try:
        if use_chunked:
            tmp_dir = tempfile.mkdtemp(prefix=f"wsp_v3_{size_label}_")
            print(f"Large model ({n_params/1e9:.2f}B params) -> chunked streaming ({tmp_dir})", flush=True)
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

        art_dir_tmp = os.path.join(out_dir, "artifacts")
        os.makedirs(art_dir_tmp, exist_ok=True)
        inst_ckpt_fp = os.path.join(art_dir_tmp, f"fresh_confirm_{size_label}_inst_ckpt.json")
        cache = None
        baseline_reused = False
        inst_res = None
        if os.path.exists(inst_ckpt_fp):
            with open(inst_ckpt_fp) as f:
                candidate_cache = json.load(f)
            if baseline_cache_matches(candidate_cache, prov):
                cache = candidate_cache
                inst_res = cache["inst_res"]
                baseline_reused = True
                print(f"  [1/2] Reusing protocol-verified baseline from {cache['baseline_run_id']}", flush=True)
            else:
                # Retain rejected cache evidence; never silently overwrite it.
                archive_dir = Path(out_dir) / "baseline_cache_archive"
                archive_dir.mkdir(parents=True, exist_ok=True)
                archive_path = archive_dir / f"{size_label}.{sha256_file(inst_ckpt_fp)}.json"
                shutil.copyfile(inst_ckpt_fp, archive_path)

        if inst_res is None:
            print(f"  [1/2] Evaluating frozen Instruct at bs=1...", flush=True)
            inst_res = _eval_fresh_suite(inst_model, tokenizer, datasets_map)
            cache = pack_baseline_cache(prov, inst_res)
            with open(inst_ckpt_fp + ".tmp", "w") as f:
                json.dump(cache, f)
            os.replace(inst_ckpt_fp + ".tmp", inst_ckpt_fp)

        baseline_origin = {
            "reused": baseline_reused,
            "run_id": cache["baseline_run_id"],
            "provenance": cache["baseline_provenance"],
            "result_sha256": cache["result_sha256"],
            "cache_sha256": sha256_file(inst_ckpt_fp),
        }

        print(f"  [2/2] Applying frozen {FROZEN_EDIT_NAME} {FROZEN_ALPHAS} (CPU-safe) and evaluating at exact bs=1...", flush=True)
        if use_chunked:
            _apply_tv_chunked_cpu_safe(inst_model, tmp_dir, n_chunks, *FROZEN_ALPHAS)
        else:
            apply_task_vector_scaling(inst_model, base_weights, inst_weights, *FROZEN_ALPHAS)
        edit_res = _eval_fresh_suite(inst_model, tokenizer, datasets_map)
        # Keep the baseline cache and its original provenance after completion.

        del inst_model
        gc.collect()
        mx.clear_cache()
    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    comp = {}
    for b in FRESH_BENCHES:
        comp[b] = compare_binary_flags(inst_res["by_benchmark"][b]["flags"], edit_res["by_benchmark"][b]["flags"])
    comp["aggregate_all"] = compare_binary_flags(inst_res["all_flags"], edit_res["all_flags"])
    comp["wikitext2_fresh"] = compare_chunk_nlls(inst_res["wikitext2_fresh"]["chunk_nlls"], edit_res["wikitext2_fresh"]["chunk_nlls"])
    comp["macro_delta"] = round(float(np.mean([comp[b]["delta_acc"] for b in FRESH_BENCHES])), 5)

    os.makedirs(out_dir, exist_ok=True)
    art_dir = os.path.join(out_dir, "artifacts")
    os.makedirs(art_dir, exist_ok=True)

    rep_path = os.path.join(out_dir, f"fresh_confirm_{size_label}.json")
    raw_path = os.path.join(art_dir, f"fresh_confirm_{size_label}_raw.json")

    with open(rep_path, "w") as f:
        json.dump({
            "run_id": prov["run_id"],
            "size": size_label,
            "frozen_edit": {"name": FROZEN_EDIT_NAME, "alphas": list(FROZEN_ALPHAS)},
            "provenance": prov,
            "baseline_origin": baseline_origin,
            "test_comparison": comp,
        }, f, indent=2)

    with open(raw_path, "w") as f:
        json.dump({
            "run_id": prov["run_id"],
            "size": size_label,
            "frozen_edit": {"name": FROZEN_EDIT_NAME, "alphas": list(FROZEN_ALPHAS)},
            "provenance": prov,
            "baseline_origin": baseline_origin,
            "base_flags": inst_res["all_flags"],
            "edited_flags": edit_res["all_flags"],
            "base_wt2_chunk_nlls": inst_res["wikitext2_fresh"]["chunk_nlls"],
            "edited_wt2_chunk_nlls": edit_res["wikitext2_fresh"]["chunk_nlls"],
            "detailed_instruct": inst_res["by_benchmark"],
            "detailed_edited": edit_res["by_benchmark"],
        }, f, indent=2)

    agg = comp["aggregate_all"]
    wt = comp["wikitext2_fresh"]
    print(
        f"  [DONE {size_label} FRESH bs=1] agg={agg['base_acc']*100:.2f}% -> {agg['new_acc']*100:.2f}% "
        f"({agg['delta_acc']*100:+.2f}%, p={agg['mcnemar_p']:.4f}, +{agg['w2r']}/-{agg['r2w']}) | "
        f"WT2_fresh={wt['base_ppl']:.3f} -> {wt['new_ppl']:.3f} ({wt['delta_ppl']:+.3f} / {wt['rel_ppl_pct']:+.1f}%, z={wt['paired_z']:.1f})",
        flush=True,
    )
    return comp


def summarize_v3(out_dir: str, sizes: list[str]) -> dict:
    if len(sizes) != 4 or set(sizes) != set(SIZE_MODELS):
        raise ValueError("Hypothesis verdicts require exactly the four planned sizes: 0.8B, 2B, 4B, 9B")
    per_size = []
    aligned = {}
    ref_ids, ref_fp, strata_slices = None, None, None

    for sz in sizes:
        rep_fp = os.path.join(out_dir, f"fresh_confirm_{sz}.json")
        raw_fp = os.path.join(out_dir, "artifacts", f"fresh_confirm_{sz}_raw.json")
        with open(rep_fp) as f:
            rep = json.load(f)
        with open(raw_fp) as f:
            raw = json.load(f)
        if rep["run_id"] != raw["run_id"]:
            raise ValueError(f"{sz}: run_id mismatch")
        dm = raw["provenance"]["fresh_dataset_manifest"]
        ids = dm["fresh_item_ids"]
        fp_hashes = dm["files_sha256"]
        keys, bounds, off = [], [], 0
        for b in FRESH_BENCHES:
            items = ids[b]
            assert len(items) == len(set(items)), f"Duplicate IDs in {b}"
            keys.extend((b, x) for x in items)
            bounds.append((off, off + len(items)))
            off += len(items)
        if ref_ids is None:
            ref_ids, ref_fp, strata_slices = keys, fp_hashes, bounds
        elif keys != ref_ids or fp_hashes != ref_fp:
            raise ValueError(f"Cross-size fresh manifest mismatch at {sz}")
        sb = float(sz.upper().replace("B", ""))
        aligned[sb] = np.asarray(raw["edited_flags"], dtype=float) - np.asarray(raw["base_flags"], dtype=float)
        per_size.append((sb, sz, rep))

    per_size.sort(key=lambda x: x[0])
    holm_p = dict(zip([sz for _, sz, _ in per_size], holm_bonferroni([r["test_comparison"]["aggregate_all"]["mcnemar_p"] for _, _, r in per_size])))
    boot = paired_stratified_slope_bootstrap(aligned, strata_slices, n_boot=5000, seed=42)
    sb_l = [x[0] for x in per_size]
    bench_slopes = {
        b: round(ols_log_slope(sb_l, [r["test_comparison"][b]["delta_acc"] * 100.0 for _, _, r in per_size])["slope"], 3)
        for b in FRESH_BENCHES
    }
    macro_slope = round(ols_log_slope(sb_l, [r["test_comparison"]["macro_delta"] * 100.0 for _, _, r in per_size])["slope"], 3)

    # Evaluate preregistered H1, H2, H3 verdicts strictly against PREREGISTRATION.md criteria
    by_sz = {sz: r for _, sz, r in per_size}
    h1_pass = bool(boot["slope_pp_per_10x"] < 0 and boot["ci95_hi"] < 0)
    h2_08_2b_pass = bool(
        all(by_sz[s]["test_comparison"]["aggregate_all"]["delta_acc"] > 0 and holm_p[s] < 0.05 for s in ("0.8B", "2B"))
    )
    h3_pass = bool(
        all(
            r["test_comparison"]["wikitext2_fresh"]["delta_ppl"] < 0
            and r["test_comparison"]["wikitext2_fresh"]["paired_z"] < -5.0
            and r["test_comparison"]["wikitext2_fresh"]["chunks_improved"] > 80
            for _, _, r in per_size
        )
    )

    summary = {
        "preregistration_sha256": sha256_file(PREREG_PATH),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "frozen_edit": {"name": FROZEN_EDIT_NAME, "alphas": list(FROZEN_ALPHAS)},
        "interpretation": {
            "registration": "Local prospective protocol; no independent timestamp authentication established by this audit.",
            "freshness": "No normalized prompt/question overlap with earlier cached evaluations; pretraining exposure and semantic independence are unknown.",
            "H3": "The locked protocol calls this scale-invariant recovery, but its operational rule tests improvement at every size, not equivalence of effect magnitude.",
            "nine_b": "No statistically significant 9B accuracy gain detected; this does not establish a zero effect or equivalence.",
            "provenance_followup": "See PROVENANCE_FOLLOWUP.md for the historical runner change and unresolved baseline-resume provenance.",
        },
        "paired_slope_bootstrap": boot,
        "descriptive_benchmark_slopes_pp_per_10x": bench_slopes,
        "equal_weight_macro_slope_pp_per_10x": macro_slope,
        "preregistered_verdicts": {
            "H1_negative_scaling_slope_ci_below_zero": h1_pass,
            "H2_significant_pos_gain_08B_and_2B_holm": h2_08_2b_pass,
            "H3_wt2_improvement_all_4_operational_criterion": h3_pass,
        },
        "per_size": [
            {
                "size": sz,
                "run_id": r["run_id"],
                "aggregate_all": r["test_comparison"]["aggregate_all"],
                "holm_p": round(holm_p[sz], 6),
                "macro_delta": r["test_comparison"]["macro_delta"],
                "wikitext2_fresh": r["test_comparison"]["wikitext2_fresh"],
                "by_benchmark": {b: r["test_comparison"][b] for b in FRESH_BENCHES},
            }
            for _, sz, r in per_size
        ],
    }
    out_json = os.path.join(out_dir, "FRESH_CONFIRMATION_SUMMARY.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Render Markdown summary
    md = [
        "# Fresh Evaluation Results Under the Locally Preregistered Protocol (`v3_preregistered`)\n",
        f"- **Preregistration:** `PREREGISTRATION.md` (SHA256 `{summary['preregistration_sha256'][:16]}...`)",
        f"- **Frozen intervention:** `{FROZEN_EDIT_NAME}` (`alphas={list(FROZEN_ALPHAS)}`, zero DEV selection, `bs=1` reference across all paths)",
        f"- **Fresh zero-overlap suite:** `n = {boot['n_questions']}` items (OpenBookQA, MMLU-Pro Fresh, HellaSwag Fresh, CommonsenseQA, GSM8K Fresh) + 100 WikiText-2 chunks new to this project's evaluation (`100..199`)\n",
        "## 1. Per-Size Fresh Confirmation Outcomes (`bs=1` Reference)\n",
        "| Size | Instruct Acc | `tv_asym` Acc | Δ Acc (95% Boot CI / Wilson CI) | McNemar $p$ (Holm $p$) | Flips (+/−) | WT2 Fresh Δ PPL (Chunks, $z$) |",
        "| :--- | ---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    for row in summary["per_size"]:
        a = row["aggregate_all"]
        w = row["wikitext2_fresh"]
        md.append(
            f"| Qwen3.5-{row['size']} | {a['base_acc']*100:.2f}% | **{a['new_acc']*100:.2f}%** | "
            f"**{a['delta_acc']*100:+.2f}%** ([{a['ci95_lo']*100:+.2f}, {a['ci95_hi']*100:+.2f}] / [{a['wilson_ci95_lo']*100:+.2f}, {a['wilson_ci95_hi']*100:+.2f}]) | "
            f"{a['mcnemar_p']:.3g} ({row['holm_p']:.3g}) | +{a['w2r']}/−{a['r2w']} | "
            f"{w['delta_ppl']:+.3f} ({w['rel_ppl_pct']:+.1f}%, {w['chunks_improved']}/100, $z={w['paired_z']:.1f}$) |"
        )
    md.append("\n## 2. Preregistered Scaling Slope & Hypothesis Verdicts\n")
    md.append(
        f"- **H1 (Paired stratified scaling slope, 5,000 draws, seed 42):** `{boot['slope_pp_per_10x']:+.3f} pp/10×`, "
        f"95% CI `[{boot['ci95_lo']:+.3f}, {boot['ci95_hi']:+.3f}]` (SE `{boot['boot_se']:.3f}`) → **{'CRITERION MET' if h1_pass else 'CRITERION NOT MET'}**"
    )
    md.append(f"- **H2 (Holm-significant positive aggregate gain at 0.8B & 2B):** **{'CRITERION MET' if h2_08_2b_pass else 'CRITERION NOT MET'}**")
    md.append(f"- **H3 (WT2 PPL improvement at all 4 scales; operational criterion, $z < -5$, >80/100 chunks):** **{'CRITERION MET' if h3_pass else 'CRITERION NOT MET'}**")
    b_str = "; ".join(f"{b} {v:+.3f}" for b, v in bench_slopes.items())
    md.append(f"\n*Descriptive benchmark slopes (pp/10×): {b_str}. Equal-weight macro slope: {macro_slope:+.3f} pp/10×.*\n")

    md.append("\n\n".join([
        "\n## Interpretation and provenance limits\n",
        ("All three written operational criteria are met. " if h1_pass and h2_08_2b_pass and h3_pass else "Not all three written operational criteria are met. ") + "H3 tests PPL improvement at each size, not scale-invariant effect magnitude. The locked preregistration is preserved unchanged.",
        "No statistically significant 9B accuracy gain was detected. This is not evidence of an exactly zero effect or equivalence.",
        "Fresh means no normalized prompt/question overlap with this project's earlier cached evaluations. It does not establish absence from model pretraining or semantic independence. The WikiText segment comes from the same corpus as the earlier evaluation.",
        "The local file timeline is consistent with registration before split construction and evaluation; local timestamps and hashes do not provide independent timestamp authentication.",
        "Historical runner/provenance caveat: the runner hash changed before 9B. The current implementation uses CPU-stream blending for the large model and permits baseline reuse. The earlier runner snapshot and any reused baseline's original execution provenance have not been recovered. This does not invalidate the verified arithmetic, but it limits execution reproducibility. See [PROVENANCE_FOLLOWUP.md](PROVENANCE_FOLLOWUP.md).",
    ]))
    out_md = os.path.join(out_dir, "FRESH_CONFIRMATION_SUMMARY.md")
    with open(out_md, "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"Saved -> {out_md} & {out_json}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["0.8B", "2B", "4B", "9B"])
    ap.add_argument("--out-dir", default=V3_DIR)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if not args.summarize_only:
        for sz in args.sizes:
            run_size(sz, args.out_dir)

    if len(args.sizes) >= 2 and all(os.path.exists(os.path.join(args.out_dir, f"fresh_confirm_{sz}.json")) for sz in args.sizes):
        summarize_v3(args.out_dir, args.sizes)


if __name__ == "__main__":
    main()
