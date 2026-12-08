"""
v4_thinking Runner: Frozen Module-Asymmetric Task-Vector Evaluation Under Thinking Off vs On.

Evaluates frozen unedited Instruct vs frozen `tv_asym_fa1.10_mlp0.75_dn0.80`
(DeltaNet 0.80, FullAttn 1.10, MLP 0.75, Other 0.85; zero DEV search) at bs=1
across MATH-500, Official IFEval, and HumanEval+ in both `thinking=off` and
`thinking=on` modes.

Uses a single unified CPU-stream float32->bf16 weight-editing implementation
across all four sizes (0.8B, 2B, 4B, 9B), explicit chat-template verification,
strict `<think>` delimiter splitting, official graders, and full provenance-bound
per-item resumable JSONL logging.
"""
import argparse, datetime, gc, hashlib, json, os, shutil, tempfile, time, uuid
from pathlib import Path
import numpy as np

from v4_scoring import apply_primary_scoring
from provenance import collect_run_provenance, sha256_file
from v4_graders import (
    GRADER_VERSIONS,
    build_benchmark_user_prompt,
    detect_repetition,
    grade_item,
    split_thinking_response,
)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(WSP_DIR, "models")
DATA_V4 = os.path.join(WSP_DIR, "data_v4")

SIZE_MODELS = {
    "0.8B": ("Qwen3.5-0.8B-Base", "Qwen3.5-0.8B"),
    "2B":   ("Qwen3.5-2B-Base",   "Qwen3.5-2B"),
    "4B":   ("Qwen3.5-4B-Base",   "Qwen3.5-4B"),
    "9B":   ("Qwen3.5-9B-Base",   "Qwen3.5-9B"),
}

FROZEN_EDIT_NAME = "tv_asym_fa1.10_mlp0.75_dn0.80"
FROZEN_ALPHAS = (0.80, 1.10, 0.75, 0.85)
BENCHMARKS = ("math500", "ifeval", "humaneval_plus")


def _apply_tv_unified_cpu(inst_model, cache_dir: str, n_chunks: int, alphas: tuple[float, float, float, float]):
    """Single unified CPU-stream float32->bf16 Task-Vector blend used identically across all four sizes."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    alpha_lin, alpha_fa, alpha_mlp, alpha_other = alphas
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


def verify_cpu_gpu_edit_parity(size_label: str = "0.8B") -> dict:
    """Measures exact bitwise & max-abs-diff agreement between CPU-stream and GPU-stream Task-Vector blending."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model

    base_name, inst_name = SIZE_MODELS[size_label]
    base_m, _ = load_model(Path(os.path.join(MODELS_DIR, base_name)), strict=False)
    inst_m, _ = load_model(Path(os.path.join(MODELS_DIR, inst_name)), strict=False)
    bw = dict(tree_flatten(base_m.parameters()))
    iw = dict(tree_flatten(inst_m.parameters()))
    del base_m, inst_m
    gc.collect()

    alpha_lin, alpha_fa, alpha_mlp, alpha_other = FROZEN_ALPHAS
    n_checked, n_exact, max_diff = 0, 0, 0.0
    mismatched_keys = []
    for k, w_i in iw.items():
        if k not in bw or bw[k].shape != w_i.shape:
            continue
        w_b = bw[k]
        if "linear_attn." in k:
            a = alpha_lin
        elif "self_attn." in k:
            a = alpha_fa
        elif ".mlp." in k:
            a = alpha_mlp
        else:
            a = alpha_other
        with mx.stream(mx.cpu):
            w_cpu = (w_b.astype(mx.float32) + a * (w_i.astype(mx.float32) - w_b.astype(mx.float32))).astype(w_i.dtype)
            mx.eval(w_cpu)
        with mx.stream(mx.gpu):
            w_gpu = (w_b.astype(mx.float32) + a * (w_i.astype(mx.float32) - w_b.astype(mx.float32))).astype(w_i.dtype)
            mx.eval(w_gpu)
        diff = float(mx.max(mx.abs(w_cpu.astype(mx.float32) - w_gpu.astype(mx.float32))).item())
        n_checked += 1
        if diff == 0.0:
            n_exact += 1
        else:
            max_diff = max(max_diff, diff)
            if len(mismatched_keys) < 10:
                mismatched_keys.append({"key": k, "max_abs_diff": diff})
    del bw, iw
    gc.collect()
    mx.clear_cache()
    res = {
        "size": size_label,
        "alphas": list(FROZEN_ALPHAS),
        "n_tensors_checked": n_checked,
        "n_bitwise_identical": n_exact,
        "all_bitwise_identical": bool(n_checked == n_exact),
        "max_abs_diff": max_diff,
        "sample_mismatches": mismatched_keys,
    }
    print(f"[CPU vs GPU Edit Parity {size_label}] {n_exact}/{n_checked} bitwise identical | max_abs_diff={max_diff:.2e}", flush=True)
    return res


def render_verified_chat_prompt(tokenizer, user_prompt: str, enable_thinking: bool) -> str:
    """Renders Qwen3.5 official chat template and verifies exact thinking-switch suffix."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(enable_thinking),
    )
    if enable_thinking:
        expected_suffix = "<|im_start|>assistant\n<think>\n"
    else:
        expected_suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if not rendered.endswith(expected_suffix):
        raise AssertionError(
            f"Chat template verification failed for enable_thinking={enable_thinking}! "
            f"Suffix was: {rendered[-60:]!r}"
        )
    return rendered


def generate_one_bs1(model, tokenizer, rendered_prompt: str, decoding: dict) -> dict:
    """Single-item (bs=1) generation with explicit decoding settings and exact token/stop telemetry."""
    import mlx.core as mx
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    mx.random.seed(int(decoding["seed"]))
    sampler = make_sampler(
        temp=float(decoding["temperature"]),
        top_p=float(decoding["top_p"]),
        top_k=int(decoding["top_k"]),
    )
    rep_pen = float(decoding["repetition_penalty"])
    pres_pen = float(decoding.get("presence_penalty", 0.0))
    pres_ctx = int(decoding.get("presence_context_size", 4096))
    logits_processors = make_logits_processors(
        repetition_penalty=rep_pen if rep_pen != 1.0 else None,
        presence_penalty=pres_pen if pres_pen != 0.0 else None,
        presence_context_size=pres_ctx,
    ) or None

    max_tokens = int(decoding["max_tokens"])
    parts = []
    n_tok = 0
    stop_reason = "stop"
    t0 = time.time()
    for resp in stream_generate(
        model,
        tokenizer,
        prompt=rendered_prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        logits_processors=logits_processors,
    ):
        parts.append(resp.text)
        n_tok = int(getattr(resp, "generation_tokens", n_tok + 1))
        if getattr(resp, "finish_reason", None) is not None:
            stop_reason = str(resp.finish_reason)
    elapsed = time.time() - t0
    raw_text = "".join(parts)
    return {
        "raw_generation": raw_text,
        "n_tokens": n_tok,
        "stop_reason": stop_reason,
        "hit_cap": bool(stop_reason == "length"),
        "elapsed_s": round(elapsed, 3),
    }


def _load_split_items(split_kind: str, bench: str, limit: int | None) -> tuple[list[dict], str]:
    suffix = "pilot" if split_kind == "pilot" else "final_pool"
    fp = os.path.join(DATA_V4, f"{bench}_{suffix}.json")
    with open(fp) as f:
        items = json.load(f)
    if limit is not None:
        items = items[:limit]
    return items, sha256_file(fp)


def _binding_hash(binding: dict) -> str:
    return hashlib.sha256(json.dumps(binding, sort_keys=True).encode("utf-8")).hexdigest()


def _load_verified_cache(jsonl_path: str, expected_binding_hash: str) -> dict[tuple[str, str], dict]:
    cached = {}
    if not os.path.exists(jsonl_path):
        return cached
    with open(jsonl_path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("protocol_binding_hash") != expected_binding_hash:
                raise ValueError(
                    f"Resume cache binding mismatch in {jsonl_path} line {line_no}: "
                    "delete or use a fresh --out-dir rather than mixing incompatible protocols!"
                )
            cached[(rec["benchmark"], str(rec["item_id"]))] = apply_primary_scoring(rec)
    return cached


def run_size_v4(
    size_label: str,
    split_kind: str,
    out_dir: str,
    bench_limits: dict[str, int],
    max_tokens_off: dict[str, int],
    max_tokens_on: dict[str, int],
    decoding_base: dict,
    seeds: list[int],
    protocol_path: str | None = None,
):
    import mlx.core as mx
    from mlx_lm.utils import load_model, load_tokenizer
    from interventions import save_weight_chunks

    base_name, inst_name = SIZE_MODELS[size_label]
    base_dir = os.path.join(MODELS_DIR, base_name)
    inst_dir = os.path.join(MODELS_DIR, inst_name)
    script_path = os.path.abspath(__file__)
    graders_path = os.path.join(WSP_DIR, "v4_graders.py")
    protocol_sha = sha256_file(protocol_path) if (protocol_path and os.path.exists(protocol_path)) else None

    # Load exact ordered items & dataset hashes
    bench_items = {}
    bench_file_sha = {}
    bench_item_ids = {}
    for b in BENCHMARKS:
        lim = bench_limits.get(b, 0)
        if lim <= 0:
            continue
        items, fsha = _load_split_items(split_kind, b, lim)
        bench_items[b] = items
        bench_file_sha[b] = fsha
        bench_item_ids[b] = [str(x["id"]) for x in items]

    prov = collect_run_provenance(
        runner_name=f"v4_thinking_{split_kind}",
        model_dirs={"base": base_dir, "instruct": inst_dir},
        effective_settings={
            "size": size_label,
            "split_kind": split_kind,
            "bench_limits": {b: len(bench_items[b]) for b in bench_items},
            "max_tokens_off": max_tokens_off,
            "max_tokens_on": max_tokens_on,
            "decoding_base": decoding_base,
            "seeds": seeds,
            "frozen_edit": FROZEN_EDIT_NAME,
            "frozen_alphas": list(FROZEN_ALPHAS),
            "weight_edit_impl": "unified_cpu_stream_chunked_f32_to_bf16",
            "bs": 1,
        },
        include_dataset_manifest=False,
    )
    prov["code_sha256"][os.path.basename(script_path)] = sha256_file(script_path)
    prov["code_sha256"]["v4_graders.py"] = sha256_file(graders_path)
    prov["code_sha256"]["v4_scoring.py"] = sha256_file(os.path.join(WSP_DIR, "v4_scoring.py"))
    prov["protocol_sha256"] = protocol_sha
    prov["v4_dataset_manifest"] = {
        "split_kind": split_kind,
        "files_sha256": bench_file_sha,
        "ordered_item_ids": bench_item_ids,
        "grader_versions": GRADER_VERSIONS,
    }

    print(f"\n======================================================================", flush=True)
    print(f"  v4_thinking ({split_kind.upper()}) | Qwen3.5-{size_label} | run_id={prov['run_id']}", flush=True)
    print(f"======================================================================", flush=True)

    # Save base & instruct weight chunks once so ALL 4 sizes use the identical unified CPU edit path
    tmp_dir = tempfile.mkdtemp(prefix=f"wsp_v4_{size_label}_")
    art_dir = os.path.join(out_dir, "artifacts")
    os.makedirs(art_dir, exist_ok=True)
    try:
        base_model, _ = load_model(Path(base_dir), strict=False)
        n_chunks = save_weight_chunks(base_model, tmp_dir, "base", n_chunks=6)
        del base_model
        gc.collect()
        mx.clear_cache()

        inst_model, _ = load_model(Path(inst_dir), strict=False)
        save_weight_chunks(inst_model, tmp_dir, "inst", n_chunks=n_chunks)
        tokenizer = load_tokenizer(Path(inst_dir))

        # Verify chat template on both modes before any inference
        _ = render_verified_chat_prompt(tokenizer, "2 + 2 = ?", enable_thinking=False)
        _ = render_verified_chat_prompt(tokenizer, "2 + 2 = ?", enable_thinking=True)
        print(f"  Chat template verified (thinking=False & thinking=True suffixes exact)", flush=True)

        summary_conditions = {}
        for ckpt_label, alphas in [("instruct", (1.0, 1.0, 1.0, 1.0)), (FROZEN_EDIT_NAME, FROZEN_ALPHAS)]:
            if ckpt_label == FROZEN_EDIT_NAME:
                print(f"  Applying unified CPU-stream edit {FROZEN_EDIT_NAME} {alphas}...", flush=True)
                _apply_tv_unified_cpu(inst_model, tmp_dir, n_chunks, alphas)

            for mode_lbl, en_think, cap_map in [
                ("off", False, max_tokens_off),
                ("on", True, max_tokens_on),
            ]:
                for seed in seeds:
                    cond_key = f"{ckpt_label}__think_{mode_lbl}__seed{seed}"
                    jsonl_path = os.path.join(art_dir, f"v4_{split_kind}_{size_label}_{cond_key}.jsonl")
                    binding_obj = {
                        "size": size_label,
                        "split_kind": split_kind,
                        "ckpt_label": ckpt_label,
                        "alphas": list(alphas),
                        "thinking_mode": mode_lbl,
                        "seed": seed,
                        "base_ckpt_fp": prov["checkpoints"]["base"]["checkpoint_fingerprint"],
                        "inst_ckpt_fp": prov["checkpoints"]["instruct"]["checkpoint_fingerprint"],
                        "script_sha256": prov["code_sha256"][os.path.basename(script_path)],
                        "graders_sha256": prov["code_sha256"]["v4_graders.py"],
                        "scoring_sha256": prov["code_sha256"]["v4_scoring.py"],
                        "protocol_sha256": protocol_sha,
                        "files_sha256": bench_file_sha,
                        "decoding_base": decoding_base,
                        "cap_map": cap_map,
                    }
                    b_hash = _binding_hash(binding_obj)
                    cached = _load_verified_cache(jsonl_path, b_hash)
                    reused_cnt = 0
                    records_by_bench = {b: [] for b in bench_items}

                    print(f"  [{size_label} | {ckpt_label} | think={mode_lbl} | seed={seed}] (cached={len(cached)})", flush=True)
                    with open(jsonl_path, "a") as jf:
                        for b, items in bench_items.items():
                            dec = dict(decoding_base)
                            dec["seed"] = seed
                            dec["max_tokens"] = int(cap_map[b])
                            if b == "humaneval_plus" and decoding_base.get("presence_penalty_code") is not None:
                                dec["presence_penalty"] = float(decoding_base["presence_penalty_code"])
                            dec.pop("presence_penalty_code", None)
                            t_b = time.time()
                            for it in items:
                                key = (b, str(it["id"]))
                                if key in cached:
                                    records_by_bench[b].append(cached[key])
                                    reused_cnt += 1
                                    continue

                                user_p = build_benchmark_user_prompt(b, it)
                                rendered = render_verified_chat_prompt(tokenizer, user_p, enable_thinking=en_think)
                                gen = generate_one_bs1(inst_model, tokenizer, rendered, dec)
                                sp = split_thinking_response(gen["raw_generation"], enable_thinking=en_think)
                                rep_info = detect_repetition(gen["raw_generation"])
                                gr = grade_item(b, it, sp["final_text"])

                                rec = {
                                    "origin_run_id": prov["run_id"],
                                    "origin_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                    "protocol_binding_hash": b_hash,
                                    "benchmark": b,
                                    "item_id": str(it["id"]),
                                    "size": size_label,
                                    "checkpoint_label": ckpt_label,
                                    "checkpoint_fingerprint": prov["checkpoints"]["instruct"]["checkpoint_fingerprint"],
                                    "edit_alphas": list(alphas),
                                    "thinking_mode": mode_lbl,
                                    "seed": seed,
                                    "decoding_settings": dec,
                                    "rendered_prompt": rendered,
                                    "raw_generation": gen["raw_generation"],
                                    "reasoning_text": sp["reasoning_text"],
                                    "final_text": sp["final_text"],
                                    "extracted_answer": gr.get("extracted_answer"),
                                    "grader_result": gr,
                                    "grader_version": gr.get("grader_version"),
                                    "ok": int(gr["ok"]),
                                    "n_tokens": gen["n_tokens"],
                                    "stop_reason": gen["stop_reason"],
                                    "hit_cap": gen["hit_cap"],
                                    "has_final_answer": bool(gr.get("has_final_answer", False)),
                                    "thinking_closed": sp["thinking_closed"],
                                    "spurious_think_tag": sp["spurious_think_tag"],
                                    "repetition_flag": rep_info["repetition_flag"],
                                    "max_char_ngram_repeats": rep_info["max_char_ngram_repeats"],
                                    "max_word_ngram_repeats": rep_info["max_word_ngram_repeats"],
                                    "elapsed_s": gen["elapsed_s"],
                                }
                                rec = apply_primary_scoring(rec)
                                jf.write(json.dumps(rec) + "\n")
                                jf.flush()
                                records_by_bench[b].append(rec)
                                print(
                                    f"      [{b}:{it['id']}] ok={rec['ok']} tok={rec['n_tokens']} "
                                    f"cap={int(rec['hit_cap'])} closed={int(rec['thinking_closed'])} "
                                    f"rep={int(rec['repetition_flag'])} ({rec['elapsed_s']:.1f}s)",
                                    flush=True,
                                )
                                gc.collect()
                                mx.clear_cache()

                            recs = records_by_bench[b]
                            n = len(recs)
                            acc = sum(r["ok"] for r in recs) / n
                            caps = sum(r["hit_cap"] for r in recs)
                            unclosed = sum(not r["thinking_closed"] for r in recs)
                            reps = sum(r["repetition_flag"] for r in recs)
                            toks = [r["n_tokens"] for r in recs]
                            tot_s = sum(r["elapsed_s"] for r in recs)
                            tps = sum(toks) / max(tot_s, 1e-6)
                            print(
                                f"    {b:14s}: acc={acc*100:5.1f}% ({sum(r['ok'] for r in recs)}/{n}) | "
                                f"cap={caps}/{n} unclosed={unclosed}/{n} rep={reps}/{n} | "
                                f"tok mean={np.mean(toks):.0f} p90={np.quantile(toks,0.9):.0f} max={max(toks)} | "
                                f"{tps:.1f} tok/s ({tot_s/n:.1f}s/item)",
                                flush=True,
                            )

                    # Aggregate condition stats
                    cond_stats = {}
                    for b, recs in records_by_bench.items():
                        n = len(recs)
                        toks = [r["n_tokens"] for r in recs]
                        tot_s = sum(r["elapsed_s"] for r in recs)
                        cond_stats[b] = {
                            "n": n,
                            "correct": int(sum(r["ok"] for r in recs)),
                            "acc": round(sum(r["ok"] for r in recs) / n, 5),
                            "flags": [int(r["ok"]) for r in recs],
                            "hit_cap_count": int(sum(r["hit_cap"] for r in recs)),
                            "missing_answer_count": int(sum(not r["has_final_answer"] for r in recs)),
                            "thinking_unclosed_count": int(sum(not r["thinking_closed"] for r in recs)),
                            "repetition_count": int(sum(r["repetition_flag"] for r in recs)),
                            "mean_tokens": round(float(np.mean(toks)), 1),
                            "median_tokens": round(float(np.median(toks)), 1),
                            "p90_tokens": round(float(np.quantile(toks, 0.90)), 1),
                            "max_tokens_seen": int(max(toks)),
                            "mean_elapsed_s": round(tot_s / n, 2),
                            "tokens_per_sec": round(sum(toks) / max(tot_s, 1e-6), 2),
                        }
                    summary_conditions[cond_key] = {
                        "jsonl_path": os.path.relpath(jsonl_path, out_dir),
                        "protocol_binding_hash": b_hash,
                        "reused_cached_items": reused_cnt,
                        "by_benchmark": cond_stats,
                    }

        del inst_model
        gc.collect()
        mx.clear_cache()
    finally:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    rep_path = os.path.join(out_dir, f"v4_{split_kind}_{size_label}.json")
    with open(rep_path, "w") as f:
        json.dump(
            {
                "run_id": prov["run_id"],
                "size": size_label,
                "split_kind": split_kind,
                "provenance": prov,
                "conditions": summary_conditions,
            },
            f,
            indent=2,
        )
    print(f"Saved -> {rep_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], default="pilot")
    ap.add_argument("--sizes", nargs="+", default=["0.8B", "9B"])
    ap.add_argument("--out-dir", default=os.path.join(WSP_DIR, "results", "v4_thinking", "pilot"))
    ap.add_argument("--math-n", type=int, default=10)
    ap.add_argument("--ifeval-n", type=int, default=10)
    ap.add_argument("--humaneval-n", type=int, default=10)
    ap.add_argument("--cap-off-math", type=int, default=2048)
    ap.add_argument("--cap-off-ifeval", type=int, default=1024)
    ap.add_argument("--cap-off-humaneval", type=int, default=1024)
    ap.add_argument("--cap-on-math", type=int, default=4096)
    ap.add_argument("--cap-on-ifeval", type=int, default=2048)
    ap.add_argument("--cap-on-humaneval", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--presence-penalty", type=float, default=1.5)
    ap.add_argument("--presence-penalty-code", type=float, default=None)
    ap.add_argument("--presence-context-size", type=int, default=4096)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--protocol-path", default=None)
    ap.add_argument("--verify-edit-parity", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.verify_edit_parity:
        parity = verify_cpu_gpu_edit_parity("0.8B")
        with open(os.path.join(args.out_dir, "cpu_gpu_edit_parity_0.8B.json"), "w") as f:
            json.dump(parity, f, indent=2)

    bench_limits = {
        "math500": args.math_n,
        "ifeval": args.ifeval_n,
        "humaneval_plus": args.humaneval_n,
    }
    max_tokens_off = {
        "math500": args.cap_off_math,
        "ifeval": args.cap_off_ifeval,
        "humaneval_plus": args.cap_off_humaneval,
    }
    max_tokens_on = {
        "math500": args.cap_on_math,
        "ifeval": args.cap_on_ifeval,
        "humaneval_plus": args.cap_on_humaneval,
    }
    decoding_base = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "presence_penalty": args.presence_penalty,
        "presence_penalty_code": args.presence_penalty_code,
        "presence_context_size": args.presence_context_size,
    }

    for sz in args.sizes:
        run_size_v4(
            size_label=sz,
            split_kind=args.split,
            out_dir=args.out_dir,
            bench_limits=bench_limits,
            max_tokens_off=max_tokens_off,
            max_tokens_on=max_tokens_on,
            decoding_base=decoding_base,
            seeds=args.seeds,
            protocol_path=args.protocol_path,
        )


if __name__ == "__main__":
    main()
