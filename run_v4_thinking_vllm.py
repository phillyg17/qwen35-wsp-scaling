"""
v4_thinking Cloud H100/CUDA Runner (vLLM BF16) — Frozen Task-Vector Evaluation Under Thinking Off vs On.

Evaluates frozen unedited Instruct vs frozen `tv_asym_fa1.10_mlp0.75_dn0.80`
(DeltaNet 0.80, FullAttn 1.10, MLP 0.75, Other 0.85; zero DEV search) in BF16
across Option A (480 MATH-500 + 521 Official IFEval + 150 HumanEval+ = 1,151 items)
or Option C subsets in both `thinking=off` and `thinking=on` modes with standardized
`max_tokens=32768`.

Key safeguards:
  - Uses `safetensors.safe_open` CPU float32->bf16 streaming for the exact frozen
    language-model Task-Vector edit (matching MLX CPU blend semantics identically).
  - Verifies exact official Qwen3.5 chat-template thinking suffixes before inference.
  - Passes exact `prompt_token_ids` (`add_special_tokens=False`) to vLLM with
    `skip_special_tokens=True` (preserving non-special `<think>` / `</think>` tokens
    while stripping `<|im_end|>` / `<|endoftext|>`).
  - Runs each `(size, checkpoint)` in an isolated child process so CUDA/vLLM memory
    is 100% reclaimed between model loads.
  - Flushes provenance-bound JSONL records every `--chunk-size` items (crash-safe & resumable).
  - Supports `--batch-parity-check` (`max_num_seqs=1` vs batched greedy check on 0.8B).
"""
import argparse, concurrent.futures, datetime, gc, glob, hashlib, inspect, json, os, platform, shutil, subprocess, sys, time, uuid
from pathlib import Path
import numpy as np

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from v4_scoring import apply_primary_scoring
from provenance import collect_run_provenance, hash_checkpoint_dir, sha256_file
from v4_graders import (
    GRADER_VERSIONS,
    build_benchmark_user_prompt,
    detect_repetition,
    grade_item,
    split_thinking_response,
)

DATA_V4 = os.path.join(WSP_DIR, "data_v4")

SIZE_REPOS = {
    "0.8B": ("Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-0.8B"),
    "2B":   ("Qwen/Qwen3.5-2B-Base",   "Qwen/Qwen3.5-2B"),
    "4B":   ("Qwen/Qwen3.5-4B-Base",   "Qwen/Qwen3.5-4B"),
    "9B":   ("Qwen/Qwen3.5-9B-Base",   "Qwen/Qwen3.5-9B"),
}

FROZEN_EDIT_NAME = "tv_asym_fa1.10_mlp0.75_dn0.80"
FROZEN_ALPHAS = (0.80, 1.10, 0.75, 0.85)
BENCHMARKS = ("math500", "ifeval", "humaneval_plus")
QWEN35_EOS_IDS = [248044, 248046]  # <|endoftext|>, <|im_end|>


def ensure_hf_model(repo_id: str, models_root: str) -> str:
    """Downloads a HuggingFace checkpoint into `models_root/<name>` if not already present."""
    from huggingface_hub import snapshot_download

    local_dir = os.path.join(models_root, repo_id.split("/")[-1])
    if os.path.isdir(local_dir) and glob.glob(os.path.join(local_dir, "*.safetensors")):
        print(f"  [Cache hit] {local_dir}", flush=True)
        return local_dir
    os.makedirs(local_dir, exist_ok=True)
    print(f"  [Downloading] {repo_id} -> {local_dir} ...", flush=True)
    t0 = time.time()
    snapshot_download(repo_id=repo_id, local_dir=local_dir)
    print(f"  [Downloaded] {repo_id} in {time.time() - t0:.1f}s", flush=True)
    return local_dir


def build_edited_hf_checkpoint(
    base_dir: str,
    inst_dir: str,
    edited_dir: str,
    alphas: tuple[float, float, float, float] = FROZEN_ALPHAS,
) -> dict:
    """
    Constructs `W_edited = W_base + alpha * (W_inst - W_base)` in CPU float32 -> original dtype
    streaming shard-by-shard with `safetensors.safe_open`.

    Language-model & lm_head keys use the exact module rules from the MLX study:
      - `linear_attn.` -> alpha_lin (0.80)
      - `self_attn.`   -> alpha_fa  (1.10)
      - `.mlp.`        -> alpha_mlp (0.75)
      - other LM keys  -> alpha_other (0.85)
    Vision (`model.visual.*`) and MTP (`mtp.*`) tensors are copied untouched (text-only eval).
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    meta_marker = os.path.join(edited_dir, "wsp_edit_meta.json")
    expected_cfg = {
        "edit_name": FROZEN_EDIT_NAME,
        "alphas": list(alphas),
        "base_fp": hash_checkpoint_dir(base_dir)["checkpoint_fingerprint"],
        "inst_fp": hash_checkpoint_dir(inst_dir)["checkpoint_fingerprint"],
    }
    if os.path.exists(meta_marker):
        try:
            prev = json.load(open(meta_marker))
            if (
                prev.get("edit_name") == expected_cfg["edit_name"]
                and prev.get("alphas") == expected_cfg["alphas"]
                and prev.get("base_fp") == expected_cfg["base_fp"]
                and prev.get("inst_fp") == expected_cfg["inst_fp"]
            ):
                print(f"  [Edited checkpoint cache hit] {edited_dir}", flush=True)
                return prev
        except Exception:
            pass

    if os.path.exists(edited_dir):
        shutil.rmtree(edited_dir)
    os.makedirs(edited_dir, exist_ok=True)

    # Copy all non-safetensors metadata/tokenizer/config files verbatim
    for fn in os.listdir(inst_dir):
        src = os.path.join(inst_dir, fn)
        dst = os.path.join(edited_dir, fn)
        if os.path.isfile(src) and not fn.endswith(".safetensors"):
            shutil.copy2(src, dst)

    # Map base key -> shard path
    base_index = os.path.join(base_dir, "model.safetensors.index.json")
    base_key_to_shard = {}
    if os.path.exists(base_index):
        wm = json.load(open(base_index))["weight_map"]
        for k, sh in wm.items():
            base_key_to_shard[k] = os.path.join(base_dir, sh)
    else:
        for sp in sorted(glob.glob(os.path.join(base_dir, "*.safetensors"))):
            with safe_open(sp, framework="pt", device="cpu") as f:
                for k in f.keys():
                    base_key_to_shard[k] = sp

    alpha_lin, alpha_fa, alpha_mlp, alpha_other = alphas
    inst_shards = sorted(glob.glob(os.path.join(inst_dir, "*.safetensors")))
    open_base_handles = {}

    def _get_base_tensor(k: str):
        sp = base_key_to_shard.get(k)
        if sp is None:
            return None
        if sp not in open_base_handles:
            open_base_handles[sp] = safe_open(sp, framework="pt", device="cpu")
        return open_base_handles[sp].get_tensor(k)

    counts = {"linear_attn": 0, "self_attn": 0, "mlp": 0, "other_lm": 0, "untouched_visual_mtp": 0, "unmatched": 0}
    t0 = time.time()
    for sp in inst_shards:
        out_tensors = {}
        with safe_open(sp, framework="pt", device="cpu") as f_inst:
            meta = f_inst.metadata() or {}
            for k in f_inst.keys():
                iw = f_inst.get_tensor(k)
                if k.startswith("model.visual.") or k.startswith("mtp."):
                    out_tensors[k] = iw
                    counts["untouched_visual_mtp"] += 1
                    continue
                bw = _get_base_tensor(k)
                if bw is None or bw.shape != iw.shape:
                    out_tensors[k] = iw
                    counts["unmatched"] += 1
                    continue
                if "linear_attn." in k:
                    a = alpha_lin
                    counts["linear_attn"] += 1
                elif "self_attn." in k:
                    a = alpha_fa
                    counts["self_attn"] += 1
                elif ".mlp." in k:
                    a = alpha_mlp
                    counts["mlp"] += 1
                else:
                    a = alpha_other
                    counts["other_lm"] += 1
                if abs(a - 1.0) < 1e-6:
                    out_tensors[k] = iw
                else:
                    w_new = (bw.to(torch.float32) + a * (iw.to(torch.float32) - bw.to(torch.float32))).to(iw.dtype)
                    out_tensors[k] = w_new
        save_file(out_tensors, os.path.join(edited_dir, os.path.basename(sp)), metadata=meta)
        del out_tensors
        gc.collect()

    open_base_handles.clear()
    gc.collect()
    res = dict(expected_cfg)
    res["tensor_counts"] = counts
    res["build_elapsed_s"] = round(time.time() - t0, 2)
    res["edited_fp"] = hash_checkpoint_dir(edited_dir)["checkpoint_fingerprint"]
    with open(meta_marker, "w") as f:
        json.dump(res, f, indent=2)
    print(f"  [Built edited ckpt] {edited_dir} in {res['build_elapsed_s']}s | counts={counts}", flush=True)
    return res


def render_verified_chat_prompt(tokenizer, user_prompt: str, enable_thinking: bool) -> str:
    """Renders Qwen3.5 official chat template and verifies exact thinking-switch suffix."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(enable_thinking),
    )
    expected_suffix = (
        "<|im_start|>assistant\n<think>\n"
        if enable_thinking
        else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    if not rendered.endswith(expected_suffix):
        raise AssertionError(
            f"Chat template verification failed for enable_thinking={enable_thinking}! "
            f"Suffix was: {rendered[-60:]!r}"
        )
    return rendered


def _load_split_items(split_kind: str, bench: str, limit: int | None) -> tuple[list[dict], str]:
    suffix = "pilot" if split_kind == "pilot" else "final_pool"
    fp = os.path.join(DATA_V4, f"{bench}_{suffix}.json")
    with open(fp) as f:
        items = json.load(f)
    if limit is not None and limit > 0:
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


def _create_vllm_engine(
    model_dir: str,
    max_model_len: int,
    gpu_mem_util: float,
    max_num_seqs: int | None = None,
    seed: int = 42,
):
    from vllm import LLM

    kwargs = dict(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=int(max_model_len),
        gpu_memory_utilization=float(gpu_mem_util),
        seed=int(seed),
    )
    if max_num_seqs is not None:
        kwargs["max_num_seqs"] = int(max_num_seqs)

    # Enable --language-model-only if supported by installed vLLM version
    sig = inspect.signature(LLM.__init__)
    if "language_model_only" in sig.parameters:
        kwargs["language_model_only"] = True
    else:
        # EngineArgs also accepts language_model_only via **kwargs in vLLM >= 0.17
        try:
            from vllm.engine.arg_utils import EngineArgs
            if "language_model_only" in inspect.signature(EngineArgs.__init__).parameters:
                kwargs["language_model_only"] = True
        except Exception:
            pass

    print(f"  [vLLM init] kwargs={kwargs}", flush=True)
    return LLM(**kwargs)


def _build_sampling_params(dec: dict):
    from vllm import SamplingParams

    temp = float(dec["temperature"])
    if temp == 0.0:
        return SamplingParams(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            max_tokens=int(dec["max_tokens"]),
            seed=int(dec["seed"]),
            skip_special_tokens=True,
            stop_token_ids=QWEN35_EOS_IDS,
        )
    top_k = int(dec["top_k"])
    return SamplingParams(
        temperature=temp,
        top_p=float(dec["top_p"]),
        top_k=top_k if top_k > 0 else -1,
        presence_penalty=float(dec.get("presence_penalty", 0.0)),
        repetition_penalty=float(dec.get("repetition_penalty", 1.0)),
        max_tokens=int(dec["max_tokens"]),
        seed=int(dec["seed"]),
        skip_special_tokens=True,
        stop_token_ids=QWEN35_EOS_IDS,
    )


def _grade_chunk(bench: str, chunk_items: list[dict], final_texts: list[str], grade_workers: int = 8) -> list[dict]:
    if bench == "humaneval_plus" and grade_workers > 1 and len(chunk_items) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=grade_workers) as ex:
            return list(ex.map(lambda pair: grade_item(bench, pair[0], pair[1]), zip(chunk_items, final_texts)))
    return [grade_item(bench, it, ft) for it, ft in zip(chunk_items, final_texts)]


def run_batch_parity_check(models_root: str, out_dir: str, max_model_len: int, gpu_mem_util: float):
    """Verifies exact bs=1 (`max_num_seqs=1`) vs batched (`max_num_seqs=32`) greedy agreement on 0.8B pilot."""
    from transformers import AutoTokenizer

    _, inst_repo = SIZE_REPOS["0.8B"]
    inst_dir = ensure_hf_model(inst_repo, models_root)
    tokenizer = AutoTokenizer.from_pretrained(inst_dir)
    items, _ = _load_split_items("pilot", "math500", 10)
    prompts = []
    for it in items:
        r = render_verified_chat_prompt(tokenizer, build_benchmark_user_prompt("math500", it), enable_thinking=False)
        prompts.append({"prompt_token_ids": tokenizer.encode(r, add_special_tokens=False)})

    dec = {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 0.0, "repetition_penalty": 1.0, "max_tokens": 1024, "seed": 42}
    sp = _build_sampling_params(dec)

    # Run bs=1
    llm1 = _create_vllm_engine(inst_dir, max_model_len=max_model_len, gpu_mem_util=gpu_mem_util, max_num_seqs=1, seed=42)
    outs1 = [llm1.generate([p], sp, use_tqdm=False)[0].outputs[0] for p in prompts]
    txts1 = [o.text for o in outs1]
    grades1 = [grade_item("math500", it, t)["ok"] for it, t in zip(items, txts1)]
    del llm1
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    # Run batched
    llmB = _create_vllm_engine(inst_dir, max_model_len=max_model_len, gpu_mem_util=gpu_mem_util, max_num_seqs=32, seed=42)
    outsB = [o.outputs[0] for o in llmB.generate(prompts, sp, use_tqdm=False)]
    txtsB = [o.text for o in outsB]
    gradesB = [grade_item("math500", it, t)["ok"] for it, t in zip(items, txtsB)]
    del llmB
    gc.collect()
    torch.cuda.empty_cache()

    exact_txt = sum(a == b for a, b in zip(txts1, txtsB))
    exact_grade = sum(a == b for a, b in zip(grades1, gradesB))
    report = {
        "size": "0.8B",
        "benchmark": "math500_pilot_10",
        "n": len(items),
        "exact_text_matches": exact_txt,
        "exact_grade_matches": exact_grade,
        "acc_bs1": sum(grades1) / len(items),
        "acc_batched": sum(gradesB) / len(items),
        "grades_bs1": grades1,
        "grades_batched": gradesB,
    }
    fp = os.path.join(out_dir, "h100_vllm_batch_parity_0.8B.json")
    with open(fp, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[H100 Batch Parity 0.8B] text_match={exact_txt}/{len(items)} grade_match={exact_grade}/{len(items)} -> {fp}", flush=True)


def run_single_checkpoint_worker(args):
    """Runs one `(size, checkpoint_label)` in a dedicated process so GPU memory is 100% clean."""
    import torch
    import vllm
    from transformers import AutoTokenizer

    size_label = args.worker_size
    ckpt_label = args.worker_ckpt
    base_repo, inst_repo = SIZE_REPOS[size_label]
    base_dir = ensure_hf_model(base_repo, args.models_root)
    inst_dir = ensure_hf_model(inst_repo, args.models_root)

    alphas = (1.0, 1.0, 1.0, 1.0) if ckpt_label == "instruct" else FROZEN_ALPHAS
    if ckpt_label == FROZEN_EDIT_NAME:
        edited_dir = os.path.join(args.models_root, f"edited_{size_label}_{FROZEN_EDIT_NAME}")
        edit_meta = build_edited_hf_checkpoint(base_dir, inst_dir, edited_dir, alphas)
        serve_dir = edited_dir
    else:
        edit_meta = None
        serve_dir = inst_dir

    active_benchmarks = tuple(args.benchmarks)
    bench_limits = {
        "math500": args.math_n,
        "ifeval": args.ifeval_n,
        "humaneval_plus": args.humaneval_n,
        "mmlu_pro_v4": args.mmlu_pro_n,
        "gpqa_diamond": args.gpqa_n,
    }
    cap_off = {
        b: {
            "math500": args.cap_off_math,
            "ifeval": args.cap_off_ifeval,
            "humaneval_plus": args.cap_off_humaneval,
            "mmlu_pro_v4": args.cap_off_mmlu_pro,
            "gpqa_diamond": args.cap_off_gpqa,
        }[b]
        for b in active_benchmarks
    }
    cap_on = {
        b: {
            "math500": args.cap_on_math,
            "ifeval": args.cap_on_ifeval,
            "humaneval_plus": args.cap_on_humaneval,
            "mmlu_pro_v4": args.cap_on_mmlu_pro,
            "gpqa_diamond": args.cap_on_gpqa,
        }[b]
        for b in active_benchmarks
    }
    decoding_base = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "presence_penalty": args.presence_penalty,
        "presence_context_size": "full_sequence_vllm",
    }

    bench_items, bench_file_sha, bench_item_ids = {}, {}, {}
    for b in active_benchmarks:
        lim = bench_limits[b]
        items, fsha = _load_split_items(args.split, b, lim if lim > 0 else None)
        bench_items[b] = items
        bench_file_sha[b] = fsha
        bench_item_ids[b] = [str(x["id"]) for x in items]

    script_path = os.path.abspath(__file__)
    graders_path = os.path.join(WSP_DIR, "v4_graders.py")
    protocol_sha = sha256_file(args.protocol_path) if (args.protocol_path and os.path.exists(args.protocol_path)) else None

    prov = collect_run_provenance(
        runner_name=f"v4_thinking_vllm_{args.split}",
        model_dirs={"base": base_dir, "instruct": inst_dir},
        effective_settings={
            "size": size_label,
            "checkpoint_label": ckpt_label,
            "split_kind": args.split,
            "backend": "vllm_cuda_bf16",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "vllm_version": getattr(vllm, "__version__", "unknown"),
            "torch_version": torch.__version__,
            "max_model_len": args.max_model_len,
            "chunk_size": args.chunk_size,
            "bench_counts": {b: len(bench_items[b]) for b in bench_items},
            "max_tokens_off": cap_off,
            "max_tokens_on": cap_on,
            "decoding_base": decoding_base,
            "seeds": args.seeds,
            "frozen_edit": FROZEN_EDIT_NAME,
            "frozen_alphas": list(FROZEN_ALPHAS),
            "weight_edit_impl": "cpu_safetensors_f32_to_bf16_lm_only",
        },
        include_dataset_manifest=False,
    )
    prov["code_sha256"][os.path.basename(script_path)] = sha256_file(script_path)
    prov["code_sha256"]["v4_graders.py"] = sha256_file(graders_path)
    prov["code_sha256"]["v4_scoring.py"] = sha256_file(os.path.join(WSP_DIR, "v4_scoring.py"))
    prov["protocol_sha256"] = protocol_sha
    prov["edit_meta"] = edit_meta
    prov["v4_dataset_manifest"] = {
        "split_kind": args.split,
        "files_sha256": bench_file_sha,
        "ordered_item_ids": bench_item_ids,
        "grader_versions": GRADER_VERSIONS,
    }

    tokenizer = AutoTokenizer.from_pretrained(inst_dir)
    # Verify chat template + non-special think token preservation before GPU allocation
    _ = render_verified_chat_prompt(tokenizer, "2 + 2 = ?", enable_thinking=False)
    _ = render_verified_chat_prompt(tokenizer, "2 + 2 = ?", enable_thinking=True)
    assert tokenizer.decode([248069], skip_special_tokens=True) == "</think>", "Tokenizer stripped </think>!"
    print(f"  [Verified] Chat templates exact & </think> preserved with skip_special_tokens=True", flush=True)

    art_dir = os.path.join(args.out_dir, "artifacts")
    os.makedirs(art_dir, exist_ok=True)

    # Check if all conditions for this (size, ckpt) are already 100% cached before loading GPU!
    pending_any = False
    for mode_lbl, en_think, cap_map in [("off", False, cap_off), ("on", True, cap_on)]:
        for seed in args.seeds:
            cond_key = f"{ckpt_label}__think_{mode_lbl}__seed{seed}"
            jsonl_path = os.path.join(art_dir, f"v4_{args.split}_{size_label}_{cond_key}.jsonl")
            binding_obj = {
                "size": size_label,
                "split_kind": args.split,
                "backend": "vllm_cuda_bf16",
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
            cached = _load_verified_cache(jsonl_path, _binding_hash(binding_obj))
            total_needed = sum(len(v) for v in bench_items.values())
            if len(cached) < total_needed:
                pending_any = True

    llm = None
    if pending_any:
        llm = _create_vllm_engine(
            serve_dir,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
            max_num_seqs=args.max_num_seqs,
            seed=args.seeds[0],
        )

    cond_summaries = {}
    for mode_lbl, en_think, cap_map in [("off", False, cap_off), ("on", True, cap_on)]:
        for seed in args.seeds:
            cond_key = f"{ckpt_label}__think_{mode_lbl}__seed{seed}"
            jsonl_path = os.path.join(art_dir, f"v4_{args.split}_{size_label}_{cond_key}.jsonl")
            binding_obj = {
                "size": size_label,
                "split_kind": args.split,
                "backend": "vllm_cuda_bf16",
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
            records_by_bench = {b: [] for b in active_benchmarks}

            print(f"\n  [{size_label} | {ckpt_label} | think={mode_lbl} | seed={seed}] (cached={len(cached)})", flush=True)
            with open(jsonl_path, "a") as jf:
                for b in active_benchmarks:
                    items = bench_items[b]
                    dec = dict(decoding_base)
                    dec["seed"] = seed
                    dec["max_tokens"] = int(cap_map[b])
                    sp_params = _build_sampling_params(dec)

                    # Separate cached vs pending while preserving final ordering
                    pending = []
                    for it in items:
                        key = (b, str(it["id"]))
                        if key in cached:
                            reused_cnt += 1
                        else:
                            pending.append(it)

                    if pending:
                        t_b = time.time()
                        done_in_b = len(items) - len(pending)
                        for start in range(0, len(pending), args.chunk_size):
                            chunk = pending[start : start + args.chunk_size]
                            rendered_list = [
                                render_verified_chat_prompt(tokenizer, build_benchmark_user_prompt(b, it), enable_thinking=en_think)
                                for it in chunk
                            ]
                            token_prompts = [
                                {"prompt_token_ids": tokenizer.encode(r, add_special_tokens=False)}
                                for r in rendered_list
                            ]
                            t_c = time.time()
                            req_outs = llm.generate(token_prompts, sp_params, use_tqdm=False)
                            chunk_gen_s = time.time() - t_c

                            raw_texts = [ro.outputs[0].text for ro in req_outs]
                            n_toks = [len(ro.outputs[0].token_ids) for ro in req_outs]
                            stop_reasons = [str(ro.outputs[0].finish_reason or "stop") for ro in req_outs]
                            splits = [split_thinking_response(rt, enable_thinking=en_think) for rt in raw_texts]
                            reps = [detect_repetition(rt) for rt in raw_texts]
                            grades = _grade_chunk(b, chunk, [s["final_text"] for s in splits], grade_workers=args.grade_workers)

                            tot_chunk_toks = max(sum(n_toks), 1)
                            for it, rend, rt, nt, sr, sp_r, rp, gr in zip(
                                chunk, rendered_list, raw_texts, n_toks, stop_reasons, splits, reps, grades
                            ):
                                item_s = round(chunk_gen_s * (nt / tot_chunk_toks), 3)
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
                                    "rendered_prompt": rend,
                                    "raw_generation": rt,
                                    "reasoning_text": sp_r["reasoning_text"],
                                    "final_text": sp_r["final_text"],
                                    "extracted_answer": gr.get("extracted_answer"),
                                    "grader_result": gr,
                                    "grader_version": gr.get("grader_version"),
                                    "ok": int(gr["ok"]),
                                    "n_tokens": int(nt),
                                    "stop_reason": sr,
                                    "hit_cap": bool(sr == "length"),
                                    "has_final_answer": bool(gr.get("has_final_answer", False)),
                                    "thinking_closed": sp_r["thinking_closed"],
                                    "spurious_think_tag": sp_r["spurious_think_tag"],
                                    "repetition_flag": rp["repetition_flag"],
                                    "max_char_ngram_repeats": rp["max_char_ngram_repeats"],
                                    "max_word_ngram_repeats": rp["max_word_ngram_repeats"],
                                    "elapsed_s": item_s,
                                }
                                rec = apply_primary_scoring(rec)
                                jf.write(json.dumps(rec) + "\n")
                                cached[(b, str(it["id"]))] = rec
                            jf.flush()
                            done_in_b += len(chunk)
                            c_caps = sum(1 for sr in stop_reasons if sr == "length")
                            c_ok = sum(cached[(b, str(it["id"]))]["ok"] for it in chunk)
                            print(
                                f"    [{b}] {done_in_b}/{len(items)} | chunk ok={c_ok}/{len(chunk)} "
                                f"cap32k={c_caps}/{len(chunk)} | tok_tot={tot_chunk_toks} "
                                f"({tot_chunk_toks / max(chunk_gen_s, 1e-6):.0f} tok/s, {chunk_gen_s:.1f}s)",
                                flush=True,
                            )

                    recs = [cached[(b, str(it["id"]))] for it in items]
                    records_by_bench[b] = recs
                    n = len(recs)
                    acc = sum(r["ok"] for r in recs) / n
                    caps = sum(r["hit_cap"] for r in recs)
                    unclosed = sum(not r["thinking_closed"] for r in recs)
                    reps_c = sum(r["repetition_flag"] for r in recs)
                    toks = [r["n_tokens"] for r in recs]
                    tot_s = sum(r["elapsed_s"] for r in recs)
                    print(
                        f"    SUMMARY {b:14s}: acc={acc*100:5.1f}% ({sum(r['ok'] for r in recs)}/{n}) | "
                        f"cap32k={caps}/{n} unclosed={unclosed}/{n} rep={reps_c}/{n} | "
                        f"tok mean={np.mean(toks):.0f} p90={np.quantile(toks, 0.9):.0f} max={max(toks)} | "
                        f"wall={tot_s:.1f}s ({sum(toks)/max(tot_s,1e-6):.0f} tok/s)",
                        flush=True,
                    )

            cond_stats = {}
            for b in active_benchmarks:
                recs = records_by_bench[b]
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
                    "total_elapsed_s": round(tot_s, 2),
                    "tokens_per_sec": round(sum(toks) / max(tot_s, 1e-6), 2),
                }
            cond_summaries[cond_key] = {
                "jsonl_path": os.path.relpath(jsonl_path, args.out_dir),
                "protocol_binding_hash": b_hash,
                "reused_cached_items": reused_cnt,
                "by_benchmark": cond_stats,
            }

    part_path = os.path.join(args.out_dir, f"v4_{args.split}_{size_label}_{ckpt_label}_part.json")
    with open(part_path, "w") as f:
        json.dump(
            {
                "run_id": prov["run_id"],
                "size": size_label,
                "checkpoint_label": ckpt_label,
                "split_kind": args.split,
                "provenance": prov,
                "conditions": cond_summaries,
            },
            f,
            indent=2,
        )
    print(f"  Saved worker summary -> {part_path}", flush=True)


def merge_size_summary(out_dir: str, split_kind: str, size_label: str):
    p_inst = os.path.join(out_dir, f"v4_{split_kind}_{size_label}_instruct_part.json")
    p_edit = os.path.join(out_dir, f"v4_{split_kind}_{size_label}_{FROZEN_EDIT_NAME}_part.json")
    if not (os.path.exists(p_inst) and os.path.exists(p_edit)):
        return
    d_inst = json.load(open(p_inst))
    d_edit = json.load(open(p_edit))
    merged = {
        "run_id": d_edit["run_id"],
        "size": size_label,
        "split_kind": split_kind,
        "provenance": d_edit["provenance"],
        "provenance_instruct": d_inst["provenance"],
        "conditions": {**d_inst["conditions"], **d_edit["conditions"]},
    }
    out_fp = os.path.join(out_dir, f"v4_{split_kind}_{size_label}.json")
    with open(out_fp, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Merged full size summary -> {out_fp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], default="final")
    ap.add_argument("--sizes", nargs="+", default=["0.8B", "2B", "4B", "9B"])
    ap.add_argument("--benchmarks", nargs="+", default=["math500", "ifeval", "humaneval_plus"])
    ap.add_argument("--models-root", default="/workspace/models")
    ap.add_argument("--out-dir", default=os.path.join(WSP_DIR, "results", "v4_thinking", "option_a_h100"))
    ap.add_argument("--math-n", type=int, default=480)
    ap.add_argument("--ifeval-n", type=int, default=521)
    ap.add_argument("--humaneval-n", type=int, default=150)
    ap.add_argument("--mmlu-pro-n", type=int, default=500)
    ap.add_argument("--gpqa-n", type=int, default=198)
    ap.add_argument("--cap-off-math", type=int, default=32768)
    ap.add_argument("--cap-off-ifeval", type=int, default=32768)
    ap.add_argument("--cap-off-humaneval", type=int, default=32768)
    ap.add_argument("--cap-off-mmlu-pro", type=int, default=32768)
    ap.add_argument("--cap-off-gpqa", type=int, default=32768)
    ap.add_argument("--cap-on-math", type=int, default=32768)
    ap.add_argument("--cap-on-ifeval", type=int, default=32768)
    ap.add_argument("--cap-on-humaneval", type=int, default=32768)
    ap.add_argument("--cap-on-mmlu-pro", type=int, default=32768)
    ap.add_argument("--cap-on-gpqa", type=int, default=32768)
    ap.add_argument("--max-model-len", type=int, default=36864)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--grade-workers", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--presence-penalty", type=float, default=1.5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--protocol-path", default=os.path.join(WSP_DIR, "results", "v4_thinking", "PROTOCOL.md"))
    ap.add_argument("--batch-parity-check", action="store_true")
    ap.add_argument("--cleanup-edited", action="store_true", help="Remove temporary edited checkpoint after each size finishes")
    ap.add_argument("--cleanup-all-models", action="store_true", help="Remove Base, Instruct, and edited checkpoints after each size finishes")
    # Internal single-checkpoint worker flags
    ap.add_argument("--worker-size", default=None)
    ap.add_argument("--worker-ckpt", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.models_root, exist_ok=True)

    if args.worker_size and args.worker_ckpt:
        run_single_checkpoint_worker(args)
        return

    if args.batch_parity_check:
        run_batch_parity_check(args.models_root, args.out_dir, args.max_model_len, args.gpu_mem_util)

    # Dispatch each (size, checkpoint) in a clean subprocess to guarantee zero CUDA memory carryover
    for sz in args.sizes:
        print(f"\n======================================================================", flush=True)
        print(f"  v4_thinking H100 vLLM ({args.split.upper()}) | Qwen3.5-{sz}", flush=True)
        print(f"======================================================================", flush=True)
        for ckpt in ("instruct", FROZEN_EDIT_NAME):
            cmd = [
                sys.executable,
                "-u",
                os.path.abspath(__file__),
                "--split", args.split,
                "--benchmarks", *args.benchmarks,
                "--models-root", args.models_root,
                "--out-dir", args.out_dir,
                "--math-n", str(args.math_n),
                "--ifeval-n", str(args.ifeval_n),
                "--humaneval-n", str(args.humaneval_n),
                "--mmlu-pro-n", str(args.mmlu_pro_n),
                "--gpqa-n", str(args.gpqa_n),
                "--cap-off-math", str(args.cap_off_math),
                "--cap-off-ifeval", str(args.cap_off_ifeval),
                "--cap-off-humaneval", str(args.cap_off_humaneval),
                "--cap-off-mmlu-pro", str(args.cap_off_mmlu_pro),
                "--cap-off-gpqa", str(args.cap_off_gpqa),
                "--cap-on-math", str(args.cap_on_math),
                "--cap-on-ifeval", str(args.cap_on_ifeval),
                "--cap-on-humaneval", str(args.cap_on_humaneval),
                "--cap-on-mmlu-pro", str(args.cap_on_mmlu_pro),
                "--cap-on-gpqa", str(args.cap_on_gpqa),
                "--max-model-len", str(args.max_model_len),
                "--gpu-mem-util", str(args.gpu_mem_util),
                "--chunk-size", str(args.chunk_size),
                "--grade-workers", str(args.grade_workers),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
                "--top-k", str(args.top_k),
                "--repetition-penalty", str(args.repetition_penalty),
                "--presence-penalty", str(args.presence_penalty),
                "--seeds", *[str(s) for s in args.seeds],
                "--protocol-path", args.protocol_path,
                "--worker-size", sz,
                "--worker-ckpt", ckpt,
            ]
            if args.max_num_seqs is not None:
                cmd.extend(["--max-num-seqs", str(args.max_num_seqs)])
            subprocess.run(cmd, check=True)

        merge_size_summary(args.out_dir, args.split, sz)

        if args.cleanup_edited or args.cleanup_all_models:
            ed = os.path.join(args.models_root, f"edited_{sz}_{FROZEN_EDIT_NAME}")
            if os.path.exists(ed):
                shutil.rmtree(ed, ignore_errors=True)
                print(f"  [Cleanup] Removed {ed}", flush=True)
        if args.cleanup_all_models:
            for repo in SIZE_REPOS[sz]:
                md = os.path.join(args.models_root, repo.split("/")[-1])
                if os.path.exists(md):
                    shutil.rmtree(md, ignore_errors=True)
                    print(f"  [Cleanup] Removed {md}", flush=True)


if __name__ == "__main__":
    main()
