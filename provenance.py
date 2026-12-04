"""
Shared Pre-Run Provenance & Dataset Manifest Helper.

Called BEFORE model evaluation so metadata captures the exact frozen code,
checkpoint weight contents, tokenizer/templates, and ordered question manifests
that actually ran (never affected by post-start file edits).
"""
import datetime, glob, hashlib, json, os, platform, uuid
import numpy as np

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WSP_DIR, "data")


def sha256_file(path: str) -> str | None:
    """Fast hardware-accelerated full-content SHA256 (detects any same-size weight/data edit)."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def _item_id(it: dict) -> str:
    if "id" in it and it["id"] is not None:
        return str(it["id"])
    raw = json.dumps(it, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return "h_" + hashlib.sha256(raw).hexdigest()[:12]


def hash_checkpoint_dir(model_dir: str) -> dict:
    """Content-hashes config, tokenizer/templates, index, and ALL safetensors weight shards."""
    meta_files = ["config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
    meta_hashes = {fn: sha256_file(os.path.join(model_dir, fn)) for fn in meta_files if os.path.exists(os.path.join(model_dir, fn))}
    shards = sorted(os.path.basename(p) for p in glob.glob(os.path.join(model_dir, "*.safetensors")))
    shard_digests = {}
    for s in shards:
        fp = os.path.join(model_dir, s)
        shard_digests[s] = {"bytes": os.path.getsize(fp), "sha256": sha256_file(fp)}
    combined = hashlib.sha256(json.dumps({"meta": meta_hashes, "shards": shard_digests}, sort_keys=True).encode()).hexdigest()[:24]
    return {"path": model_dir, "checkpoint_fingerprint": combined, "meta_sha256": meta_hashes, "weight_shards": shard_digests}


def build_dataset_manifest(mmlu_dev_limit: int = 140, arc_dev_limit: int = 120, hs_dev_limit: int = 120, wg_dev_limit: int = 120, gsm8k_test_limit: int = 100, gsm8k_dev_limit: int = 0, wt2_dev_chunks: int = 8) -> dict:
    """Hashes cached dataset files and records exact ordered DEV/TEST item IDs + WT2 boundaries."""
    data_files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATA_DIR, "*.json")))
    file_hashes = {fn: sha256_file(os.path.join(DATA_DIR, fn)) for fn in data_files}

    def _load(name):
        fp = os.path.join(DATA_DIR, f"{name}.json")
        return json.load(open(fp)) if os.path.exists(fp) else []

    # Exact stratified MMLU-Pro DEV IDs (matches mlx_eval._get_cached_mmlu round-robin)
    mmlu_dev_all = _load("mmlu_pro_dev")
    by_cat = {}
    for it in mmlu_dev_all:
        by_cat.setdefault(it.get("category", "all"), []).append(it)
    cats = sorted(by_cat.keys())
    mmlu_dev_strat = []
    idx_c = 0
    while len(mmlu_dev_strat) < min(mmlu_dev_limit, len(mmlu_dev_all)):
        progressed = False
        for c in cats:
            if idx_c < len(by_cat[c]) and len(mmlu_dev_strat) < mmlu_dev_limit:
                mmlu_dev_strat.append(by_cat[c][idx_c])
                progressed = True
        if not progressed:
            break
        idx_c += 1

    gsm = _load("gsm8k_splits")
    dev_ids = {
        "arc_challenge": [_item_id(x) for x in _load("arc_challenge_dev")[:arc_dev_limit]],
        "mmlu_pro": [_item_id(x) for x in mmlu_dev_strat],
        "hellaswag": [_item_id(x) for x in _load("hellaswag_dev")[:hs_dev_limit]],
        "winogrande": [_item_id(x) for x in _load("winogrande_dev")[:wg_dev_limit]],
    }
    if gsm8k_dev_limit and isinstance(gsm, dict):
        dev_ids["gsm8k"] = [_item_id(x) for x in gsm.get("dev", [])[:gsm8k_dev_limit]]
    test_ids = {
        "arc_challenge": [_item_id(x) for x in _load("arc_challenge_test")],
        "mmlu_pro": [_item_id(x) for x in _load("mmlu_pro_test")],
        "hellaswag": [_item_id(x) for x in _load("hellaswag_test")],
        "winogrande": [_item_id(x) for x in _load("winogrande_test")],
        "gsm8k": [_item_id(x) for x in (gsm.get("test", [])[:gsm8k_test_limit] if isinstance(gsm, dict) else [])],
    }
    manifest_digest = hashlib.sha256(
        json.dumps({"files": file_hashes, "dev_ids": dev_ids, "test_ids": test_ids}, sort_keys=True).encode()
    ).hexdigest()[:24]
    return {
        "manifest_digest": manifest_digest,
        "dataset_files_sha256": file_hashes,
        "dev_item_ids": dev_ids,
        "test_item_ids": test_ids,
        "wikitext2_settings": {"dev_chunks": wt2_dev_chunks, "test_chunks": 100, "chunk_len": 512, "scored_tokens_per_chunk": 511, "test_scored_tokens": 51100},
    }


def collect_run_provenance(
    runner_name: str,
    model_dirs: dict[str, str],
    effective_settings: dict,
    include_dataset_manifest: bool = True,
) -> dict:
    """
    Collects complete pre-run provenance (unique run_id, dependency versions, code SHA256s,
    full content-hashed checkpoint fingerprints, ordered dataset manifests, and effective settings).
    """
    pkgs = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("mlx", "mlx_lm", "transformers", "datasets", "safetensors"):
        try:
            m = __import__(mod)
            pkgs[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            pkgs[mod] = "unavailable"

    code_files = [
        "provenance.py", "benchmarks.py", "stats.py", "mlx_eval.py",
        "diagnostics.py", "interventions.py", "run_study.py",
        "directional_wsp.py", "chat_if_eval.py", "summarize_scaling.py",
    ]
    code_hashes = {fn: sha256_file(os.path.join(WSP_DIR, fn)) for fn in code_files if os.path.exists(os.path.join(WSP_DIR, fn))}

    ckpt_info = {label: hash_checkpoint_dir(d) for label, d in model_dirs.items() if d}
    prov = {
        "run_id": f"{runner_name}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}",
        "runner": runner_name,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "packages": pkgs,
        "code_sha256": code_hashes,
        "checkpoints": ckpt_info,
        "effective_settings": effective_settings,
    }
    if include_dataset_manifest:
        prov["dataset_manifest"] = build_dataset_manifest(
            gsm8k_test_limit=int(effective_settings.get("gsm8k_test", effective_settings.get("test_n", effective_settings.get("gsm8k_n", 100)))),
            gsm8k_dev_limit=int(effective_settings.get("dev_n", 0)),
            wt2_dev_chunks=10 if runner_name == "directional_wsp" else 8
        )
    return prov
