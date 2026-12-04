"""
Download Qwen3.5 Base & Instruct checkpoints into wsp_scaling/models/ via huggingface_hub.
"""
import argparse, os
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

REPO_MAP = {
    "0.8B": ("Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-0.8B"),
    "2B":   ("Qwen/Qwen3.5-2B-Base",   "Qwen/Qwen3.5-2B"),
    "4B":   ("Qwen/Qwen3.5-4B-Base",   "Qwen/Qwen3.5-4B"),
    "9B":   ("Qwen/Qwen3.5-9B-Base",   "Qwen/Qwen3.5-9B"),
}


def download_pair(size: str, variants=("base", "instruct")):
    os.makedirs(MODELS_DIR, exist_ok=True)
    base_repo, inst_repo = REPO_MAP[size]
    targets = []
    if "base" in variants:
        targets.append((base_repo, os.path.join(MODELS_DIR, f"Qwen3.5-{size}-Base")))
    if "instruct" in variants:
        targets.append((inst_repo, os.path.join(MODELS_DIR, f"Qwen3.5-{size}")))
    for repo, local_dir in targets:
        print(f"Downloading {repo} -> {local_dir} ...", flush=True)
        snapshot_download(repo_id=repo, local_dir=local_dir)
        print(f"Finished {repo}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["0.8B"], choices=list(REPO_MAP.keys()))
    ap.add_argument("--variants", nargs="+", default=["base", "instruct"], choices=["base", "instruct"])
    args = ap.parse_args()
    for sz in args.sizes:
        download_pair(sz, args.variants)
