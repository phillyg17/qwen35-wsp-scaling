#!/usr/bin/env bash
set -euo pipefail

echo "=== RunPod H100 v4_thinking Setup ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=/workspace/hf_cache
mkdir -p /workspace/hf_cache /workspace/models

# Install vLLM >= 0.17.0 (native Qwen3.5 qwen3_5 support) + official graders
pip install -U pip
pip install -U "vllm>=0.17.0" "transformers>=4.51.0" "huggingface_hub[hf_transfer]" safetensors \
    "math-verify==0.9.0" "evalplus==0.3.1" nltk langdetect immutabledict absl-py scipy

python3 -c "import vllm, torch, transformers; print('vLLM:', vllm.__version__, '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Transformers:', transformers.__version__)"

# Deterministically rebuild data_v4/ pilot & final pools + EvalPlus groundtruth + NLTK data
python3 setup_v4_benchmarks.py

# Verify rebuilt data_v4/ final pools match locked option_a_manifest.json SHA256s identically
python3 -c "
import json, hashlib
m = json.load(open('results/v4_thinking/option_a_manifest.json'))
for b, info in m['benchmarks'].items():
    fp = f'data_v4/{b}_final_pool.json'
    h = hashlib.sha256(open(fp, 'rb').read()).hexdigest()
    assert h == info['pool_file_sha256'], f'{b} pool hash mismatch: {h} != {info[\"pool_file_sha256\"]}'
    ids = [str(x['id']) for x in json.load(open(fp))]
    ih = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    assert ih == info['ordered_ids_sha256'], f'{b} IDs hash mismatch!'
    print(f'  [OK] {b}: n={len(ids)} exact SHA256 match')
"

# Verify all unit tests & official graders (MATH-500, IFEval, HumanEval+) pass on this pod
python3 -m unittest discover -s tests -p "test_v4_*.py" -v

echo "=== Setup & Grader Verification Complete ==="
