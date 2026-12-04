"""Verify saved artifacts in an isolated source copy, without model inference."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
COPY_DIRS = ("data", "data_fresh", "results", "figures", "tests")
PROTECTED_DIRS = ("data", "data_fresh", "results", "figures")


def fingerprints():
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in PROTECTED_DIRS
        for p in (ROOT / directory).rglob("*")
        if p.is_file() and p.name != ".DS_Store" and "__pycache__" not in p.parts
    }


def main():
    before = fingerprints()
    try:
        with tempfile.TemporaryDirectory(prefix="wsp-release-check-") as tmp:
            dest = Path(tmp)
            for p in ROOT.glob("*.py"):
                shutil.copy2(p, dest / p.name)
            for name in COPY_DIRS:
                shutil.copytree(ROOT / name, dest / name,
                                ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", "*.pyc",
                                                              "openbookqa_fresh.json"))
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env.update(MPLCONFIGDIR=str(dest / "mpl-cache"))
            commands = [
                ["-m", "unittest", "discover", "-s", "tests", "-v"],
                ["chat_if_eval.py", "--self-test"],
                ["summarize_scaling.py", "--results-dir", "results/v2_uniform"],
                ["run_fresh_confirmation.py", "--summarize-only", "--sizes", "0.8B", "2B", "4B", "9B"],
                ["make_figures.py"],
            ]
            for args in commands:
                print("Running:", " ".join(args), flush=True)
                result = subprocess.run([sys.executable, *args], cwd=dest, env=env,
                                        text=True, capture_output=True)
                if result.returncode:
                    print(result.stdout, end="")
                    print(result.stderr, end="", file=sys.stderr)
                    raise RuntimeError(f"Verification failed: {' '.join(args)}")
                if args[0] == "-m":
                    print(result.stderr.strip())
                else:
                    print("  passed", flush=True)
            rel = Path("results/v3_preregistered/FRESH_CONFIRMATION_SUMMARY.json")
            if json.loads((dest / rel).read_text()) != json.loads((ROOT / rel).read_text()):
                raise RuntimeError("Regenerated fresh-summary JSON differs from the archived version")
            rel = Path("results/v2_uniform/SCALING_SUMMARY.md")
            if (dest / rel).read_bytes() != (ROOT / rel).read_bytes():
                raise RuntimeError("Regenerated v2 summary differs from the archived version")
            print("Archived v2 summary and fresh-summary JSON reproduced exactly.")
    finally:
        if fingerprints() != before:
            raise RuntimeError("Original data, results or figures changed during verification")
    print("PASS: isolated saved-artifact verification; original artifacts unchanged.")


if __name__ == "__main__":
    main()
