"""Restore the Git-excluded OpenBookQA cache locally; require its historical hash."""
import hashlib
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    target = ROOT / "data_fresh/openbookqa_fresh.json"
    manifest = json.loads((ROOT / "data_fresh/fresh_manifest.json").read_text())
    expected = manifest["files_sha256"][target.name]
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError("Existing OpenBookQA cache differs from the archived hash; left unchanged")
        print("Existing OpenBookQA cache matches the archived hash.")
        return

    import build_fresh_split as builder
    with tempfile.TemporaryDirectory(prefix="wsp-openbookqa-") as tmp:
        builder.FRESH_DATA_DIR = tmp
        (path, digest), count = builder.build_openbookqa(builder._load_old_exclusions())
        if digest != expected or count != manifest["counts"]["openbookqa_fresh"]:
            raise ValueError("Upstream reconstruction differs from archived data; no cache installed")
        # Exclusive creation prevents overwriting a concurrently restored cache.
        with target.open("xb") as out:
            out.write(Path(path).read_bytes())
    print("Restored 498 OpenBookQA items locally; archived SHA256 verified.")


if __name__ == "__main__":
    main()
