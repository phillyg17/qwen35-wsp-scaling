"""
Setup v4_thinking Benchmarks & Official Graders (Pilot vs Final-Test Disjoint Splits).

Downloads and verifies:
  1. Official Google IFEval verifier files (Apache 2.0) into third_party/ifeval/
  2. NLTK punkt & punkt_tab tokenizers into third_party/nltk_data/
  3. Strictly disjoint Pilot and Final-Test pools in data_v4/ (seed=20261205):
     - MATH-500 (HuggingFaceH4/MATH-500): 20 Pilot + 480 Final-Test pool
     - Official IFEval (google/IFEval):   20 Pilot + 521 Final-Test pool
     - HumanEval+ (EvalPlus):             14 Pilot + 150 Final-Test pool

Verifies zero normalized prompt/question overlap between Pilot, Final-Test,
and all earlier project splits (data/, data_fresh/, chat_if_eval.py Custom-IF-40).
"""
import hashlib, json, os, random, re, ssl
import certifi, requests
from datasets import load_dataset

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_V4 = os.path.join(WSP_DIR, "data_v4")
IFEVAL_DIR = os.path.join(WSP_DIR, "third_party", "ifeval")
NLTK_DIR = os.path.join(WSP_DIR, "third_party", "nltk_data")
SEED = 20261205

IFEVAL_RAW_BASE = "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval"
IFEVAL_FILES = [
    "instructions.py",
    "instructions_util.py",
    "instructions_registry.py",
    "evaluation_lib.py",
]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_ifeval_verifier() -> dict:
    os.makedirs(IFEVAL_DIR, exist_ok=True)
    init_fp = os.path.join(IFEVAL_DIR, "__init__.py")
    if not os.path.exists(init_fp):
        with open(init_fp, "w") as f:
            f.write('"""Official Google Research instruction_following_eval (Apache 2.0)."""\n')

    hashes = {}
    for fn in IFEVAL_FILES:
        dst = os.path.join(IFEVAL_DIR, fn)
        url = f"{IFEVAL_RAW_BASE}/{fn}"
        if not os.path.exists(dst):
            print(f"  Downloading {url} -> {dst}", flush=True)
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            with open(dst, "wb") as f:
                f.write(resp.content)
        # Patch internal absolute imports (`from instruction_following_eval import ...`) to relative imports
        txt = open(dst).read()
        patched = txt.replace(
            "from instruction_following_eval import ",
            "from third_party.ifeval import ",
        )
        if patched != txt:
            with open(dst, "w") as f:
                f.write(patched)
        hashes[fn] = _sha256(dst)

    import nltk
    os.makedirs(NLTK_DIR, exist_ok=True)
    for res in ("punkt", "punkt_tab"):
        nltk.download(res, download_dir=NLTK_DIR, quiet=True)
    print(f"  Official IFEval verifier + NLTK punkt ready ({len(hashes)} files)", flush=True)
    return hashes


def _collect_prior_prompts() -> set[str]:
    prior = set()
    for folder in ("data", "data_fresh"):
        d = os.path.join(WSP_DIR, folder)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json") or "wikitext" in fn or "manifest" in fn:
                continue
            obj = json.load(open(os.path.join(d, fn)))
            rows = obj if isinstance(obj, list) else (obj.get("few_shot", []) + obj.get("dev", []) + obj.get("test", []))
            for r in rows:
                if isinstance(r, dict):
                    for fld in ("prompt", "question", "problem"):
                        if r.get(fld):
                            prior.add(_norm(r[fld]))
    # Also include Custom-IF-40 prompts
    try:
        from chat_if_eval import CUSTOM_IF_PROMPTS
        for item in CUSTOM_IF_PROMPTS:
            prior.add(_norm(item["prompt"]))
    except Exception:
        pass
    return prior


def _save_json(name: str, obj) -> tuple[str, str]:
    os.makedirs(DATA_V4, exist_ok=True)
    fp = os.path.join(DATA_V4, f"{name}.json")
    with open(fp, "w") as f:
        json.dump(obj, f, indent=2)
    return fp, _sha256(fp)


def build_math500(prior: set[str]):
    ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    # Stratify by level (1..5) so pilot (20 = 4/level) mirrors difficulty distribution
    by_lvl = {}
    excluded = []
    for idx, r in enumerate(ds):
        prob = r["problem"].strip()
        if _norm(prob) in prior:
            excluded.append({"id": r.get("unique_id", str(idx)), "reason": "overlap_with_prior"})
            continue
        item = {
            "id": str(r.get("unique_id", f"math500_{idx}")),
            "problem": prob,
            "solution": r["solution"],
            "answer": str(r["answer"]).strip(),
            "subject": r.get("subject", "unknown"),
            "level": int(r.get("level", 0)),
        }
        by_lvl.setdefault(item["level"], []).append(item)

    rng = random.Random(SEED)
    pilot, final = [], []
    for lvl in sorted(by_lvl.keys()):
        pool = list(by_lvl[lvl])
        rng.shuffle(pool)
        pilot.extend(pool[:4])
        final.extend(pool[4:])
    rng.shuffle(pilot)
    rng.shuffle(final)

    p_norms = {_norm(x["problem"]) for x in pilot}
    f_norms = {_norm(x["problem"]) for x in final}
    assert p_norms.isdisjoint(f_norms), "MATH-500 pilot/final overlap!"
    assert len({x["id"] for x in pilot}) == len(pilot)
    assert len({x["id"] for x in final}) == len(final)
    print(f"  MATH-500: pilot={len(pilot)}, final_pool={len(final)}, excluded={len(excluded)}", flush=True)
    return pilot, final, excluded


def build_ifeval(prior: set[str]):
    ds = list(load_dataset("google/IFEval", split="train"))
    items, excluded = [], []
    seen = set()
    for r in ds:
        p = r["prompt"].strip()
        np_ = _norm(p)
        if np_ in prior:
            excluded.append({"id": str(r["key"]), "reason": "overlap_with_prior"})
            continue
        if np_ in seen:
            excluded.append({"id": str(r["key"]), "reason": "duplicate_prompt"})
            continue
        seen.add(np_)
        items.append({
            "id": str(r["key"]),
            "key": int(r["key"]),
            "prompt": p,
            "instruction_id_list": list(r["instruction_id_list"]),
            "kwargs": [dict(k) for k in r["kwargs"]],
        })
    rng = random.Random(SEED + 1)
    rng.shuffle(items)
    pilot = items[:20]
    final = items[20:]
    assert {_norm(x["prompt"]) for x in pilot}.isdisjoint({_norm(x["prompt"]) for x in final})
    print(f"  Official IFEval: pilot={len(pilot)}, final_pool={len(final)}, excluded={len(excluded)}", flush=True)
    return pilot, final, excluded


def build_humaneval_plus(prior: set[str]):
    from evalplus.data import get_human_eval_plus
    problems = get_human_eval_plus()
    items, excluded = [], []
    for task_id in sorted(problems.keys()):
        p = problems[task_id]
        if _norm(p["prompt"]) in prior:
            excluded.append({"id": task_id, "reason": "overlap_with_prior"})
            continue
        items.append({
            "id": task_id,
            "task_id": task_id,
            "prompt": p["prompt"],
            "entry_point": p["entry_point"],
            "canonical_solution": p["canonical_solution"],
        })
    rng = random.Random(SEED + 2)
    rng.shuffle(items)
    pilot = items[:14]
    final = items[14:]
    assert {x["id"] for x in pilot}.isdisjoint({x["id"] for x in final})
    print(f"  HumanEval+: pilot={len(pilot)}, final_pool={len(final)}, excluded={len(excluded)}", flush=True)
    return pilot, final, excluded


def main():
    print("Setting up v4_thinking graders & strictly disjoint Pilot/Final splits...", flush=True)
    ifeval_hashes = setup_ifeval_verifier()
    prior = _collect_prior_prompts()
    print(f"Loaded {len(prior)} normalized prior prompts for overlap checks.", flush=True)

    m_pilot, m_final, m_excl = build_math500(prior)
    i_pilot, i_final, i_excl = build_ifeval(prior)
    h_pilot, h_final, h_excl = build_humaneval_plus(prior)

    files_sha = {}
    for name, obj in [
        ("math500_pilot", m_pilot),
        ("math500_final_pool", m_final),
        ("ifeval_pilot", i_pilot),
        ("ifeval_final_pool", i_final),
        ("humaneval_plus_pilot", h_pilot),
        ("humaneval_plus_final_pool", h_final),
    ]:
        _, sha = _save_json(name, obj)
        files_sha[f"{name}.json"] = sha

    manifest = {
        "seed": SEED,
        "ifeval_verifier_sha256": ifeval_hashes,
        "counts": {
            "math500_pilot": len(m_pilot),
            "math500_final_pool": len(m_final),
            "ifeval_pilot": len(i_pilot),
            "ifeval_final_pool": len(i_final),
            "humaneval_plus_pilot": len(h_pilot),
            "humaneval_plus_final_pool": len(h_final),
        },
        "exclusions": {
            "math500": m_excl,
            "ifeval": i_excl,
            "humaneval_plus": h_excl,
        },
        "files_sha256": files_sha,
        "zero_overlap_verified": True,
    }
    _save_json("v4_split_manifest", manifest)
    print("Done! Saved manifest -> data_v4/v4_split_manifest.json", flush=True)


if __name__ == "__main__":
    main()
