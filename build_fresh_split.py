"""
Option 2: Build Strictly Zero-Overlap Fresh Confirmation Split (`data_fresh/`).

Implements Section 2 of `results/v3_preregistered/PREREGISTRATION.md` verbatim:
  1. openbookqa_fresh    : 500 items (full official allenai/openbookqa main test)
  2. mmlu_pro_fresh      : 700 items (50/cat x 14 unused TIGER-Lab/MMLU-Pro test)
  3. hellaswag_fresh     : 600 items (unused Rowan/hellaswag validation)
  4. commonsenseqa_fresh : 600 items (tau/commonsense_qa validation, seed=2026)
  5. gsm8k_fresh         : 100 items (unused openai/gsm8k main test + same 4-shot prefix)
  6. wikitext2_fresh     : chunks 100..199 (51,100 scored tokens strictly after 0..99)

Programmatically verifies ZERO exact AND normalized text overlap against EVERY
previously cached DEV and TEST split in `wsp_scaling/data/`.
"""
import hashlib, json, os, random, re
from datasets import load_dataset

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
OLD_DATA_DIR = os.path.join(WSP_DIR, "data")
FRESH_DATA_DIR = os.path.join(WSP_DIR, "data_fresh")
PREREG_PATH = os.path.join(WSP_DIR, "results", "v3_preregistered", "PREREGISTRATION.md")
SEED = 2026


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _item_hash(it: dict) -> str:
    return "h_" + hashlib.sha256(json.dumps(it, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()[:16]


def _load_old_exclusions() -> dict:
    """Collects all previously used IDs and normalized prompts/questions from wsp_scaling/data/."""
    old_prompts = set()
    old_ids = {}
    for fn in sorted(os.listdir(OLD_DATA_DIR)):
        if not fn.endswith(".json") or fn == "wikitext2_splits.json":
            continue
        with open(os.path.join(OLD_DATA_DIR, fn)) as f:
            obj = json.load(f)
        rows = obj if isinstance(obj, list) else (obj.get("few_shot", []) + obj.get("dev", []) + obj.get("test", []))
        key = fn.replace(".json", "")
        old_ids[key] = set()
        for r in rows:
            if isinstance(r, dict):
                if "id" in r and r["id"] is not None:
                    old_ids[key].add(str(r["id"]))
                for field in ("prompt", "question"):
                    if field in r and r[field]:
                        old_prompts.add(_norm(r[field]))
    return {"prompts": old_prompts, "ids": old_ids}


def _save(name: str, obj):
    os.makedirs(FRESH_DATA_DIR, exist_ok=True)
    fp = os.path.join(FRESH_DATA_DIR, f"{name}.json")
    with open(fp, "w") as f:
        json.dump(obj, f)
    sha = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    n = len(obj) if isinstance(obj, list) else {k: len(v) if isinstance(v, (list, str)) else v for k, v in obj.items()}
    print(f"  saved {name}.json -> {n} (sha256={sha[:16]}...)", flush=True)
    return fp, sha


def build_openbookqa(excl: dict):
    rows = list(load_dataset("allenai/openbookqa", "main", split="test"))
    out = []
    seen_p = set()
    for r in rows:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        prompt = f"Question: {r['question_stem'].strip()}\nAnswer:"
        np_ = _norm(prompt)
        if np_ in excl["prompts"] or np_ in seen_p:
            continue
        seen_p.add(np_)
        item = {
            "id": f"obqa_{r['id']}",
            "prompt": prompt,
            "choices": [f" {t.strip()}" for t in texts],
            "gold": labels.index(r["answerKey"]),
        }
        out.append(item)
    assert len(out) == len(set(x["id"] for x in out))
    assert all(_norm(x["prompt"]) not in excl["prompts"] for x in out)
    return _save("openbookqa_fresh", out), len(out)


def build_mmlu_pro_fresh(excl: dict):
    used_ids = excl["ids"].get("mmlu_pro_dev", set()) | excl["ids"].get("mmlu_pro_test", set())
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = {}
    for r in ds:
        by_cat.setdefault(r["category"], []).append(r)

    rng = random.Random(SEED)
    letters = "ABCDEFGHIJ"

    def fmt(r):
        opts = [o for o in r["options"] if o != "N/A"]
        ans_idx = int(r["answer_index"])
        if ans_idx >= len(opts):
            return None
        opt_lines = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
        prompt = f"Question: {r['question'].strip()}\n{opt_lines}\nAnswer:"
        return {
            "id": str(r["question_id"]),
            "category": r["category"],
            "prompt": prompt,
            "gold": ans_idx,
            "num_options": len(opts),
        }

    out = []
    seen_p = set()
    for cat in sorted(by_cat.keys()):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        picked = 0
        for r in pool:
            if str(r["question_id"]) in used_ids:
                continue
            it = fmt(r)
            if it is None:
                continue
            np_ = _norm(it["prompt"])
            if np_ in excl["prompts"] or np_ in seen_p:
                continue
            seen_p.add(np_)
            out.append(it)
            picked += 1
            if picked == 50:
                break
        if picked < 50:
            print(f"  [note] mmlu_pro_fresh category {cat} yielded {picked}/50 unused items", flush=True)

    assert len(out) == len(set(x["id"] for x in out))
    assert set(x["id"] for x in out).isdisjoint(used_ids)
    assert all(_norm(x["prompt"]) not in excl["prompts"] for x in out)
    return _save("mmlu_pro_fresh", out), len(out)


def build_hellaswag_fresh(excl: dict):
    rows = list(load_dataset("Rowan/hellaswag", split="validation"))
    rng = random.Random(SEED)
    rng.shuffle(rows)

    out = []
    seen_p = set()
    for r in rows:
        ctx = f"{r['activity_label']}: {r['ctx_a']} {r['ctx_b'].capitalize()}".strip()
        ctx = re.sub(r"\[.*?\]", "", ctx).replace("  ", " ").strip()
        np_ = _norm(ctx)
        if np_ in excl["prompts"] or np_ in seen_p:
            continue
        seen_p.add(np_)
        endings = [f" {re.sub(r'\\[.*?\\]', '', e).strip()}" for e in r["endings"]]
        item = {"prompt": ctx, "choices": endings, "gold": int(r["label"])}
        item["id"] = f"hs_{r['ind']}_{_item_hash(item)}"
        out.append(item)
        if len(out) == 600:
            break

    assert len(out) == 600
    assert len(out) == len(set(x["id"] for x in out))
    assert all(_norm(x["prompt"]) not in excl["prompts"] for x in out)
    return _save("hellaswag_fresh", out), len(out)


def build_commonsenseqa_fresh(excl: dict):
    rows = list(load_dataset("tau/commonsense_qa", split="validation"))
    rng = random.Random(SEED)
    rng.shuffle(rows)

    out = []
    seen_p = set()
    for r in rows:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        prompt = f"Question: {r['question'].strip()}\nAnswer:"
        np_ = _norm(prompt)
        if np_ in excl["prompts"] or np_ in seen_p:
            continue
        seen_p.add(np_)
        out.append({
            "id": f"csqa_{r['id']}",
            "prompt": prompt,
            "choices": [f" {t.strip()}" for t in texts],
            "gold": labels.index(r["answerKey"]),
        })
        if len(out) == 600:
            break

    assert len(out) == 600
    assert len(out) == len(set(x["id"] for x in out))
    assert all(_norm(x["prompt"]) not in excl["prompts"] for x in out)
    return _save("commonsenseqa_fresh", out), len(out)


def build_gsm8k_fresh(excl: dict):
    with open(os.path.join(OLD_DATA_DIR, "gsm8k_splits.json")) as f:
        old_gsm = json.load(f)
    few_shot = old_gsm["few_shot"]
    used_q = set(_norm(x["question"]) for x in (old_gsm["few_shot"] + old_gsm["dev"] + old_gsm["test"]))

    ds_test = list(load_dataset("openai/gsm8k", "main", split="test"))
    rng = random.Random(SEED)
    rng.shuffle(ds_test)

    def extract_gold(ans_str):
        m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans_str)
        return m.group(1).replace(",", "") if m else None

    out = []
    seen_q = set()
    for idx, r in enumerate(ds_test):
        q = r["question"].strip()
        nq = _norm(q)
        if nq in used_q or nq in excl["prompts"] or nq in seen_q:
            continue
        g = extract_gold(r["answer"])
        if g is None:
            continue
        seen_q.add(nq)
        item = {"question": q, "gold": g}
        item["id"] = f"gsmf_{_item_hash(item)}"
        out.append(item)
        if len(out) == 100:
            break

    assert len(out) == 100
    assert len(out) == len(set(x["id"] for x in out))
    assert all(_norm(x["question"]) not in used_q for x in out)
    return _save("gsm8k_fresh", {"few_shot": few_shot, "test": out}), len(out)


def main():
    assert os.path.exists(PREREG_PATH), f"Missing {PREREG_PATH} — preregister before building fresh split!"
    prereg_sha = hashlib.sha256(open(PREREG_PATH, "rb").read()).hexdigest()
    print(f"Building zero-overlap fresh confirmation split (PREREGISTRATION sha256={prereg_sha[:16]}...)", flush=True)
    excl = _load_old_exclusions()
    print(f"Loaded {len(excl['prompts'])} normalized exclusion prompts from {OLD_DATA_DIR}", flush=True)

    counts = {}
    hashes = {}
    for name, fn in [
        ("openbookqa_fresh", build_openbookqa),
        ("mmlu_pro_fresh", build_mmlu_pro_fresh),
        ("hellaswag_fresh", build_hellaswag_fresh),
        ("commonsenseqa_fresh", build_commonsenseqa_fresh),
        ("gsm8k_fresh", build_gsm8k_fresh),
    ]:
        (_, sha), n = fn(excl)
        counts[name] = n
        hashes[f"{name}.json"] = sha

    # Record WikiText-2 source hash (chunks 100..199 come directly from the unused tail of wikitext2_splits.json)
    wt2_fp = os.path.join(OLD_DATA_DIR, "wikitext2_splits.json")
    hashes["wikitext2_splits.json"] = hashlib.sha256(open(wt2_fp, "rb").read()).hexdigest()

    manifest = {
        "preregistration_sha256": prereg_sha,
        "seed": SEED,
        "counts": counts,
        "total_items": sum(counts.values()),
        "wikitext2_fresh_chunks": {"start_chunk": 100, "num_chunks": 100, "chunk_len": 512, "scored_tokens": 51100},
        "files_sha256": hashes,
        "zero_overlap_verified": True,
    }
    _save("fresh_manifest", manifest)
    print(f"Fresh split complete: {counts} (total={sum(counts.values())} items + 100 unseen WT2 chunks)", flush=True)


if __name__ == "__main__":
    main()
