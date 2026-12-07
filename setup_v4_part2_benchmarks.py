"""
Deterministic Part 2 Benchmark Builder for v4_thinking:
  1. GPQA Diamond (all 198 items from local `data_v4/GPQA/gpqa_diamond.csv`)
     with deterministic per-item option shuffling (`seed=20261206`) so gold letters A-D are balanced.
  2. MMLU-Pro Fresh (500 strictly disjoint 10-option items from `TIGER-Lab/MMLU-Pro`,
     stratified across all 14 academic disciplines, 0 overlap with all prior project data).

Writes local pool JSONs (gitignored to respect GPQA anti-contamination & upstream terms)
and commits only the ID/hash manifest to `results/v4_thinking/part2_manifest.json`.
"""
import collections, csv, glob, hashlib, json, os, random, re
from pathlib import Path

WSP_DIR = Path(__file__).resolve().parent
DATA_V4 = WSP_DIR / "data_v4"
RESULTS_V4 = WSP_DIR / "results" / "v4_thinking"
SEED = 20261206


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_prior_prompts_and_mmlu_ids() -> tuple[set[str], set[int]]:
    """Collects every prior project prompt (data/, data_fresh/, Part 1 data_v4/) + used MMLU-Pro IDs."""
    seen_texts = set()
    used_mmlu_ids = set()

    for folder in (WSP_DIR / "data", WSP_DIR / "data_fresh", DATA_V4):
        if not folder.exists():
            continue
        for fp in sorted(folder.glob("*.json")):
            if "manifest" in fp.name or "part2" in fp.name or fp.name in ("gpqa_diamond_final_pool.json", "mmlu_pro_v4_final_pool.json"):
                continue
            try:
                obj = json.loads(fp.read_text())
            except Exception:
                continue
            rows = obj if isinstance(obj, list) else (obj.get("items") or obj.get("test") or obj.get("dev") or [])
            if isinstance(obj, dict):
                for v in obj.values():
                    if isinstance(v, list):
                        rows = list(rows) + v
            for r in rows:
                if not isinstance(r, dict):
                    continue
                for k in ("question", "problem", "prompt", "q", "stem"):
                    if isinstance(r.get(k), str) and len(r[k].strip()) > 10:
                        seen_texts.add(_norm(r[k]))
                if "mmlu_pro" in fp.name:
                    for k in ("question_id", "id"):
                        if r.get(k) is not None:
                            try:
                                used_mmlu_ids.add(int(str(r[k]).replace("mmlu_pro_", "")))
                            except ValueError:
                                pass
    return seen_texts, used_mmlu_ids


def build_gpqa_diamond(seen_texts: set[str]) -> list[dict]:
    csv_path = DATA_V4 / "GPQA" / "gpqa_diamond.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing GPQA Diamond CSV at {csv_path}")
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    assert len(rows) == 198, f"Expected 198 GPQA Diamond rows, got {len(rows)}"

    items = []
    overlaps = 0
    for idx, row in enumerate(rows):
        q = (row.get("Question") or "").strip()
        if _norm(q) in seen_texts:
            overlaps += 1
        correct = (row.get("Correct Answer") or "").strip()
        wrongs = [
            (row.get("Incorrect Answer 1") or "").strip(),
            (row.get("Incorrect Answer 2") or "").strip(),
            (row.get("Incorrect Answer 3") or "").strip(),
        ]
        choices = [correct] + wrongs
        order = [0, 1, 2, 3]
        random.Random(SEED + idx).shuffle(order)
        shuffled = [choices[i] for i in order]
        gold_idx = order.index(0)
        gold_letter = "ABCD"[gold_idx]
        rec_id = (row.get("Record ID") or f"gpqa_diamond_{idx:03d}").strip()
        items.append({
            "id": rec_id,
            "question": q,
            "options": shuffled,
            "answer_letter": gold_letter,
            "answer_index": gold_idx,
            "subdomain": (row.get("Subdomain") or "unknown").strip(),
            "high_level_domain": (row.get("High-level domain") or "unknown").strip(),
        })
    print(f"  GPQA Diamond: n={len(items)}, prior_overlaps={overlaps}, letters={dict(collections.Counter(x['answer_letter'] for x in items))}")
    return items


def build_mmlu_pro_fresh(seen_texts: set[str], used_mmlu_ids: set[int], target_n: int = 500) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = collections.defaultdict(list)
    excluded = 0
    for row in ds:
        qid = int(row["question_id"])
        q = str(row["question"]).strip()
        opts = [str(o).strip() for o in row["options"]]
        ans = str(row["answer"]).strip().upper()
        if qid in used_mmlu_ids or _norm(q) in seen_texts:
            excluded += 1
            continue
        if len(opts) < 2 or len(opts) > 10 or ans not in "ABCDEFGHIJ"[: len(opts)]:
            continue
        cat = str(row.get("category") or "other").strip()
        by_cat[cat].append({
            "id": f"mmlu_pro_{qid}",
            "question_id": qid,
            "question": q,
            "options": opts,
            "answer_letter": ans,
            "answer_index": "ABCDEFGHIJ".index(ans),
            "category": cat,
        })

    total_avail = sum(len(v) for v in by_cat.values())
    rng = random.Random(SEED)
    cats = sorted(by_cat.keys())
    for c in cats:
        by_cat[c].sort(key=lambda x: x["question_id"])
        rng.shuffle(by_cat[c])

    # Proportional stratified allocation across all 14 disciplines summing cleanly to target_n
    raw_alloc = {c: target_n * len(by_cat[c]) / total_avail for c in cats}
    alloc = {c: min(len(by_cat[c]), int(raw_alloc[c])) for c in cats}
    rem = target_n - sum(alloc.values())
    remainders = sorted(cats, key=lambda c: raw_alloc[c] - alloc[c], reverse=True)
    for c in remainders:
        if rem <= 0:
            break
        if alloc[c] < len(by_cat[c]):
            alloc[c] += 1
            rem -= 1

    selected = []
    for c in cats:
        selected.extend(by_cat[c][: alloc[c]])
    rng.shuffle(selected)
    assert len(selected) == target_n
    print(f"  MMLU-Pro Fresh: n={len(selected)} (excluded={excluded} overlapping prior items, avail={total_avail})")
    print(f"    Disciplines ({len(cats)}): {dict(collections.Counter(x['category'] for x in selected))}")
    print(f"    Gold letters: {dict(sorted(collections.Counter(x['answer_letter'] for x in selected).items()))}")
    return selected


def main():
    DATA_V4.mkdir(parents=True, exist_ok=True)
    RESULTS_V4.mkdir(parents=True, exist_ok=True)

    seen_texts, used_mmlu_ids = collect_prior_prompts_and_mmlu_ids()
    print(f"Loaded {len(seen_texts)} normalized prior prompts and {len(used_mmlu_ids)} prior MMLU-Pro IDs.")

    gpqa_items = build_gpqa_diamond(seen_texts)
    mmlu_items = build_mmlu_pro_fresh(seen_texts, used_mmlu_ids, target_n=500)

    gpqa_path = DATA_V4 / "gpqa_diamond_final_pool.json"
    mmlu_path = DATA_V4 / "mmlu_pro_v4_final_pool.json"
    gpqa_path.write_text(json.dumps(gpqa_items, indent=2))
    mmlu_path.write_text(json.dumps(mmlu_items, indent=2))

    manifest = {
        "seed": SEED,
        "extension": "v4_thinking_part2",
        "total_items": len(mmlu_items) + len(gpqa_items),
        "benchmarks": {
            "mmlu_pro_v4": {
                "n": len(mmlu_items),
                "pool_file_sha256": _sha256_file(mmlu_path),
                "ordered_ids_sha256": hashlib.sha256(json.dumps([x["id"] for x in mmlu_items]).encode()).hexdigest(),
                "category_counts": dict(sorted(collections.Counter(x["category"] for x in mmlu_items).items())),
                "ordered_item_ids": [x["id"] for x in mmlu_items],
            },
            "gpqa_diamond": {
                "n": len(gpqa_items),
                "source_csv_sha256": _sha256_file(DATA_V4 / "GPQA" / "gpqa_diamond.csv"),
                "pool_file_sha256": _sha256_file(gpqa_path),
                "ordered_ids_sha256": hashlib.sha256(json.dumps([x["id"] for x in gpqa_items]).encode()).hexdigest(),
                "domain_counts": dict(sorted(collections.Counter(x["high_level_domain"] for x in gpqa_items).items())),
                "gold_letter_counts": dict(sorted(collections.Counter(x["answer_letter"] for x in gpqa_items).items())),
                "ordered_item_ids": [x["id"] for x in gpqa_items],
            },
        },
    }
    mp = RESULTS_V4 / "part2_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2))
    print(f"Saved manifest -> {mp} (SHA256={_sha256_file(mp)})")


if __name__ == "__main__":
    main()
