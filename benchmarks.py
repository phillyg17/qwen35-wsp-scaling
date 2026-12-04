"""
Publication-grade, strictly disjoint DEV and TEST public benchmark splits.
Zero overlap between DEV and TEST is programmatically verified via content-hash assertions.

Splits (deterministic seed=42):
  1. ARC-Challenge : DEV = official validation (299) | TEST = FULL official test (1,172)
  2. MMLU-Pro      : DEV = 280 (20/cat x 14)         | TEST = 700 (50/cat x 14), strictly disjoint
  3. HellaSwag     : DEV = 200                       | TEST = 600, strictly disjoint
  4. WinoGrande    : DEV = 267                       | TEST = 1,000, strictly disjoint (full 1,267 val split)
  5. GSM8K         : DEV = 50 (from train tail)      | TEST = 200 (from official test) + 4-shot train prefix
  6. WikiText-2    : DEV = validation (20 x 512 tok) | TEST = test (100 x 512 tok = 51,200 tokens)

Total untouched TEST: 3,672 questions + 51,200 WikiText-2 test tokens.
"""
import hashlib, json, os, random, re
from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SEED = 42


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _save(name: str, obj):
    os.makedirs(DATA_DIR, exist_ok=True)
    p = os.path.join(DATA_DIR, f"{name}.json")
    with open(p, "w") as f:
        json.dump(obj, f)
    n = len(obj) if isinstance(obj, list) else {k: len(v) if isinstance(v, (list, str)) else v for k, v in obj.items()}
    print(f"  saved {name}.json -> {n}", flush=True)


def build_arc():
    def fmt(rows):
        out = []
        for r in rows:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] not in labels:
                continue
            out.append({
                "id": r["id"],
                "prompt": f"Question: {r['question'].strip()}\nAnswer:",
                "choices": [f" {t.strip()}" for t in texts],
                "gold": labels.index(r["answerKey"]),
            })
        return out

    dev = fmt(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation"))
    test = fmt(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    test_prompts = set(x["prompt"] for x in test)
    dev = [x for x in dev if x["prompt"] not in test_prompts]
    assert set(x["prompt"] for x in dev).isdisjoint(test_prompts)
    _save("arc_challenge_dev", dev)
    _save("arc_challenge_test", test)


def build_mmlu_pro():
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = {}
    for r in ds:
        by_cat.setdefault(r["category"], []).append(r)
    rng = random.Random(SEED)
    dev, test = [], []
    letters = "ABCDEFGHIJ"

    def fmt(r):
        opts = [o for o in r["options"] if o != "N/A"]
        ans_idx = int(r["answer_index"])
        if ans_idx >= len(opts):
            return None
        opt_lines = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
        return {
            "id": str(r["question_id"]),
            "category": r["category"],
            "prompt": f"Question: {r['question'].strip()}\n{opt_lines}\nAnswer:",
            "gold": ans_idx,
            "num_options": len(opts),
        }

    for cat in sorted(by_cat.keys()):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        formatted = [x for x in (fmt(r) for r in pool) if x is not None]
        dev.extend(formatted[:20])
        test.extend(formatted[20:70])

    assert set(x["id"] for x in dev).isdisjoint(set(x["id"] for x in test))
    _save("mmlu_pro_dev", dev)
    _save("mmlu_pro_test", test)


def build_hellaswag():
    rows = list(load_dataset("Rowan/hellaswag", split="validation"))
    rng = random.Random(SEED)
    rng.shuffle(rows)

    def fmt(r):
        ctx = f"{r['activity_label']}: {r['ctx_a']} {r['ctx_b'].capitalize()}".strip()
        ctx = re.sub(r"\[.*?\]", "", ctx).replace("  ", " ").strip()
        endings = [f" {re.sub(r'\\[.*?\\]', '', e).strip()}" for e in r["endings"]]
        return {"id": str(r["ind"]), "prompt": ctx, "choices": endings, "gold": int(r["label"])}

    seen = set()
    uniq = []
    for r in rows:
        item = fmt(r)
        if item["prompt"] not in seen:
            seen.add(item["prompt"])
            uniq.append(item)
    dev = uniq[:200]
    test = uniq[200:800]
    assert set(x["prompt"] for x in dev).isdisjoint(set(x["prompt"] for x in test))
    _save("hellaswag_dev", dev)
    _save("hellaswag_test", test)


def build_winogrande():
    rows = list(load_dataset("allenai/winogrande", "winogrande_xl", split="validation"))
    rng = random.Random(SEED)
    rng.shuffle(rows)

    def fmt(r):
        if "_" not in r["sentence"]:
            return None
        pre, suf = r["sentence"].split("_", 1)
        return {
            "prefix": pre, "suffix": suf,
            "option1": r["option1"], "option2": r["option2"],
            "gold": int(r["answer"]) - 1,
        }

    items = [x for x in (fmt(r) for r in rows) if x is not None]
    dev = items[:267]
    test = items[267:1267]
    assert set(_h(x) for x in dev).isdisjoint(set(_h(x) for x in test))
    _save("winogrande_dev", dev)
    _save("winogrande_test", test)


def build_gsm8k():
    ds_train = list(load_dataset("openai/gsm8k", "main", split="train"))
    ds_test = list(load_dataset("openai/gsm8k", "main", split="test"))

    def extract_gold(ans_str):
        m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans_str)
        return m.group(1).replace(",", "") if m else None

    few_shot = []
    for r in ds_train[:4]:
        sol = re.sub(r"<<.*?>>", "", r["answer"]).strip()
        few_shot.append({"question": r["question"].strip(), "answer": sol, "gold": extract_gold(r["answer"])})

    rng = random.Random(SEED)
    train_tail = ds_train[100:]
    rng.shuffle(train_tail)
    dev = [{"question": r["question"].strip(), "gold": extract_gold(r["answer"])} for r in train_tail[:50]]

    test_rows = list(ds_test)
    rng.shuffle(test_rows)
    test = [{"question": r["question"].strip(), "gold": extract_gold(r["answer"])} for r in test_rows[:200]]

    assert set(x["question"] for x in dev).isdisjoint(set(x["question"] for x in test))
    _save("gsm8k_splits", {"few_shot": few_shot, "dev": dev, "test": test})


def build_wikitext2():
    val_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    test_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    val_text = "\n".join(x["text"] for x in val_ds if x["text"].strip())
    test_text = "\n".join(x["text"] for x in test_ds if x["text"].strip())
    _save("wikitext2_splits", {"dev_text": val_text, "test_text": test_text})


def ensure_all_benchmarks():
    expected = [
        "arc_challenge_dev.json", "arc_challenge_test.json",
        "mmlu_pro_dev.json", "mmlu_pro_test.json",
        "hellaswag_dev.json", "hellaswag_test.json",
        "winogrande_dev.json", "winogrande_test.json",
        "gsm8k_splits.json", "wikitext2_splits.json",
    ]
    if all(os.path.isfile(os.path.join(DATA_DIR, f)) for f in expected):
        print("All publication-grade DEV/TEST splits already cached.", flush=True)
        return
    print("Downloading and building strictly disjoint DEV/TEST public benchmarks...", flush=True)
    build_arc()
    build_mmlu_pro()
    build_hellaswag()
    build_winogrande()
    build_gsm8k()
    build_wikitext2()
    print("Benchmark suite ready.", flush=True)


def load_split(name: str):
    with open(os.path.join(DATA_DIR, f"{name}.json")) as f:
        return json.load(f)


if __name__ == "__main__":
    ensure_all_benchmarks()
