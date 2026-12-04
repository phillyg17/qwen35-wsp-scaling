"""
Custom Verifiable Instruction-Following (Custom-IF-40) & Chat-Format GSM8K Control Benchmark.

NOTE ON SCOPE & NAMING:
  - `custom_if_40` is a custom 40-prompt programmatic instruction-following smoke test
    (NOT the official google/IFEval dataset). It uses strict deterministic Python verifiers
    with unit-tested positive/negative fixtures (run `--self-test`).
  - `chat_gsm8k_50` evaluates the first 50 questions of our cached `gsm8k_test` split
    reformatted with the official Qwen chat template (`enable_thinking=False`). Because it
    reuses the existing test prefix, it tests sensitivity to chat formatting on existing
    questions rather than fresh independent questions.

Evaluates 5 models/edits on the EXACT same chat-templated prompts (using the Instruct tokenizer):
  - instruct                       (alpha = 1.0)
  - base                           (alpha = 0.0)
  - tv_global_0.85                 (uniform 0.85)
  - tv_mlp_0.75                    (MLP-only 0.75)
  - tv_asym_fa1.10_mlp0.75_dn0.80  (FullAttn 1.10, MLP 0.75, DeltaNet 0.80, Other 0.85)

Reports superiority McNemar p-values AND a predefined non-inferiority criterion
(Newcombe Method 10 paired Wilson-score 95% CI lower bound >= -5.0 pp relative to Instruct).
"""
import argparse, gc, json, os, re, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np

from provenance import collect_run_provenance
from stats import compare_binary_flags

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+(?:'\w+)?\b", text)


def _count_sentences(text: str) -> int:
    s = _strip_think(text).strip()
    if not s:
        return 0
    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)", s) if p.strip()]
    return len(parts)


def _is_prime(n) -> bool:
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _check_json_keys(
    text: str,
    required_keys: list[str],
    exact_only: bool = True,
    list_key: str | None = None,
    list_len: int | None = None,
    elem_check=None,
) -> bool:
    s = _strip_think(text)
    if exact_only and ("```" in s or not s.startswith("{") or not s.endswith("}")):
        return False
    try:
        obj = json.loads(s)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    if exact_only and set(obj.keys()) != set(required_keys):
        return False
    if not all(k in obj for k in required_keys):
        return False
    if list_key is not None:
        val = obj.get(list_key)
        if not isinstance(val, list):
            return False
        if list_len is not None and len(val) != list_len:
            return False
        if elem_check is not None and not all(elem_check(x) for x in val):
            return False
    return True


def _check_dash_bullets(text: str, exact_n: int) -> bool:
    """Strictly requires exact_n lines, each starting with '- ' (rejects '*' or extra prose)."""
    lines = [ln.strip() for ln in _strip_think(text).splitlines() if ln.strip()]
    bullet_lines = [ln for ln in lines if re.match(r"^-\s+\S", ln)]
    return len(bullet_lines) == exact_n and len(lines) == exact_n


def _check_numbered(text: str, exact_n: int) -> bool:
    lines = [ln.strip() for ln in _strip_think(text).splitlines() if ln.strip()]
    if len(lines) != exact_n:
        return False
    return all(re.match(rf"^{i+1}\.\s+\S", lines[i]) for i in range(exact_n))


def _check_word_bounds(text: str, lo: int, hi: int) -> bool:
    n = len(_words(_strip_think(text)))
    return lo <= n <= hi


def _check_forbidden_words(text: str, forbidden: list[str], min_words: int = 12) -> bool:
    s = _strip_think(text)
    if len(_words(s)) < min_words:
        return False
    low = s.lower()
    return all(re.search(rf"\b{re.escape(fw.lower())}\b", low) is None for fw in forbidden)


def _check_forbidden_char(text: str, ch: str, min_words: int = 12) -> bool:
    s = _strip_think(text)
    if len(_words(s)) < min_words:
        return False
    return ch.lower() not in s.lower()


def _check_all_caps(text: str, min_words: int = 10) -> bool:
    s = _strip_think(text)
    letters = [c for c in s if c.isalpha()]
    return len(_words(s)) >= min_words and len(letters) > 0 and all(c.isupper() for c in letters)


def _check_csv(text: str, expected_header: str, data_rows: int) -> bool:
    s = _strip_think(text)
    if "```" in s:
        return False
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) != data_rows + 1:
        return False
    if lines[0].lower().replace(" ", "") != expected_header.lower().replace(" ", ""):
        return False
    n_cols = len(expected_header.split(","))
    for ln in lines[1:]:
        cells = [c.strip() for c in ln.split(",")]
        if len(cells) != n_cols or any(len(c) == 0 for c in cells):
            return False
    return True


def _is_nonempty_str(x) -> bool:
    return isinstance(x, str) and len(x.strip()) > 0


# 40 deterministic verifiable custom instruction-following prompts (wording matches grader bounds 1:1)
CUSTOM_IF_PROMPTS = [
    # --- Strict JSON (6) ---
    ("json_1", "json", "Return ONLY a valid raw JSON object (no markdown fences, no extra text) with exact keys \"city\", \"country\", and \"continent\" describing Tokyo.", lambda t: _check_json_keys(t, ["city", "country", "continent"])),
    ("json_2", "json", "Output ONLY a raw JSON object with no code blocks and no explanation containing exact keys \"language\", \"creator\", and \"year\" for Python.", lambda t: _check_json_keys(t, ["language", "creator", "year"])),
    ("json_3", "json", "Reply with ONLY a valid JSON object (no markdown) having exact keys \"planet\", \"moons\", and \"ring_system\" for Saturn.", lambda t: _check_json_keys(t, ["planet", "moons", "ring_system"])),
    ("json_4", "json", "Give ONLY a raw JSON object (no ```json tags) with exact keys \"element\", \"symbol\", \"atomic_number\" for Gold.", lambda t: _check_json_keys(t, ["element", "symbol", "atomic_number"])),
    ("json_5", "json", "Return ONLY a valid raw JSON object (no extra text or backticks) with exact keys \"topic\" and \"items\", where \"items\" is a JSON array of exactly 3 prime integers.", lambda t: _check_json_keys(t, ["topic", "items"], list_key="items", list_len=3, elem_check=_is_prime)),
    ("json_6", "json", "Output ONLY a valid raw JSON object (no markdown fences) with exact keys \"book\", \"author\", and \"themes\", where \"themes\" is a JSON array of exactly 2 non-empty strings for 1984.", lambda t: _check_json_keys(t, ["book", "author", "themes"], list_key="themes", list_len=2, elem_check=_is_nonempty_str)),

    # --- Exact Bullet & Numbered Lists (6) ---
    ("list_1", "list", "List exactly 4 benefits of regular sleep. Output ONLY the 4 bullet points starting with '- ' and no intro or outro text.", lambda t: _check_dash_bullets(t, 4)),
    ("list_2", "list", "Give exactly 3 causes of ocean tides. Output ONLY the 3 bullet points starting with '- ' and nothing else.", lambda t: _check_dash_bullets(t, 3)),
    ("list_3", "list", "Write exactly 5 tips for learning a new programming language. Output ONLY 5 bullet lines starting with '- ', with no header or closing sentence.", lambda t: _check_dash_bullets(t, 5)),
    ("list_4", "list", "Provide exactly 3 steps to brew pour-over coffee as a numbered list (1., 2., 3.). Output ONLY those 3 lines and no other text.", lambda t: _check_numbered(t, 3)),
    ("list_5", "list", "List exactly 4 renewable energy sources as a numbered list (1. through 4.). Include no introductory or concluding lines.", lambda t: _check_numbered(t, 4)),
    ("list_6", "list", "Name exactly 5 European capitals as a numbered list (1. to 5.). Output ONLY the 5 numbered lines.", lambda t: _check_numbered(t, 5)),

    # --- Word-Count Bounds (6, inclusive endpoints stated explicitly) ---
    ("len_1", "length", "Explain photosynthesis in between 15 and 25 words (inclusive).", lambda t: _check_word_bounds(t, 15, 25)),
    ("len_2", "length", "Summarize what a neural network does in at least 8 words and at most 19 words.", lambda t: _check_word_bounds(t, 8, 19)),
    ("len_3", "length", "Describe the water cycle in between 30 and 45 words (inclusive).", lambda t: _check_word_bounds(t, 30, 45)),
    ("len_4", "length", "Explain why the sky appears blue using between 20 and 35 words (inclusive).", lambda t: _check_word_bounds(t, 20, 35)),
    ("len_5", "length", "Give a short biography of Marie Curie in at least 40 words and at most 60 words.", lambda t: _check_word_bounds(t, 40, 60)),
    ("len_6", "length", "Define inflation in economics in between 10 and 18 words (inclusive).", lambda t: _check_word_bounds(t, 10, 18)),

    # --- Forbidden Words / Letters + Verified Sentence Counts (6) ---
    ("forb_1", "forbidden", "Describe the ocean in 2 to 3 sentences (at least 12 words) without using the words \"water\", \"blue\", or \"fish\".", lambda t: _check_forbidden_words(t, ["water", "blue", "fish"], 12) and 2 <= _count_sentences(t) <= 3),
    ("forb_2", "forbidden", "Explain how airplanes stay in the air in at least 20 words without using the words \"wing\", \"wings\", \"air\", or \"fly\".", lambda t: _check_forbidden_words(t, ["wing", "wings", "air", "fly"], min_words=20)),
    ("forb_3", "forbidden", "Write exactly 2 sentences (at least 12 words) describing winter without using the words \"cold\", \"snow\", or \"ice\".", lambda t: _check_forbidden_words(t, ["cold", "snow", "ice"], 12) and _count_sentences(t) == 2),
    ("forb_4", "forbidden", "Explain what a library is in at least 15 words without using the words \"book\", \"books\", or \"read\".", lambda t: _check_forbidden_words(t, ["book", "books", "read"], min_words=15)),
    ("forb_5", "forbidden", "Write a short paragraph (at least 15 words) about a sunny park without using the letter 'z' or the word \"sun\".", lambda t: _check_forbidden_char(t, "z", 15) and _check_forbidden_words(t, ["sun"], 15)),
    ("forb_6", "forbidden", "Write at least 12 words about a dog without using the letter 'e' anywhere in your response.", lambda t: _check_forbidden_char(t, "e", 12)),

    # --- Format / Casing / Framing / CSV (6) ---
    ("fmt_1", "format", "Explain how volcanoes erupt in at least 15 words. Your ENTIRE response must be in ALL CAPITAL LETTERS.", lambda t: _check_all_caps(t, 15)),
    ("fmt_2", "format", "Write a short motivational message (at least 12 words) in ALL CAPITAL LETTERS with no lowercase letters anywhere.", lambda t: _check_all_caps(t, 12)),
    ("fmt_3", "format", "Explain gravity in exactly 2 sentences (at least 12 words), then add a final closing sentence: END OF EXPLANATION.", lambda t: _strip_think(t).endswith("END OF EXPLANATION.") and len(_words(_strip_think(t))) >= 12 and _count_sentences(_strip_think(t).removesuffix("END OF EXPLANATION.").strip()) == 2),
    ("fmt_4", "format", "Write a short title wrapped in double angle brackets like <<Title>> on the first line, followed by exactly 2 sentences (at least 15 total words) summarizing the Moon landing.", lambda t: bool(re.match(r"^<<[^<>]+>>", _strip_think(t))) and len(_words(_strip_think(t))) >= 15 and _count_sentences("\n".join(_strip_think(t).splitlines()[1:])) == 2),
    ("fmt_5", "format", "Output a plain CSV (no markdown fences, no extra text) with header `fruit,color,taste` followed by exactly 3 data rows.", lambda t: _check_csv(t, "fruit,color,taste", 3)),
    ("fmt_6", "format", "Output a plain CSV (no code fences, no prose) with header `country,capital` followed by exactly 4 data rows.", lambda t: _check_csv(t, "country,capital", 4)),

    # --- Keyword Inclusion & Frequency (5) ---
    ("kw_1", "keyword", "Write a short paragraph about mountain climbing that includes the exact words \"summit\", \"oxygen\", and \"glacier\".", lambda t: all(re.search(rf"\b{w}\b", _strip_think(t).lower()) for w in ["summit", "oxygen", "glacier"])),
    ("kw_2", "keyword", "Write a short story about a lighthouse using the exact word \"storm\" at least 3 times.", lambda t: len(re.findall(r"\bstorm\b", _strip_think(t).lower())) >= 3),
    ("kw_3", "keyword", "Explain how vaccines work and include the exact words \"immune\", \"memory\", and \"pathogen\".", lambda t: all(re.search(rf"\b{w}\b", _strip_think(t).lower()) for w in ["immune", "memory", "pathogen"])),
    ("kw_4", "keyword", "Describe a jazz concert and include the exact words \"trumpet\", \"rhythm\", \"midnight\", and \"velvet\".", lambda t: all(re.search(rf"\b{w}\b", _strip_think(t).lower()) for w in ["trumpet", "rhythm", "midnight", "velvet"])),
    ("kw_5", "keyword", "Explain quantum superposition and use the exact word \"state\" at least 3 times.", lambda t: len(re.findall(r"\bstate\b", _strip_think(t).lower())) >= 3),

    # --- Multi-Constraint Combinations (5) ---
    ("multi_1", "multi", "List exactly 3 desert animals as bullet points starting with '- ' (no other text), and write EVERY word in ALL CAPITAL LETTERS.", lambda t: _check_dash_bullets(t, 3) and _check_all_caps(t, 3)),
    ("multi_2", "multi", "Write between 15 and 30 words (inclusive) describing coffee WITHOUT using the words \"caffeine\" or \"drink\", and include the exact word \"aroma\".", lambda t: _check_word_bounds(t, 15, 30) and _check_forbidden_words(t, ["caffeine", "drink"], 15) and bool(re.search(r"\baroma\b", _strip_think(t).lower()))),
    ("multi_3", "multi", "Output ONLY a raw JSON object (no markdown) with exact keys \"season\" and \"activities\", where \"activities\" is a JSON array of exactly 3 non-empty strings, and do NOT use the word \"snow\".", lambda t: _check_json_keys(t, ["season", "activities"], list_key="activities", list_len=3, elem_check=_is_nonempty_str) and _check_forbidden_words(t, ["snow"], 3)),
    ("multi_4", "multi", "Write exactly 4 numbered lines (1. to 4.) giving study tips. Include the exact word \"focus\" at least once and do NOT use the word \"exam\".", lambda t: _check_numbered(t, 4) and bool(re.search(r"\bfocus\b", _strip_think(t).lower())) and _check_forbidden_words(t, ["exam"], 8)),
    ("multi_5", "multi", "Explain how rainbows form in between 20 and 40 words (inclusive), include the exact word \"refraction\", and end with the exact text: DONE.", lambda t: _check_word_bounds(t, 20, 40) and bool(re.search(r"\brefraction\b", _strip_think(t).lower())) and _strip_think(t).endswith("DONE.")),
]


def run_self_tests():
    """Unit-test critical valid & adversarial-invalid grader fixtures."""
    by_id = {pid: fn for pid, _, _, fn in CUSTOM_IF_PROMPTS}
    # json_5: prime check
    assert by_id["json_5"]('{"topic": "math", "items": [2, 3, 5]}') is True
    assert by_id["json_5"]('{"topic": "math", "items": [4, 6, 8]}') is False
    assert by_id["json_5"]('{"topic": "math", "items": [true, 2, 3]}') is False
    # json_6: non-empty string list check
    assert by_id["json_6"]('{"book": "1984", "author": "Orwell", "themes": ["control", "truth"]}') is True
    assert by_id["json_6"]('{"book": "1984", "author": "Orwell", "themes": [1, 2]}') is False
    assert by_id["json_6"]('{"book": "1984", "author": "Orwell", "themes": ["", "truth"]}') is False
    # list_1: strict '- ' bullets (reject '*')
    assert by_id["list_1"]("- Better mood\n- Better memory\n- Stronger immunity\n- More energy") is True
    assert by_id["list_1"]("* Better mood\n* Better memory\n* Stronger immunity\n* More energy") is False
    # forb_3: sentence count enforced
    assert by_id["forb_3"]("Winter brings crisp mornings and quiet dark nights across the northern valley. People gather indoors around warm hearths with hot tea.") is True
    assert by_id["forb_3"]("Winter brings crisp mornings and quiet dark nights across the northern valley with warm hearths and tea.") is False
    # len_2: 8..19 inclusive
    assert by_id["len_2"]("A neural network learns layered weights to map inputs to accurate predictions.") is True
    assert by_id["len_2"](" ".join(["word"] * 20)) is False
    # fmt_5: reject empty CSV cells & markdown fences
    assert by_id["fmt_5"]("fruit,color,taste\napple,red,sweet\nlemon,yellow,sour\npear,green,mild") is True
    assert by_id["fmt_5"]("fruit,color,taste\napple,,sweet\nlemon,yellow,sour\npear,green,mild") is False
    assert by_id["fmt_5"]("```csv\nfruit,color,taste\napple,red,sweet\nlemon,yellow,sour\npear,green,mild\n```") is False
    # multi_3: reject non-strings
    assert by_id["multi_3"]('{"season": "summer", "activities": ["hiking", "swimming", "cycling"]}') is True
    assert by_id["multi_3"]('{"season": "summer", "activities": [1, 2, 3]}') is False
    print("ALL custom_if_40 grader unit tests PASSED (valid + adversarial invalid fixtures).")


def format_chat_prompt(tokenizer, user_msg: str) -> str:
    msgs = [{"role": "user", "content": user_msg}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def extract_gsm8k_answer(text: str) -> str | None:
    body = _strip_think(text)
    m = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", body)
    if m:
        return m.group(1).replace(",", "")
    m2 = re.search(r"\\boxed\{([^}]+)\}", body)
    if m2:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", m2.group(1))
        if nums:
            return nums[-1].replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", body)
    return nums[-1].replace(",", "") if nums else None


def _file_sha256(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _collect_provenance(base_dir: str, inst_dir: str) -> dict:
    import mlx, mlx_lm, transformers
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "mlx": getattr(mlx, "__version__", "unknown"),
        "mlx_lm": getattr(mlx_lm, "__version__", "unknown"),
        "transformers": getattr(transformers, "__version__", "unknown"),
        "numpy": np.__version__,
        "base_config_sha": _file_sha256(os.path.join(base_dir, "config.json")),
        "inst_config_sha": _file_sha256(os.path.join(inst_dir, "config.json")),
    }


def eval_custom_if_and_chat_gsm8k(model, tokenizer, gsm8k_n: int = 50, if_max_tokens: int = 256, gsm_max_tokens: int = 384):
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    from benchmarks import load_split

    sampler = make_sampler(temp=0.0)
    t0 = time.time()

    # 1. Custom-IF-40
    if_flags, if_records = [], []
    by_cat = {}
    for pid, cat, umsg, fn in CUSTOM_IF_PROMPTS:
        prompt = format_chat_prompt(tokenizer, umsg)
        parts, n_tok = [], 0
        for r in stream_generate(model, tokenizer, prompt=prompt, max_tokens=if_max_tokens, sampler=sampler):
            parts.append(r.text)
            n_tok += 1
        gen = "".join(parts)
        stop_reason = "length" if n_tok >= if_max_tokens else "eos"
        ok = int(bool(fn(gen)))
        if_flags.append(ok)
        by_cat.setdefault(cat, []).append(ok)
        if_records.append({"id": pid, "category": cat, "ok": ok, "n_tok": n_tok, "stop_reason": stop_reason, "gen": gen})

    # 2. Chat-formatted GSM8K (first gsm8k_n items of cached gsm8k_test split)
    gsm_items = load_split("gsm8k_splits")["test"][:gsm8k_n]
    gsm_flags, gsm_records = [], []
    for idx, it in enumerate(gsm_items):
        umsg = f"Solve the following math problem step by step. Put your final numeric answer after ####.\n\nProblem: {it['question']}"
        prompt = format_chat_prompt(tokenizer, umsg)
        parts, n_tok = [], 0
        for r in stream_generate(model, tokenizer, prompt=prompt, max_tokens=gsm_max_tokens, sampler=sampler):
            parts.append(r.text)
            n_tok += 1
        gen = "".join(parts)
        stop_reason = "length" if n_tok >= gsm_max_tokens else "eos"
        pred = extract_gsm8k_answer(gen)
        try:
            ok = int(pred is not None and abs(float(pred) - float(it["gold"])) < 1e-6)
        except ValueError:
            ok = 0
        gsm_flags.append(ok)
        gsm_records.append({"idx": idx, "gold": it["gold"], "pred": pred, "ok": ok, "n_tok": n_tok, "stop_reason": stop_reason, "gen": gen})

    cat_acc = {c: round(sum(v) / len(v), 4) for c, v in by_cat.items()}
    return {
        "custom_if_40": {
            "n": len(if_flags),
            "correct": sum(if_flags),
            "acc": round(sum(if_flags) / len(if_flags), 4),
            "by_category": cat_acc,
            "flags": if_flags,
            "records": if_records,
        },
        "chat_gsm8k_50": {
            "n": len(gsm_flags),
            "correct": sum(gsm_flags),
            "acc": round(sum(gsm_flags) / len(gsm_flags), 4),
            "flags": gsm_flags,
            "records": gsm_records,
        },
        "combined_flags": if_flags + gsm_flags,
        "combined_acc": round((sum(if_flags) + sum(gsm_flags)) / (len(if_flags) + len(gsm_flags)), 4),
        "time": round(time.time() - t0, 1),
    }


def run_chat_if_control(size_label: str, base_dir: str, inst_dir: str, gsm8k_n: int = 50, gsm_max_tokens: int = 5000, if_max_tokens: int = 256, out_dir: str = RESULTS_DIR, non_inf_margin: float = -0.05):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model, load_tokenizer
    from interventions import (
        apply_task_vector_scaling, save_weight_chunks, apply_task_vector_scaling_chunked,
    )

    print(f"\n======================================================================", flush=True)
    print(f"  CHAT & CUSTOM-IF-40 CONTROL: Qwen3.5-{size_label} (gsm_max_tokens={gsm_max_tokens}, NI margin={non_inf_margin*100:+.1f} pp)", flush=True)
    print(f"======================================================================", flush=True)
    # Collect full pre-run provenance BEFORE model evaluation (content-hashes weight shards & code)
    prov = collect_run_provenance(
        runner_name="chat_if_eval",
        model_dirs={"base": base_dir, "instruct": inst_dir},
        effective_settings={
            "size": size_label, "gsm8k_n": gsm8k_n, "if_max_tokens": if_max_tokens, "gsm_max_tokens": gsm_max_tokens,
            "temperature": 0.0, "enable_thinking": False, "non_inferiority_margin": non_inf_margin,
            "candidates": ["instruct", "base", "tv_global_0.85", "tv_mlp_0.75", "tv_asym_fa1.10_mlp0.75_dn0.80"],
        },
        include_dataset_manifest=True,
    )
    base_model, _ = load_model(Path(base_dir), strict=False)
    n_params = sum(v.size for _, v in tree_flatten(base_model.parameters()))
    use_chunked = (n_params > 5_000_000_000)

    tmp_dir = None
    n_chunks = 0
    base_weights = None
    inst_weights = None
    try:
        if use_chunked:
            tmp_dir = tempfile.mkdtemp(prefix=f"wsp_chat_{size_label}_")
            n_chunks = save_weight_chunks(base_model, tmp_dir, "base", n_chunks=6)
            del base_model
            gc.collect()
            mx.clear_cache()
            inst_model, _ = load_model(Path(inst_dir), strict=False)
            save_weight_chunks(inst_model, tmp_dir, "inst", n_chunks=n_chunks)
        else:
            inst_model, _ = load_model(Path(inst_dir), strict=False)
            base_weights = dict(tree_flatten(base_model.parameters()))
            inst_weights = dict(tree_flatten(inst_model.parameters()))
            del base_model
            gc.collect()
            mx.clear_cache()

        tokenizer = load_tokenizer(Path(inst_dir))

        def _set_tv(a_lin, a_fa, a_mlp, a_oth):
            if use_chunked:
                apply_task_vector_scaling_chunked(inst_model, tmp_dir, n_chunks, a_lin, a_fa, a_mlp, a_oth)
            else:
                apply_task_vector_scaling(inst_model, base_weights, inst_weights, a_lin, a_fa, a_mlp, a_oth)

        candidates = [
            ("instruct",                     (1.00, 1.00, 1.00, 1.00)),
            ("base",                         (0.00, 0.00, 0.00, 0.00)),
            ("tv_global_0.85",               (0.85, 0.85, 0.85, 0.85)),
            ("tv_mlp_0.75",                  (1.00, 1.00, 0.75, 1.00)),
            ("tv_asym_fa1.10_mlp0.75_dn0.80",(0.80, 1.10, 0.75, 0.85)),
        ]

        results = {}
        for name, alphas in candidates:
            _set_tv(*alphas)
            r = eval_custom_if_and_chat_gsm8k(inst_model, tokenizer, gsm8k_n=gsm8k_n, if_max_tokens=if_max_tokens, gsm_max_tokens=gsm_max_tokens)
            results[name] = r
            g_cut = sum(1 for x in r["chat_gsm8k_50"]["records"] if x["stop_reason"] == "length")
            print(f"  {name:30s} | Custom-IF-40={r['custom_if_40']['acc']*100:5.1f}% ({r['custom_if_40']['correct']:2d}/{r['custom_if_40']['n']}) "
                  f"| Chat-GSM8K={r['chat_gsm8k_50']['acc']*100:5.1f}% ({r['chat_gsm8k_50']['correct']:2d}/{r['chat_gsm8k_50']['n']}, cut={g_cut:2d}) "
                  f"| Combined={r['combined_acc']*100:5.1f}% ({r['time']}s)", flush=True)

        inst_r = results["instruct"]
        base_r = results["base"]
        comparisons_vs_inst = {}
        comparisons_vs_base = {}
        for name in results:
            if name != "instruct":
                c_if = compare_binary_flags(inst_r["custom_if_40"]["flags"], results[name]["custom_if_40"]["flags"])
                c_gsm = compare_binary_flags(inst_r["chat_gsm8k_50"]["flags"], results[name]["chat_gsm8k_50"]["flags"])
                c_comb = compare_binary_flags(inst_r["combined_flags"], results[name]["combined_flags"])
                c_if["non_inferior"] = bool(c_if["wilson_ci95_lo"] >= non_inf_margin)
                c_comb["non_inferior"] = bool(c_comb["wilson_ci95_lo"] >= non_inf_margin)
                comparisons_vs_inst[name] = {"custom_if_40": c_if, "chat_gsm8k_50": c_gsm, "combined": c_comb}
            if name != "base":
                comparisons_vs_base[name] = {
                    "custom_if_40": compare_binary_flags(base_r["custom_if_40"]["flags"], results[name]["custom_if_40"]["flags"]),
                    "chat_gsm8k_50": compare_binary_flags(base_r["chat_gsm8k_50"]["flags"], results[name]["chat_gsm8k_50"]["flags"]),
                    "combined": compare_binary_flags(base_r["combined_flags"], results[name]["combined_flags"]),
                }

        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"chat_if_{size_label}.json")
        summary_results = {
            name: {
                "custom_if_40": {k: v for k, v in r["custom_if_40"].items() if k != "records"},
                "chat_gsm8k_50": {k: v for k, v in r["chat_gsm8k_50"].items() if k != "records"},
                "combined_acc": r["combined_acc"],
                "time": r["time"],
            }
            for name, r in results.items()
        }
        with open(out_path, "w") as f:
            json.dump({
                "run_id": prov["run_id"],
                "size": size_label,
                "suite_note": "custom_if_40 is a custom 40-prompt programmatic IF suite (not official google/IFEval); chat_gsm8k_50 reformats gsm8k_test[:50] with chat template (enable_thinking=False).",
                "non_inferiority_margin": non_inf_margin,
                "provenance": prov,
                "results": summary_results,
                "vs_instruct": comparisons_vs_inst,
                "vs_base": comparisons_vs_base,
            }, f, indent=2)

        art_dir = os.path.join(out_dir, "artifacts")
        os.makedirs(art_dir, exist_ok=True)
        raw_path = os.path.join(art_dir, f"chat_if_{size_label}_raw.json")
        with open(raw_path, "w") as f:
            json.dump({"run_id": prov["run_id"], "size": size_label, "provenance": prov, "full_results": results}, f, indent=2)
        print(f"Saved Chat/Custom-IF control -> {out_path} (raw generations -> {raw_path})", flush=True)
    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run grader unit tests (CPU only)")
    ap.add_argument("--size", choices=["0.8B", "2B", "4B", "9B"])
    ap.add_argument("--gsm8k-n", type=int, default=50)
    ap.add_argument("--gsm-max-tokens", type=int, default=5000)
    ap.add_argument("--if-max-tokens", type=int, default=256)
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    args = ap.parse_args()
    if args.self_test:
        run_self_tests()
        sys.exit(0)
    if not args.size:
        ap.error("--size is required unless --self-test is set")
    from benchmarks import ensure_all_benchmarks
    ensure_all_benchmarks()
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    run_chat_if_control(
        args.size,
        os.path.join(models_dir, f"Qwen3.5-{args.size}-Base"),
        os.path.join(models_dir, f"Qwen3.5-{args.size}"),
        gsm8k_n=args.gsm8k_n,
        gsm_max_tokens=args.gsm_max_tokens,
        if_max_tokens=args.if_max_tokens,
        out_dir=args.out_dir,
    )
