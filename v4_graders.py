"""
Fixed, Deterministic Official Graders & Telemetry Helpers for v4_thinking.

Implements:
  1. Strict `<think>...</think>` delimiter splitting (zero repair/cleanup on final text)
  2. Deterministic repetition detector (separate from truncation & missing-answer flags)
  3. MATH-500 grader using HuggingFace `math-verify` (0.9.0) on final response only
  4. Official Google Research IFEval grader (strict + loose, prompt & instruction level)
  5. Official EvalPlus HumanEval+ grader (base + plus augmented tests, isolated worker)
"""
import collections, os, pickle, re, subprocess, sys, tempfile
import nltk

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
NLTK_DIR = os.path.join(WSP_DIR, "third_party", "nltk_data")
if os.path.isdir(NLTK_DIR) and NLTK_DIR not in nltk.data.path:
    nltk.data.path.insert(0, NLTK_DIR)

GRADER_VERSIONS = {
    "math500": "math_verify-0.9.0",
    "ifeval": "google-research-ifeval-apache2",
    "humaneval_plus": "evalplus-0.3.1",
    "mmlu_pro_v4": "mc_letter_strict-1.0",
    "gpqa_diamond": "mc_letter_strict-1.0",
}


def build_benchmark_user_prompt(benchmark: str, item: dict) -> str:
    """Fixed user prompt per benchmark (identical between thinking=off and thinking=on)."""
    if benchmark == "math500":
        return f"{item['problem'].strip()}\n\nPut your final answer within \\boxed{{}}."
    if benchmark == "ifeval":
        # Official IFEval prompts must be passed verbatim with zero wrapper text
        return item["prompt"]
    if benchmark == "humaneval_plus":
        return (
            "Complete the following Python function. Return only valid Python code inside a ```python``` code block.\n\n"
            f"```python\n{item['prompt']}```"
        )
    if benchmark in ("mmlu_pro_v4", "gpqa_diamond"):
        letters = "ABCDEFGHIJ"[: len(item["options"])]
        opts_txt = "\n".join(f"{l}. {o}" for l, o in zip(letters, item["options"]))
        return (
            f"{item['question'].strip()}\n\n"
            f"Options:\n{opts_txt}\n\n"
            f"Put your final answer letter ({letters[0]}-{letters[-1]}) within \\boxed{{}}."
        )
    raise ValueError(f"Unknown benchmark: {benchmark}")


def split_thinking_response(raw_text: str, enable_thinking: bool) -> dict:
    """
    Strictly splits reasoning vs final response using Qwen3.5's official `</think>` delimiter.
    Never performs cleanup that could repair formatting or instruction violations.
    """
    if enable_thinking:
        # Official template appends `<|im_start|>assistant\n<think>\n`, so raw_text starts inside <think>
        if "</think>" in raw_text:
            reasoning, final = raw_text.split("</think>", 1)
            # Strip only leading newlines immediately following the closing delimiter
            final = final.lstrip("\n")
            return {
                "thinking_closed": True,
                "spurious_think_tag": False,
                "reasoning_text": reasoning,
                "final_text": final,
            }
        return {
            "thinking_closed": False,
            "spurious_think_tag": False,
            "reasoning_text": raw_text,
            "final_text": "",
        }
    # Thinking off: template already closed `<think>\n\n</think>\n\n`
    if "<think>" in raw_text and "</think>" in raw_text:
        after_open = raw_text.split("<think>", 1)[1]
        reasoning, final = after_open.split("</think>", 1)
        return {
            "thinking_closed": True,
            "spurious_think_tag": True,
            "reasoning_text": reasoning,
            "final_text": final.lstrip("\n"),
        }
    return {
        "thinking_closed": True,
        "spurious_think_tag": False,
        "reasoning_text": "",
        "final_text": raw_text,
    }


def detect_repetition(text: str) -> dict:
    """Fixed, deterministic repetition detector (kept separate from truncation & missing-answer flags)."""
    if not text:
        return {"repetition_flag": False, "max_char_ngram_repeats": 0, "max_word_ngram_repeats": 0}
    max_c = 0
    if len(text) >= 32:
        c_counts = collections.Counter(text[i : i + 32] for i in range(0, len(text) - 31, 8))
        max_c = max(c_counts.values(), default=0)
    words = text.split()
    max_w = 0
    if len(words) >= 10:
        w_counts = collections.Counter(tuple(words[i : i + 10]) for i in range(len(words) - 9))
        max_w = max(w_counts.values(), default=0)
    return {
        "repetition_flag": bool(max_c >= 5 or max_w >= 5),
        "max_char_ngram_repeats": int(max_c),
        "max_word_ngram_repeats": int(max_w),
    }


def extract_last_boxed(text: str) -> str | None:
    """Extracts the content of the last balanced \\boxed{...} expression in `text`."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def grade_math500(item: dict, final_text: str) -> dict:
    """Grades MATH-500 on `final_text` ONLY using HuggingFace `math-verify`."""
    from math_verify import parse, verify

    gold_str = str(item["answer"]).strip()
    if not final_text or not final_text.strip():
        return {
            "ok": 0,
            "has_final_answer": False,
            "extracted_answer": None,
            "extraction_method": "none",
            "grader_version": GRADER_VERSIONS["math500"],
        }

    boxed = extract_last_boxed(final_text)
    if boxed is not None:
        ext_str = boxed
        method = "boxed"
    else:
        ext_str = final_text.strip()
        method = "full_final_parse"

    try:
        gold_parsed = parse(f"${gold_str}$")
        if not gold_parsed:
            gold_parsed = parse(gold_str)
        pred_parsed = parse(f"${ext_str}$") if method == "boxed" else parse(ext_str)
        if not pred_parsed and method == "boxed":
            pred_parsed = parse(ext_str)
        has_ans = bool(pred_parsed) or (boxed is not None and len(boxed) > 0)
        ok = int(bool(gold_parsed and pred_parsed and verify(gold_parsed, pred_parsed)))
        if not ok and boxed is not None:
            # Fallback exact normalized string match for edge expressions (e.g. coordinates/text)
            if re.sub(r"\s+", "", boxed) == re.sub(r"\s+", "", gold_str):
                ok = 1
    except Exception:
        has_ans = boxed is not None
        ok = 0

    return {
        "ok": ok,
        "has_final_answer": bool(has_ans),
        "extracted_answer": boxed if boxed is not None else (ext_str[-120:] if has_ans else None),
        "extraction_method": method,
        "grader_version": GRADER_VERSIONS["math500"],
    }


def grade_ifeval(item: dict, final_text: str) -> dict:
    """Grades Official IFEval on `final_text` ONLY (zero repair/cleanup)."""
    from third_party.ifeval import evaluation_lib

    if not final_text or not final_text.strip():
        n_inst = len(item["instruction_id_list"])
        return {
            "ok": 0,
            "strict_prompt_acc": 0,
            "strict_instruction_list": [False] * n_inst,
            "loose_prompt_acc": 0,
            "loose_instruction_list": [False] * n_inst,
            "has_final_answer": False,
            "extracted_answer": None,
            "grader_version": GRADER_VERSIONS["ifeval"],
        }

    inp = evaluation_lib.InputExample(
        key=int(item["key"]),
        instruction_id_list=list(item["instruction_id_list"]),
        prompt=item["prompt"],
        kwargs=[dict(k) for k in item["kwargs"]],
    )
    resp_map = {item["prompt"]: final_text}
    strict_out = evaluation_lib.test_instruction_following_strict(inp, resp_map)
    loose_out = evaluation_lib.test_instruction_following_loose(inp, resp_map)
    return {
        "ok": int(bool(strict_out.follow_all_instructions)),
        "strict_prompt_acc": int(bool(strict_out.follow_all_instructions)),
        "strict_instruction_list": [bool(x) for x in strict_out.follow_instruction_list],
        "loose_prompt_acc": int(bool(loose_out.follow_all_instructions)),
        "loose_instruction_list": [bool(x) for x in loose_out.follow_instruction_list],
        "has_final_answer": True,
        "extracted_answer": f"strict={int(bool(strict_out.follow_all_instructions))},loose={int(bool(loose_out.follow_all_instructions))}",
        "grader_version": GRADER_VERSIONS["ifeval"],
    }


def extract_python_code(final_text: str, prompt_code: str, entry_point: str) -> tuple[str | None, str]:
    """Extracts runnable Python solution from `final_text` ONLY."""
    if not final_text or not final_text.strip():
        return None, "empty"

    # Prefer fenced ```python ... ``` or ``` ... ``` block
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", final_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Choose the block defining entry_point if present, otherwise the last code block
        chosen = None
        for b in reversed(blocks):
            if f"def {entry_point}" in b:
                chosen = b
                break
        code = chosen if chosen is not None else blocks[-1]
        method = "fenced_block"
    else:
        code = final_text
        method = "raw_text"

    code = code.strip("\n")
    if not code.strip():
        return None, "empty_block"

    if f"def {entry_point}" in code:
        # Prepend header imports from prompt_code in case model omitted `from typing import ...`
        header_lines = []
        for ln in prompt_code.splitlines():
            if ln.startswith(f"def {entry_point}"):
                break
            if ln.startswith("import ") or ln.startswith("from "):
                header_lines.append(ln)
        prefix = ("\n".join(header_lines) + "\n\n") if header_lines else ""
        return prefix + code + "\n", method

    # Otherwise treat as indented function body appended to prompt_code
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln if ln.strip() else ln for ln in lines]
    return prompt_code + "\n".join(lines) + "\n", f"{method}_body"


_EVALPLUS_CACHE = {}


_EVALPLUS_WORKER = r"""
import os, pickle, shutil, sys
import numpy as np
from evalplus.eval import _poly, is_floats
from evalplus.eval.utils import TimeoutException, create_tempdir, reliability_guard, swallow_io, time_limit

payload = pickle.loads(open(sys.argv[1], "rb").read())
code = payload["code"]
entry_point = payload["entry_point"]
inputs = payload["inputs"]
expected = payload["expected"]
atol = payload["atol"]
per_test_timeout = payload["per_test_timeout"]

with create_tempdir():
    rmtree, rmdir, chdir = shutil.rmtree, os.rmdir, os.chdir
    reliability_guard(maximum_memory_bytes=None)
    exec_globals = {}
    try:
        with swallow_io():
            with time_limit(per_test_timeout):
                exec(code, exec_globals)
            fn = exec_globals[entry_point]
        for i, inp in enumerate(inputs):
            with time_limit(per_test_timeout):
                with swallow_io():
                    out = fn(*inp)
            exp = expected[i]
            if entry_point == "find_zero":
                if abs(_poly(*inp, out)) <= atol:
                    continue
                print("FAIL")
                sys.exit(0)
            exact_match = (out == exp)
            atol_eff = 1e-6 if (atol == 0 and is_floats(exp)) else atol
            if not exact_match and atol_eff != 0:
                if type(out) != type(exp):
                    print("FAIL")
                    sys.exit(0)
                if isinstance(exp, (list, tuple)) and len(out) != len(exp):
                    print("FAIL")
                    sys.exit(0)
                if not np.allclose(out, exp, rtol=1e-07, atol=atol_eff):
                    print("FAIL")
                    sys.exit(0)
            elif not exact_match:
                print("FAIL")
                sys.exit(0)
        print("PASS")
    except (TimeoutError, TimeoutException):
        print("TIMEOUT")
    except BaseException as exc:
        print(f"FAIL:{type(exc).__name__}")
    finally:
        shutil.rmtree, os.rmdir, os.chdir = rmtree, rmdir, chdir
"""


def _run_evalplus_isolated(code: str, entry_point: str, inputs: list, expected: list, atol: float, wall_timeout: float = 8.0) -> str:
    """Runs official EvalPlus inputs/expected oracle in an isolated OS subprocess with hard wall timeout."""
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tf:
        pickle.dump(
            {
                "code": code,
                "entry_point": entry_point,
                "inputs": inputs,
                "expected": expected,
                "atol": atol,
                "per_test_timeout": 2.0,
            },
            tf,
        )
        pkl_path = tf.name
    try:
        res = subprocess.run(
            [sys.executable, "-c", _EVALPLUS_WORKER, pkl_path],
            capture_output=True,
            text=True,
            timeout=wall_timeout,
        )
        out = (res.stdout or "").strip().splitlines()
        last = out[-1].strip() if out else ""
        if last == "PASS":
            return "pass"
        if last == "TIMEOUT":
            return "timeout"
        return "fail"
    except subprocess.TimeoutExpired:
        return "timeout"
    finally:
        if os.path.exists(pkl_path):
            os.remove(pkl_path)


def _get_evalplus_oracle():
    if "probs" not in _EVALPLUS_CACHE:
        from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash
        from evalplus.evaluate import get_groundtruth
        probs = get_human_eval_plus()
        gt = get_groundtruth(probs, get_human_eval_plus_hash(), [])
        _EVALPLUS_CACHE["probs"] = probs
        _EVALPLUS_CACHE["gt"] = gt
    return _EVALPLUS_CACHE["probs"], _EVALPLUS_CACHE["gt"]


def grade_humaneval_plus(item: dict, final_text: str) -> dict:
    """Grades HumanEval+ (base + plus augmented tests) in an isolated OS subprocess."""
    code, method = extract_python_code(final_text, item["prompt"], item["entry_point"])
    if code is None:
        return {
            "ok": 0,
            "base_pass": 0,
            "plus_pass": 0,
            "has_final_answer": False,
            "exec_status": "no_code",
            "extracted_answer": None,
            "extraction_method": method,
            "grader_version": GRADER_VERSIONS["humaneval_plus"],
        }

    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError:
        return {
            "ok": 0,
            "base_pass": 0,
            "plus_pass": 0,
            "has_final_answer": True,
            "exec_status": "syntax_error",
            "extracted_answer": code,
            "extraction_method": method,
            "grader_version": GRADER_VERSIONS["humaneval_plus"],
        }

    probs, gt = _get_evalplus_oracle()
    tid = item["task_id"]
    p = probs[tid]
    sb = _run_evalplus_isolated(code, p["entry_point"], p["base_input"], gt[tid]["base"], p["atol"], wall_timeout=8.0)
    if sb == "pass":
        sp = _run_evalplus_isolated(code, p["entry_point"], p["plus_input"], gt[tid]["plus"], p["atol"], wall_timeout=12.0)
    else:
        sp = "fail"

    base_ok = int(sb == "pass")
    plus_ok = int(sb == "pass" and sp == "pass")
    status = "pass" if plus_ok else (f"base_only_{sp}" if base_ok else f"base_{sb}")
    return {
        "ok": plus_ok,
        "base_pass": base_ok,
        "plus_pass": plus_ok,
        "has_final_answer": True,
        "exec_status": status,
        "extracted_answer": code,
        "extraction_method": method,
        "grader_version": GRADER_VERSIONS["humaneval_plus"],
    }


def _clean_boxed_letter(raw_box: str, valid_letters: str) -> str | None:
    s = raw_box.strip()
    # Unwrap common LaTeX wrappers like \text{A}, \mathrm{B}, \mathbf{C}
    for _ in range(3):
        m = re.fullmatch(r"\\(?:text|textbf|mathrm|mathbf|rm|bf)\s*\{(.+)\}", s)
        if not m:
            break
        s = m.group(1).strip()
    s = s.strip("$*`()[] \t\r\n.")
    if len(s) == 1 and s.upper() in valid_letters:
        return s.upper()
    m_lead = re.match(rf"^([{valid_letters}])(?:\.|\)|:|\s|$)", s)
    if m_lead:
        return m_lead.group(1)
    return None


def grade_mc_letter(item: dict, final_text: str, benchmark: str) -> dict:
    """Strict, deterministic multiple-choice option-letter grader for MMLU-Pro and GPQA Diamond."""
    valid_letters = "ABCDEFGHIJ"[: len(item["options"])]
    gold = str(item["answer_letter"]).strip().upper()
    if not final_text or not final_text.strip():
        return {
            "ok": 0,
            "has_final_answer": False,
            "extracted_answer": None,
            "gold_answer": gold,
            "extraction_method": "empty",
            "grader_version": GRADER_VERSIONS[benchmark],
        }

    # 1. Primary: last \boxed{...}
    boxed = extract_last_boxed(final_text)
    if boxed is not None:
        letter = _clean_boxed_letter(boxed, valid_letters)
        if letter is not None:
            return {
                "ok": int(letter == gold),
                "has_final_answer": True,
                "extracted_answer": letter,
                "gold_answer": gold,
                "extraction_method": "boxed",
                "grader_version": GRADER_VERSIONS[benchmark],
            }

    # 2. Fallback: explicit "final answer is X" / "answer: (X)" statement (last match)
    pat = re.compile(
        rf"(?:final\s+answer|the\s+correct\s+answer|correct\s+answer|the\s+answer|answer)\s*(?:is|:)\s*"
        rf"(?:option\s*)?(?:\*\*|\$|\\\(|\()?\s*([{valid_letters}])(?:\*\*|\$|\\\)|\)|\.|\b)",
        re.IGNORECASE,
    )
    matches = list(pat.finditer(final_text))
    if matches:
        letter = matches[-1].group(1).upper()
        return {
            "ok": int(letter == gold),
            "has_final_answer": True,
            "extracted_answer": letter,
            "gold_answer": gold,
            "extraction_method": "answer_phrase",
            "grader_version": GRADER_VERSIONS[benchmark],
        }

    # 3. Fallback: standalone final non-empty line with solely an option letter
    non_empty = [ln.strip() for ln in final_text.splitlines() if ln.strip()]
    if non_empty:
        m_last = re.fullmatch(rf"(?:\*\*|\()?\s*([{valid_letters}])\s*(?:\)|\*\*|\.)?", non_empty[-1])
        if m_last:
            letter = m_last.group(1).upper()
            return {
                "ok": int(letter == gold),
                "has_final_answer": True,
                "extracted_answer": letter,
                "gold_answer": gold,
                "extraction_method": "final_line",
                "grader_version": GRADER_VERSIONS[benchmark],
            }

    return {
        "ok": 0,
        "has_final_answer": False,
        "extracted_answer": None,
        "gold_answer": gold,
        "extraction_method": "none",
        "grader_version": GRADER_VERSIONS[benchmark],
    }


def grade_item(benchmark: str, item: dict, final_text: str) -> dict:
    if benchmark == "math500":
        return grade_math500(item, final_text)
    if benchmark == "ifeval":
        return grade_ifeval(item, final_text)
    if benchmark == "humaneval_plus":
        return grade_humaneval_plus(item, final_text)
    if benchmark in ("mmlu_pro_v4", "gpqa_diamond"):
        return grade_mc_letter(item, final_text, benchmark)
    raise ValueError(f"Unknown benchmark: {benchmark}")
