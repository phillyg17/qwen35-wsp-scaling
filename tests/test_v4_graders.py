"""CPU-only unit tests for v4_thinking graders, delimiter splitting, and repetition flags."""
import json
from pathlib import Path
import unittest

from v4_graders import (
    detect_repetition,
    extract_last_boxed,
    grade_humaneval_plus,
    grade_ifeval,
    grade_math500,
    split_thinking_response,
)

ROOT = Path(__file__).resolve().parents[1]


class V4GraderTests(unittest.TestCase):
    def test_thinking_delimiter_split(self):
        # Thinking ON, closed
        sp = split_thinking_response("Step 1... step 2.\n</think>\n\nFinal answer: \\boxed{42}", enable_thinking=True)
        self.assertTrue(sp["thinking_closed"])
        self.assertEqual(sp["final_text"], "Final answer: \\boxed{42}")
        self.assertIn("Step 1", sp["reasoning_text"])

        # Thinking ON, unclosed -> empty final text (must fail grading)
        sp_unc = split_thinking_response("Still thinking... \\boxed{42}", enable_thinking=True)
        self.assertFalse(sp_unc["thinking_closed"])
        self.assertEqual(sp_unc["final_text"], "")

        # Thinking OFF, raw text untouched (zero cleanup)
        sp_off = split_thinking_response("  Exact response with spaces  ", enable_thinking=False)
        self.assertTrue(sp_off["thinking_closed"])
        self.assertEqual(sp_off["final_text"], "  Exact response with spaces  ")

    def test_repetition_detector(self):
        self.assertFalse(detect_repetition("This is a normal mathematical derivation with unique steps.")["repetition_flag"])
        looped = ("Wait let me check that again carefully. " * 12)
        self.assertTrue(detect_repetition(looped)["repetition_flag"])

    def test_math500_grader(self):
        self.assertEqual(extract_last_boxed("First \\boxed{1} then \\boxed{\\frac{1}{2}}"), "\\frac{1}{2}")
        it = {"answer": "\\frac{1}{2}"}
        self.assertEqual(grade_math500(it, "Therefore the result is \\boxed{0.5}.")["ok"], 1)
        self.assertEqual(grade_math500(it, "Therefore the result is \\boxed{0.25}.")["ok"], 0)
        # Missing final text (e.g. unclosed thinking) must fail and report has_final_answer=False
        empty_res = grade_math500(it, "")
        self.assertEqual(empty_res["ok"], 0)
        self.assertFalse(empty_res["has_final_answer"])

    @unittest.skipUnless(
        (ROOT / "data_v4" / "ifeval_pilot.json").exists() and (ROOT / "third_party" / "ifeval").exists(),
        "Requires local data_v4/ and third_party/ifeval/ (run setup_v4_benchmarks.py)",
    )
    def test_ifeval_grader_no_cleanup(self):
        # Unclosed thinking -> empty final_text -> must fail
        pilot = json.loads((ROOT / "data_v4" / "ifeval_pilot.json").read_text())
        it = pilot[0]
        empty = grade_ifeval(it, "")
        self.assertEqual(empty["ok"], 0)
        self.assertFalse(empty["has_final_answer"])
        # Simple uppercase-only constraint fixture
        fake = {
            "key": 999999,
            "prompt": "Reply in ALL CAPS.",
            "instruction_id_list": ["change_case:english_capital"],
            "kwargs": [{}],
        }
        self.assertEqual(grade_ifeval(fake, "THIS IS A COMPLETE ENGLISH SENTENCE IN ALL CAPITAL LETTERS.")["ok"], 1)
        self.assertEqual(grade_ifeval(fake, "This is a complete English sentence with lowercase letters.")["ok"], 0)

    @unittest.skipUnless(
        (ROOT / "data_v4" / "humaneval_plus_pilot.json").exists(),
        "Requires local data_v4/ (run setup_v4_benchmarks.py)",
    )
    def test_humaneval_plus_grader(self):
        pilot = json.loads((ROOT / "data_v4" / "humaneval_plus_pilot.json").read_text())
        it = pilot[0]
        good = f"```python\n{it['prompt']}{it['canonical_solution']}\n```"
        res_ok = grade_humaneval_plus(it, good)
        self.assertEqual(res_ok["ok"], 1)
        self.assertEqual(res_ok["base_pass"], 1)
        self.assertEqual(res_ok["plus_pass"], 1)

        bad = f"```python\n{it['prompt']}    return None\n```"
        res_bad = grade_humaneval_plus(it, bad)
        self.assertEqual(res_bad["ok"], 0)

        loop = f"```python\n{it['prompt']}    while True: pass\n```"
        res_loop = grade_humaneval_plus(it, loop)
        self.assertEqual(res_loop["ok"], 0)
        self.assertIn("timeout", res_loop["exec_status"])

        empty = grade_humaneval_plus(it, "")
        self.assertEqual(empty["ok"], 0)
        self.assertFalse(empty["has_final_answer"])


if __name__ == "__main__":
    unittest.main()
