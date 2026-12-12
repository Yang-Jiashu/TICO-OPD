"""Offline regression tests for the standalone scorer and JSONL replay."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from math_answer import extract_answer, is_correct
from rescore_math import rescore


class MathAnswerTest(unittest.TestCase):
    def test_boxed_labels_round_trip(self):
        for dataset, count in [("math500", 500), ("aime24", 30), ("aime25", 30)]:
            data = ROOT / "data" / "math" / f"{dataset}.jsonl"
            lines = data.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), count)
            for i, line in enumerate(lines, 1):
                label = json.loads(line)["label"]
                with self.subTest(dataset=dataset, line=i):
                    self.assertTrue(is_correct(rf"\boxed{{{label}}}", label))

    def test_nested_and_escaped_braces(self):
        expr = r"\frac{3\sqrt{3}}{4}"
        self.assertTrue(is_correct(rf"\boxed{{1}} then \boxed{{{expr}}}.", expr))
        self.assertTrue(is_correct(r"\boxed{\{1\pm\sqrt{5},-2\}}", r"\{1\pm\sqrt{5},-2\}"))
        self.assertTrue(is_correct(r"\boxed{5}", r"Working ... \boxed{5}"))

    def test_no_numeric_suffix_matching(self):
        for prediction, reference in [
            (r"\boxed{51}", r"\sqrt{51}"),
            (r"\sqrt{51}", "51"),
            (r"\boxed{4}", r"\frac{3\sqrt{3}}{4}"),
            (r"\boxed{35}", "3,5"),
            (r"\boxed{(1,23)}", "(12,3)"),
            ("5", "6 - 5i"),
            ("41", "x=41"),
        ]:
            with self.subTest(prediction=prediction):
                self.assertFalse(is_correct(prediction, reference))

    def test_exact_numeric_equivalence(self):
        for answer in ["0.5", ".50", "2/4", r"\dfrac{5}{10}", r"\frac12", r"\frac{-1}{-2}"]:
            self.assertTrue(is_correct(rf"\boxed{{{answer}}}", "1/2"))
        self.assertTrue(is_correct("-0.75", r"-\frac{3}{4}"))
        self.assertTrue(is_correct("10,080", "10080"))
        self.assertFalse(is_correct("9007199254740993.0", "9007199254740992"))

    def test_final_marker(self):
        self.assertTrue(is_correct(r"First \frac{2}{5}. Final answer is $\sqrt{51}$.", r"\sqrt{51}"))
        self.assertEqual(extract_answer("Answer is 2. Therefore, 3."), "3")

    def test_invalid_inputs(self):
        for malformed in [None, "", r"\boxed{}", r"\boxed{5", "1/0", r"\frac{1}{0}"]:
            self.assertFalse(is_correct(malformed, malformed))
            self.assertFalse(is_correct(malformed, "5"))


class ReplayTest(unittest.TestCase):
    def test_replay_preserves_input_and_overwrites_stale_scores(self):
        with TemporaryDirectory() as root:
            src, dst = Path(root) / "in.jsonl", Path(root) / "out.jsonl"
            record = {"reference": r"\sqrt{51}", "predictions": ["51", r"\boxed{\sqrt{51}}"], "correct": [True, False]}
            original = json.dumps(record) + "\n" + json.dumps({**record, "reference": "3"}) + "\n"
            src.write_text(original)
            summary = rescore(src, dst)
            self.assertEqual(summary["pass_at_n"], 0.5)
            self.assertEqual(summary["n_samples"], 2)
            records = [json.loads(line) for line in dst.read_text().splitlines()]
            self.assertEqual(records[0]["predictions"], record["predictions"])
            self.assertEqual(records[0]["correct"], [False, True])
            self.assertEqual(records[0]["extracted"], ["51", r"\sqrt{51}"])
            self.assertFalse(records[1]["pass_at_n"])
            with self.assertRaises(FileExistsError):
                rescore(src, src)
            self.assertEqual(src.read_text(), original)

    def test_no_partial_output_from_invalid_input(self):
        with TemporaryDirectory() as root:
            src, dst = Path(root) / "in.jsonl", Path(root) / "out.jsonl"
            src.write_text('{"reference":1,"predictions":["1"]}\n{"reference":2,"predictions":["1","2"]}\n')
            with self.assertRaises(ValueError):
                rescore(src, dst)
            self.assertFalse(dst.exists())
