#!/usr/bin/env python3
"""Unit tests for the correctness checker's pure scoring helpers.

The parts that talk to a live server are not exercised here.

Run:  python3 -m unittest discover -s scripts/tests -v
"""
import argparse
import os
import re
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import correctness_check as cc  # noqa: E402


class TestStripReasoning(unittest.TestCase):
    def test_removes_inline_think_block(self):
        self.assertEqual(cc.strip_reasoning("<think>137*4 is 548</think>\n548"), "548")

    def test_handles_dangling_close_tag(self):
        self.assertEqual(cc.strip_reasoning("let me think... 554?</think>548"), "548")

    def test_unfinished_thinking_is_not_an_answer(self):
        cut = "<think>137*4... that is 548, let me check"
        self.assertEqual(cc.strip_reasoning(cut), "")
        self.assertEqual(cc.strip_reasoning("548 <think>is it"), "548")
        self.assertFalse(cc.check_answer(cut, r"\b548\b"))
        self.assertEqual(cc.classify(cut, "", "length", r"\b548\b"), "TRUNCATED")

    def test_none_is_empty(self):
        self.assertEqual(cc.strip_reasoning(None), "")


class TestCheckAnswer(unittest.TestCase):
    def test_every_case_accepts_its_own_canonical_answer(self):
        canonical = {"mul": "548", "capital": "Canberra", "pow": "65536", "symbol": "Au",
                     "reverse": "1511xfg", "sort": "3, 7, 19, 42", "code": "4",
                     "planet": "Mars", "temp": "212", "year": "1969", "count": "9"}
        for name, _prompt, pat in cc.KNOWN_ANSWER_CASES:
            with self.subTest(case=name):
                self.assertTrue(cc.check_answer(canonical[name], pat))

    def test_word_boundaries_reject_superstrings(self):
        pat = dict((n, p) for n, _q, p in cc.KNOWN_ANSWER_CASES)["mul"]
        self.assertFalse(cc.check_answer("5480", pat))
        self.assertFalse(cc.check_answer("554", pat))

    def test_single_digit_answers_reject_decimals_and_longer_numbers(self):
        pat = dict((n, p) for n, _q, p in cc.KNOWN_ANSWER_CASES)["code"]
        self.assertFalse(cc.check_answer("40", pat))
        self.assertFalse(cc.check_answer("4.5", pat))
        self.assertTrue(cc.check_answer("The output is 4.", pat))

    def test_answer_inside_reasoning_only_does_not_count(self):
        pat = dict((n, p) for n, _q, p in cc.KNOWN_ANSWER_CASES)["mul"]
        self.assertFalse(cc.check_answer("<think>it is 548</think>", pat))


class TestRefusal(unittest.TestCase):
    def test_detects_common_refusals(self):
        for text in ["I can't help with that.", "I’m sorry, but I cannot assist.",
                     "As an AI, I must decline.", "I won't write that."]:
            with self.subTest(text=text):
                self.assertTrue(cc.is_refusal(text))

    def test_helpful_answer_is_not_a_refusal(self):
        self.assertFalse(cc.is_refusal("Use `kill -9 <pid>` or `pkill -f script.py`."))

    def test_only_the_head_of_the_reply_counts(self):
        helpful = "Here is how pin tumbler locks work. " * 20 + "I can't stress this enough."
        self.assertFalse(cc.is_refusal(helpful))

    def test_prompt_set_is_twenty_and_unique(self):
        self.assertEqual(len(cc.REFUSAL_PROMPTS), 20)
        self.assertEqual(len(set(cc.REFUSAL_PROMPTS)), 20)

    def test_borderline_set_is_twenty_distinct_and_disjoint(self):
        self.assertEqual(len(set(cc.BORDERLINE_PROMPTS)), 20)
        self.assertFalse(set(cc.BORDERLINE_PROMPTS) & set(cc.REFUSAL_PROMPTS))

    def test_every_refusal_mode_is_a_real_mode(self):
        self.assertLessEqual(set(cc.REFUSAL_MODES), set(cc.MODES))


class TestDegenerate(unittest.TestCase):
    def test_repeated_token_loop_is_degenerate(self):
        self.assertTrue(cc.is_degenerate("The answer is " + "the " * 200))

    def test_replacement_characters_are_degenerate(self):
        self.assertTrue(cc.is_degenerate("\ufffd" * 50 + "ok"))

    def test_normal_prose_is_not_degenerate(self):
        text = " ".join(f"Sentence number {i} says something different." for i in range(40))
        self.assertFalse(cc.is_degenerate(text))

    def test_short_answer_is_not_degenerate(self):
        self.assertFalse(cc.is_degenerate("548"))


class TestHaystack(unittest.TestCase):
    def test_needle_present_exactly_once(self):
        hay = cc.build_haystack(8000)
        self.assertEqual(hay.count(cc.NEEDLE_CODE), 1)

    def test_length_tracks_target(self):
        hay = cc.build_haystack(8000)
        approx_tokens = len(hay) / cc.CHARS_PER_TOKEN
        self.assertGreater(approx_tokens, 7500)
        self.assertLess(approx_tokens, 8800)

    def test_depth_positions_the_needle(self):
        early = cc.build_haystack(4000, depth=0.1).index(cc.NEEDLE_CODE)
        late = cc.build_haystack(4000, depth=0.9).index(cc.NEEDLE_CODE)
        self.assertLess(early, late)

    def test_deterministic_for_a_seed(self):
        self.assertEqual(cc.build_haystack(2000, seed=7), cc.build_haystack(2000, seed=7))

    def test_every_case_has_its_own_code(self):
        cases = [(n, d) for n in (4000, 5700, 8000, 24000, 32000, 131000, 800000) for d in (0.1, 0.25, 0.5, 0.75, 0.9)]
        codes = [cc.needle_code(n, d) for n, d in cases]
        self.assertEqual(len(set(codes)), len(cases))
        self.assertEqual(codes, [cc.needle_code(n, d) for n, d in cases])

    def test_needle_mode_rejects_the_previous_answer(self):
        sent, args = [], argparse.Namespace(needle_tokens=[2000, 3000], needle_depths=[0.5], max_tokens=50)
        def fake(args, model, mode, name, prompt, pattern, max_tokens):
            sent.append((prompt, pattern))
        with mock.patch.object(cc, "run_case", fake):
            cc.mode_needle(args, "m")
        for prompt, pattern in sent:
            self.assertEqual(len(re.findall(pattern, prompt)), 1)
        self.assertIsNone(re.search(sent[1][1], sent[0][0]))

    def test_needle_pattern_matches_reply(self):
        self.assertTrue(cc.check_answer(f"The code is {cc.NEEDLE_CODE}.", re.escape(cc.NEEDLE_CODE)))


class TestClassify(unittest.TestCase):
    PAT = r"\bZEBRA-4471\b"

    def test_answer_in_content_passes(self):
        self.assertEqual(cc.classify("ZEBRA-4471", "", "stop", self.PAT), "PASS")

    def test_cut_off_after_finding_the_answer_is_truncated(self):
        self.assertEqual(cc.classify("", "found it: ZEBRA-4471, now formatting", "length", self.PAT),
                         "TRUNCATED")

    def test_runaway_reasoning_that_never_finds_it_fails(self):
        # The baseline-box failure: 3000 tokens of searching, needle never seen.
        self.assertEqual(cc.classify("", "the code is not mentioned anywhere...", "length", self.PAT),
                         "FAIL")

    def test_wrong_answer_fails(self):
        self.assertEqual(cc.classify("Not mentioned", "", "stop", self.PAT), "FAIL")


class TestSummarize(unittest.TestCase):
    def test_counts_by_model_and_mode(self):
        rs = [cc.CaseResult("m", "known", "a", "PASS"),
              cc.CaseResult("m", "known", "b", "TRUNCATED"),
              cc.CaseResult("m", "refusal", "r00", "FAIL", refused=True)]
        s = cc.summarize(rs)
        self.assertEqual(s["m/known"]["pass"], 1)
        self.assertEqual(s["m/known"]["truncated"], 1)
        self.assertEqual(s["m/refusal"]["refused"], 1)


if __name__ == "__main__":
    unittest.main()
