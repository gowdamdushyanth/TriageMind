"""The second reader asks Gemini again about every statement, with the cited lines only. Uses made-up answers; no request is sent."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.ai import second_reader as reader  # noqa: E402
from src.pipeline.flow_triage import FlowTriagePipeline  # noqa: E402

EVIDENCE = {"LOG-L000001": "proto: tcp", "LOG-L000002": "dpkts: 0"}
ANSWER = {"summary_claims": [{"text": "The flow uses TCP.", "evidence_refs": ["LOG-L000001"]}],
          "observed_facts": [{"text": "The destination sent 9 packets.", "evidence_refs": ["LOG-L000002"]}, {"text": "No line is cited.", "evidence_refs": []}],
          "hypotheses": [{"text": "The host may be down.", "evidence_refs": ["LOG-L000002"]}],
          "recommended_actions": [{"text": "Look at the host.", "evidence_refs": ["LOG-L000002"]}]}


def said(*words):
    return json.dumps([{"n": n, "supported": w, "why": "x"} for n, w in enumerate(words, 1)])


class SecondReader(unittest.TestCase):
    def test_marks_only_what_the_reader_refuses(self):
        seen = []
        state, flags = reader.second_reading(lambda p: seen.append(p) or said("yes", "no", "yes"), ANSWER, EVIDENCE)
        self.assertEqual((state, flags), ("DONE", ["second_reader_says_no:observed_facts[0]"]))
        self.assertEqual(len(seen), 1)
        for text in ("The flow uses TCP.", "The destination sent 9 packets.", "The host may be down."):
            self.assertIn(f"Statement: {text}", seen[0])
        self.assertNotIn("Look at the host.", seen[0])  # recommended steps were not part of the test
        self.assertNotIn("No line is cited.", seen[0])

    def test_an_answer_that_cannot_be_read_is_asked_once_more_and_never_guessed(self):
        answers = iter(["sorry", said("yes", "yes", "no")])
        self.assertEqual(reader.second_reading(lambda p: next(answers), ANSWER, EVIDENCE), ("DONE", ["second_reader_says_no:hypotheses[0]"]))
        calls = []
        self.assertEqual(reader.second_reading(lambda p: calls.append(p) or said("yes"), ANSWER, EVIDENCE), ("ANSWER_NOT_READABLE", []))
        self.assertEqual(len(calls), reader.TRIES)
        for broken in ("", None, "[]", '[{"n": 1}]', said("maybe"), "[1, 2"):
            self.assertIsNone(reader.read_answer(broken, 1))
        self.assertEqual(reader.read_answer("```json\n" + said("Yes ", "NO") + "\n```", 2), ["yes", "no"])

    def test_long_answers_are_read_in_parts(self):
        many = {"observed_facts": [{"text": f"Fact {i}.", "evidence_refs": ["LOG-L000001"]} for i in range(20)]}
        sizes = []

        def answer(prompt):
            sizes.append(prompt.count("Statement: "))
            return said(*["no" if "Fact 17." in prompt and n == 2 else "yes" for n in range(sizes[-1])])

        state, flags = reader.second_reading(answer, many, EVIDENCE)
        self.assertEqual((sizes, state, flags), ([15, 5], "DONE", ["second_reader_says_no:observed_facts[17]"]))

    def test_nothing_to_read_sends_no_request(self):
        self.assertEqual(reader.second_reading(lambda p: self.fail("a request was made"), {}, EVIDENCE), ("DONE", []))

    def test_the_prompt_is_the_one_that_was_tested(self):
        saved = json.loads((ROOT / "results/second_reader_v1/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["prompt"], reader.PROMPT)
        self.assertEqual(saved["adopted"], "either")

    def test_the_same_request_as_in_the_test(self):
        import pandas as pd
        import second_reader_v1 as study

        table = pd.read_csv(ROOT / "results/second_reader_v1/planted.csv").head(15)
        self.assertEqual(study.prompt(table), reader.build_prompt([(study.lines_of(r.cited), str(r.text)) for r in table.itertuples()]))

    def test_the_pipeline_adds_the_marks_and_survives_a_failure(self):
        lines, text = [{"ref": k, "text": v} for k, v in EVIDENCE.items()], json.dumps(ANSWER)
        run = lambda generator: FlowTriagePipeline._second_reading(SimpleNamespace(config={}), generator, text, lines, ["earlier"])  # noqa: E731
        self.assertEqual(run(lambda p: said("no", "yes", "yes")), {"second_reader": "DONE", "flags": ["earlier", "second_reader_says_no:summary_claims[0]"]})

        def broken(prompt):
            raise TimeoutError("busy")

        self.assertEqual(run(broken), {"second_reader": "FAILED:TimeoutError"})


if __name__ == "__main__":
    unittest.main()
