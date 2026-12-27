"""A guess that names the attack category of its own lines keeps no false mark, if the second reader accepts it (guide's point 39)."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.ai.support_check import names_cited_category, without_false_marks_on_guesses  # noqa: E402
from src.pipeline.flow_triage import FlowTriagePipeline  # noqa: E402

EVIDENCE = {"L1": "Predicted attack category: Fuzzers", "L2": "proto: tcp"}
ANSWER = {"summary_claims": [{"text": "This is a fuzzing attack.", "evidence_refs": ["L1"]}],
          "hypotheses": [{"text": "The flow may be a fuzzing or probing attempt.", "evidence_refs": ["L1"]}, {"text": "The flow may be a worm.", "evidence_refs": ["L1"]},
                         {"text": "The flow may be fuzzing.", "evidence_refs": ["L2"]}]}
WORDS, MODEL, READER = "category_not_in_cited_evidence", "weak_support_by_entailment", "second_reader_says_no"


class GuessRule(unittest.TestCase):
    def test_only_the_category_of_a_cited_line_counts(self):
        self.assertTrue(names_cited_category("It may be a fuzzing attempt.", "Predicted attack category: Fuzzers"))
        self.assertTrue(names_cited_category("Possible Fuzzers traffic.", "Predicted attack category: Fuzzers"))
        for text, cited in (("It may be a worm.", "Predicted attack category: Fuzzers"), ("It may be fuzzing.", "proto: tcp"), ("", ""), (None, None)):
            self.assertFalse(names_cited_category(text, cited))

    def test_clears_the_marks_of_the_good_guess_and_no_other(self):
        flags = [f"{WORDS}:hypotheses[0]", f"{MODEL}:hypotheses[0]", f"{WORDS}:hypotheses[1]", f"{WORDS}:hypotheses[2]", f"{MODEL}:summary_claims[0]"]
        self.assertEqual(without_false_marks_on_guesses(ANSWER, EVIDENCE, flags), flags[2:])

    def test_a_guess_that_the_reader_refuses_keeps_all_marks(self):
        flags = [f"{WORDS}:hypotheses[0]", f"{READER}:hypotheses[0]"]
        self.assertEqual(without_false_marks_on_guesses(ANSWER, EVIDENCE, flags), flags)

    def test_marks_that_were_not_part_of_the_test_stay(self):
        flags = [f"{kind}:hypotheses[0]" for kind in ("absolute_claim_requires_human_review", "timestamp_not_in_cited_evidence", "indicator_not_in_cited_evidence")]
        self.assertEqual(without_false_marks_on_guesses(ANSWER, EVIDENCE, flags), flags)

    def test_the_pipeline_uses_the_rule_only_after_a_second_reading(self):
        lines, flags = [{"ref": k, "text": v} for k, v in EVIDENCE.items()], [f"{MODEL}:hypotheses[0]"]
        yes = json.dumps([{"n": n, "supported": "yes"} for n in range(1, 5)])
        run = lambda config, generator: FlowTriagePipeline._second_reading(SimpleNamespace(config=config), generator, json.dumps(ANSWER), lines, flags)  # noqa: E731
        self.assertEqual(run({"clear_category_guesses": True}, lambda p: yes), {"second_reader": "DONE", "flags": []})
        self.assertEqual(run({}, lambda p: yes)["flags"], flags)  # pipeline v11
        self.assertEqual(run({"clear_category_guesses": True}, lambda p: "not readable"), {"second_reader": "ANSWER_NOT_READABLE", "flags": flags})

    def test_the_saved_result(self):
        saved = json.loads((ROOT / "results/guess_rule_v1/summary.json").read_text(encoding="utf-8"))
        second = saved["second_study_with_second_reading"]
        self.assertTrue(saved["adopted"])
        self.assertEqual((second["unsupported_marked"], second["good_marked"], second["good"]), ([14, 14], [17, 3], 186))

    def test_the_app_code_gives_the_tested_numbers(self):
        import pandas as pd

        table = pd.read_csv(ROOT / "results/second_reader_v1/per_statement.csv")
        table = table[table["set"] == "judged"]
        good = {True: 0, False: 0}
        for row in table.itertuples():
            lines = {f"L{i}": part.split(": ", 1)[1] if ": " in part else part for i, part in enumerate(str(row.cited).split(" || "))}
            marks = ([f"{MODEL}:{row.kind}[0]"] if row.present else []) + ([f"{READER}:{row.kind}[0]"] if row.reader else [])
            good[bool(row.good)] += bool(without_false_marks_on_guesses({row.kind: [{"text": row.text, "evidence_refs": list(lines)}]}, lines, marks))
        self.assertEqual(good, {True: 3, False: 14})


if __name__ == "__main__":
    unittest.main()
