"""The entailment check marks claims that their cited lines hardly entail. Uses made-up scores; the real model is only tried if it is on this computer."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from src.ai.entailment_check import MODEL, REVISION, EntailmentCheck  # noqa: E402
from src.pipeline.flow_triage import load_pipeline_config  # noqa: E402
from test_flow_triage_pipeline import make_pipeline, row  # noqa: E402

ANSWER = {"severity": "High", "confidence_score": 0.5, "observed_facts": [], "mitre_mappings": [], "limitations": ["synthetic"],
          "summary_claims": [{"text": "The predicted attack category is Exploits.", "evidence_refs": ["LOG-L000002"]}],
          "hypotheses": [{"text": "Data was stolen by an insider.", "uncertainty": "no payload", "evidence_refs": ["LOG-L000002", "LOG-L000001"]}],
          "recommended_actions": [{"text": "Check the logs.", "evidence_refs": ["LOG-L000002"]}]}


class EntailmentCheckTests(unittest.TestCase):
    def test_only_claims_below_the_cut_off_are_marked_and_steps_are_left_out(self):
        seen = []

        def score(pairs):
            seen.extend(pairs)
            return [0.9, 0.001]

        found = EntailmentCheck(score, 0.01).flags(ANSWER, {"LOG-L000001": "Source: flow", "LOG-L000002": "Predicted attack category: Exploits"})
        self.assertEqual(found, ["weak_support_by_entailment:hypotheses[0]"])
        self.assertEqual(seen[1], ("Predicted attack category: Exploits Source: flow", "Data was stolen by an insider."))
        self.assertEqual(len(seen), 2)

    def run_pipeline(self, check):
        pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1})
        pipeline.config["entailment_check"], pipeline.entailment_check = {"model": "none"}, check
        return pipeline.triage(row(), generator=lambda prompt: json.dumps(ANSWER))["generation"]

    def test_the_pipeline_adds_the_marks_and_keeps_the_status(self):
        shown = self.run_pipeline(EntailmentCheck(lambda pairs: [0.9, 0.0], 0.01))
        self.assertEqual(shown["status"], "REVIEW_REQUIRED")
        self.assertIn("weak_support_by_entailment:hypotheses[0]", shown["verifier"]["flags"])
        self.assertIn("semantic_entailment_not_verified", shown["verifier"]["flags"])

    def test_a_missing_model_or_an_error_never_breaks_triage(self):
        self.assertEqual(self.run_pipeline(False)["verifier"]["entailment_check"], "MODEL_NOT_ON_THIS_COMPUTER")
        broken = self.run_pipeline(EntailmentCheck(lambda pairs: 1 / 0, 0.01))
        self.assertEqual((broken["status"], broken["verifier"]["entailment_check"]), ("REVIEW_REQUIRED", "FAILED:ZeroDivisionError"))

    def test_the_settings_match_the_saved_results(self):
        settings = load_pipeline_config()["entailment_check"]
        saved, first = (json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8")) for name in ("fact_checkers_v1/choice", "nli_support_v3/cutoff"))
        self.assertEqual(settings, {"model": MODEL, "revision": REVISION, "cutoff": saved["cutoff"], "evidence": "plain sentences"})
        self.assertEqual((saved["chosen"], first["model"]), ("base_plain", MODEL))


if __name__ == "__main__":
    unittest.main()
