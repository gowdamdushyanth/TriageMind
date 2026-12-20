"""SYNTHETIC generations only: these tests exercise code paths, they are not grounding results."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.evaluation.grounding_metrics import (
    blinded_claim_forms, claim_rows, classifier_gates_passed, fabricated_id_rate, framework_generation_ids,
    generation_id, grounding_study, human_grounding_rates, load_leave_one_out_decisions, passes_verifier,
)
from src.pipeline.flow_triage import FlowTriagePipeline


def record(mappings, actions=()):
    return {
        "flow_id": "f1", "trace": {"input_sha256": "a" * 64},
        "mitre_candidates": [{"technique_id": "T1046"}, {"technique_id": "T1595"}],
        "generation": {"response_text": json.dumps({
            "summary_claims": [{"text": "claim", "evidence_refs": ["LOG-L000001"]}],
            "observed_facts": [], "hypotheses": [],
            "mitre_mappings": [{"technique_id": t} for t in mappings],
            "recommended_actions": [{"text": a, "evidence_refs": ["LOG-L000001"]} for a in actions],
        })},
    }


class TestGroundingMetrics(unittest.TestCase):
    def test_fabricated_id_rate(self):
        out = fabricated_id_rate([record(["T1046", "T9999", "T1059"])], corpus_ids={"T1046", "T1595", "T1059"})
        self.assertEqual(out["generated_ids"], 3)
        self.assertEqual(out["not_in_corpus"], 1)
        self.assertEqual(out["not_in_retrieved_candidates"], 2)
        self.assertAlmostEqual(out["fabricated_id_rate_percent"], 200 / 3)

    def test_llm_only_baseline_checks_corpus_only(self):
        rec = record(["T1046", "T9999", "T1059"])
        rec["mitre_candidates"] = []  # the LLM-only baseline receives no candidates
        out = fabricated_id_rate([rec], corpus_ids={"T1046", "T1059"}, retrieval_applies=False)
        self.assertEqual(out["generated_ids"], 3)
        self.assertEqual(out["not_in_corpus"], 1)
        self.assertIsNone(out["not_in_retrieved_candidates"])
        self.assertFalse(out["retrieval_check_applied"])
        self.assertAlmostEqual(out["fabricated_id_rate_percent"], 100 / 3)

    def test_no_generations_gives_none(self):
        self.assertIsNone(fabricated_id_rate([{"generation": None}], set())["fabricated_id_rate_percent"])

    def test_claim_rows_are_blank_and_rates_refuse_blank(self):
        rows = claim_rows([record([], actions=["isolate host"])], "RAG")
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["supported_by_cited_evidence"] == "" for r in rows))
        self.assertEqual(human_grounding_rates(rows)["status"], "AWAITING_HUMAN_ANNOTATION")

    def test_rates_on_completed_synthetic_rows(self):
        rows = claim_rows([record([], actions=["isolate host"])], "RAG")
        rows[0].update(reviewer_id="r", supported_by_cited_evidence="yes")
        rows[1].update(reviewer_id="r", recommendation_supported="no")
        out = human_grounding_rates(rows)
        self.assertEqual(out["grounded_claim_rate_percent"], 100.0)
        self.assertEqual(out["unsupported_action_rate_percent"], 100.0)


class TestFencedAndBlindedGrounding(unittest.TestCase):
    def test_fenced_json_reply_is_not_dropped(self):
        rec = record(["T1046"])
        rec["generation"]["response_text"] = "```json\n" + rec["generation"]["response_text"] + "\n```"
        self.assertEqual(fabricated_id_rate([rec], {"T1046"})["generated_ids"], 1)
        self.assertEqual(len(claim_rows([rec], "rag")), 1)

    def _forms(self):
        rows = {"rag": claim_rows([record([], actions=["isolate host"])], "rag"),
                "llm_only": claim_rows([record([], actions=["block port"])], "llm_only")}
        evidence = {"f1": {"LOG-L000001": "sbytes: 100"}}
        return blinded_claim_forms(rows, evidence)

    def test_blinded_forms_hide_condition_and_are_blank(self):
        reviewer, key = self._forms()
        self.assertEqual(len(reviewer), 4)
        self.assertNotIn("condition", reviewer[0])
        self.assertTrue(all(r["supported_by_cited_evidence"] == "" and r["reviewer_id"] == "" for r in reviewer))
        self.assertIn("LOG-L000001: sbytes: 100", reviewer[0]["cited_evidence_text"])
        self.assertEqual({k["condition"] for k in key}, {"rag", "llm_only"})
        self.assertEqual(self._forms()[0], reviewer)  # deterministic shuffle

    def test_study_refuses_blank_then_requires_adjudication(self):
        reviewer, key = self._forms()
        self.assertEqual(grounding_study(reviewer, reviewer, key)["status"], "AWAITING_HUMAN_ANNOTATION")

        def filled(answer_for):
            out = []
            for r in reviewer:
                r = dict(r, reviewer_id="x")
                col = "recommendation_supported" if r["claim_type"] == "recommendation" else "supported_by_cited_evidence"
                r[col] = answer_for(r)
                out.append(r)
            return out

        one = filled(lambda r: "yes")
        two = filled(lambda r: "no" if r["item_id"] == reviewer[0]["item_id"] else "yes")
        partial = grounding_study(one, two, key)
        self.assertEqual(partial["rates"]["status"], "AWAITING_ADJUDICATION")
        done = grounding_study(one, two, key, [{"item_id": reviewer[0]["item_id"], "final_judgement": "yes"}])
        self.assertEqual(done["status"], "COMPUTED")
        for condition in ("rag", "llm_only"):
            self.assertEqual(done["rates"][condition]["grounded_claim_rate_percent"], 100.0)
            self.assertEqual(done["rates"][condition]["unsupported_action_rate_percent"], 0.0)

    def test_evidence_is_looked_up_per_condition(self):
        # An LLM-only claim citing a candidate reference that only the RAG prompt supplied must not be shown
        # the RAG candidate's text as if it were the evidence of that claim.
        rag = record([])
        llm = record([])
        llm["generation"]["response_text"] = json.dumps({"summary_claims": [
            {"text": "claim", "evidence_refs": ["LOG-L000001", "ATTACK-CAND-001"]}]})
        rows = {"rag": claim_rows([rag], "rag"), "llm_only": claim_rows([llm], "llm_only")}
        evidence = {("f1", "rag"): {"LOG-L000001": "sbytes: 100", "ATTACK-CAND-001": "T1046 Network Service Discovery"},
                    ("f1", "llm_only"): {"LOG-L000001": "sbytes: 100"}}
        reviewer, key = blinded_claim_forms(rows, evidence)
        condition = {k["item_id"]: k["condition"] for k in key}
        llm_row = next(r for r in reviewer if condition[r["item_id"]] == "llm_only")
        self.assertIn("ATTACK-CAND-001: [not in evidence card]", llm_row["cited_evidence_text"])
        self.assertIn("LOG-L000001: sbytes: 100", llm_row["cited_evidence_text"])

    def test_subsets_select_items_of_listed_generations(self):
        first, second = record([], actions=["isolate host"]), record([])
        second["trace"] = {"input_sha256": "b" * 64}
        rows = {"rag": claim_rows([first, second], "rag")}
        reviewer, key = blinded_claim_forms(rows, {})
        answers = {k["item_id"]: ("no" if k["generation_id"].startswith("b") else "yes") for k in key}
        filled = []
        for r in reviewer:
            column = "recommendation_supported" if r["claim_type"] == "recommendation" else "supported_by_cited_evidence"
            filled.append(dict(r, reviewer_id="x", **{column: answers[r["item_id"]]}))
        only_first = {generation_id(first, "rag")}
        done = grounding_study(filled, [dict(r, reviewer_id="y") for r in filled], key, subsets={"rag_verifier": only_first})
        self.assertEqual(done["rates"]["rag"]["claims"], 2)
        self.assertEqual(done["rates"]["rag"]["grounded_claim_rate_percent"], 50.0)
        self.assertEqual(done["rates"]["rag_verifier"]["claims"], 1)
        self.assertEqual(done["rates"]["rag_verifier"]["grounded_claim_rate_percent"], 100.0)
        self.assertEqual(done["rates"]["rag_verifier"]["recommendations"], 1)
        with self.assertRaises(ValueError):
            grounding_study(filled, filled, key, subsets={"rag": only_first})


class TestFrameworkConditions(unittest.TestCase):
    """The four synopsis Figure 6 conditions derived from RAG records (synthetic records)."""

    @staticmethod
    def decide(confidence, candidates, mapping, predicted="Exploits"):
        # The pipeline's own decision function, so a change in its wording breaks these tests.
        stub = SimpleNamespace(tau_classifier=0.5, mapping_estimator=SimpleNamespace(tau_map=0.47))
        outcome, reasons, _ = FlowTriagePipeline._decide(stub, predicted, confidence, candidates, mapping)
        return {"outcome": outcome, "reasons": reasons}

    def rag(self, flow, status, decision, top1="T1190", sha="a"):
        return {"flow_id": flow, "trace": {"input_sha256": sha * 64}, "decision": decision,
                "mitre_candidates": [{"technique_id": top1}], "generation": {"status": status}}

    def test_gates(self):
        candidates = [{"id": "T1190", "name": "Exploit Public-Facing Application"}]
        self.assertTrue(classifier_gates_passed({"decision": self.decide(0.6, candidates, 0.9)}))  # Recommendation
        self.assertTrue(classifier_gates_passed({"decision": self.decide(0.6, candidates, 0.3)}))  # mapping gate only
        self.assertFalse(classifier_gates_passed({"decision": self.decide(0.4, candidates, 0.9)}))  # classifier gate
        self.assertFalse(classifier_gates_passed({"decision": self.decide(0.9, candidates, 0.9, "Normal")}))
        self.assertFalse(classifier_gates_passed({"decision": self.decide(0.6, [], None)}))  # no candidate
        self.assertFalse(classifier_gates_passed({"decision": self.decide(0.6, candidates, None)}))  # no C(x)

    def test_leave_one_out_and_as_deployed_subsets(self):
        candidates = [{"id": "T1190", "name": "Exploit Public-Facing Application"}]
        records = [
            self.rag("A", "REVIEW_REQUIRED", self.decide(0.6, candidates, 0.9), sha="a"),  # recommended in-sample
            self.rag("B", "REVIEW_REQUIRED", self.decide(0.6, candidates, 0.3), sha="b"),  # in-sample abstains
            self.rag("C", "REJECTED", self.decide(0.6, candidates, 0.9), sha="c"),         # verifier rejects
            self.rag("D", "REVIEW_REQUIRED", self.decide(0.4, candidates, 0.9), sha="d"),  # classifier abstains
            self.rag("E", "REVIEW_REQUIRED", self.decide(0.6, candidates, 0.9), top1="T1046", sha="e"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "loo.csv"
            path.write_text("case_id,top1,loo_accepted\nA,T1190,False\nB,T1190,True\nC,T1190,True\nD,T1190,True\n"
                            "E,T1190,True\n", encoding="utf-8")
            accepted, problems = load_leave_one_out_decisions(path, records)
        self.assertEqual(accepted, {"A": False, "B": True, "C": True, "D": True})
        self.assertEqual(len(problems), 1)  # E: the file describes another top-1 technique
        ids = framework_generation_ids(records, accepted)
        gid = {r["flow_id"]: generation_id(r, "rag") for r in records}
        self.assertEqual(ids["rag_verifier"], [gid["A"], gid["B"], gid["D"], gid["E"]])
        self.assertEqual(ids["complete_framework"], [gid["B"]])
        self.assertEqual(ids["complete_framework_as_deployed"], [gid["A"], gid["E"]])
        self.assertIsNone(framework_generation_ids(records, None)["complete_framework"])
        self.assertTrue(passes_verifier(records[0]))
        self.assertFalse(passes_verifier(records[2]))


if __name__ == "__main__":
    unittest.main()
