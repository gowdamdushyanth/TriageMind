"""Integration tests for the flow pipeline with lightweight fakes (no model files, no network)."""

import json
import unittest

import numpy as np

from src.pipeline.flow_triage import (
    DECISION_CATEGORY_ONLY,
    DECISION_NO_ATTACK,
    DECISION_RECOMMEND,
    FlowInputError,
    FlowTriagePipeline,
    format_flow_evidence_card,
)
from src.risk.abstention import ABSTENTION_MESSAGE
from src.risk.flow_components import ALL_COMPONENT_FEATURES, FlowRiskScorer

CLASSES = ["Normal", "Reconnaissance", "Analysis", "Fuzzers", "Generic", "DoS", "Exploits", "Backdoor", "Shellcode", "Worms"]
FEATURES = ["proto", "service", "state", *ALL_COMPONENT_FEATURES]


class FakeClassifier:
    classes_ = np.asarray(CLASSES)

    def __init__(self, distribution):
        self.distribution = distribution

    def predict_proba(self, frame):
        row = np.asarray([self.distribution.get(c, 0.0) for c in CLASSES])
        return np.vstack([row] * len(frame))


class FakeRetriever:
    config = {"hybrid_alpha": 0.7, "default_method": "hybrid", "bm25_k1": 1.5, "bm25_b": 0.75, "embedding_model_revision": "x"}
    corpus_version = "test"

    def __init__(self, ids=("T1046", "T1595", "T9999")):
        self.techniques = [{"id": i, "name": f"name-{i}", "description": "d", "text": f"text {i}"} for i in ids]
        self.technique_ids = {i: None for i in ids if i != "T9999"}
        self.methods = []

    def retrieve(self, query, top_k=5, method=None):
        self.methods.append(method)
        return [{"id": t["id"], "name": t["name"], "description": "d", "tactics": [], "score": 1.0 - 0.1 * r,
                 "rank": r + 1, "retrieval_method": "hybrid", "alpha": 0.7} for r, t in enumerate(self.techniques[:top_k])]

    def verify_technique_id(self, technique_id):
        return technique_id in self.technique_ids

    def _semantic_scores(self, query):
        return np.asarray([0.9, 0.5, 0.1], dtype=np.float32)

    def _bm25_scores(self, query):
        return np.asarray([3.0, 1.0, 0.0], dtype=np.float32)


class FakeEstimator:
    def __init__(self, value, tau=0.5, retrieval_method=None):
        self.value, self.tau_map = value, tau
        self.metadata = {"status": "PROVISIONAL test"}
        if retrieval_method is not None:
            self.retrieval_method = retrieval_method

    def confidence(self, features):
        return self.value


def make_pipeline(distribution, mapping=0.9, retriever=True, mitigations=None, method=None, estimator_method=None, category_only=None):
    scorer = FlowRiskScorer({name: 10.0 for name in ALL_COMPONENT_FEATURES})
    config = {"artifacts": {}, "top_k": 3, **({"retrieval_method": method} if method else {}),
              **({"confident_category_without_technique": category_only} if category_only is not None else {})}
    return FlowTriagePipeline(
        config=config,
        classifier=FakeClassifier(distribution),
        model_metadata={"feature_columns": FEATURES, "classes": CLASSES, "abstention_threshold": 0.5,
                        "categorical_columns": ["proto", "service", "state"]},
        risk_scorer=scorer,
        retriever=FakeRetriever() if retriever else None,
        mapping_estimator=FakeEstimator(mapping, retrieval_method=estimator_method) if mapping is not None else None,
        mitigation_index=mitigations if mitigations is not None else {"T1046": [{"mitigation_id": "M1030", "name": "Network Segmentation", "description": ""}]},
    )


def row(value=1.0):
    data = {name: value for name in ALL_COMPONENT_FEATURES}
    data.update({"proto": "tcp", "service": "-", "state": "FIN"})
    return data


class TestDecisions(unittest.TestCase):
    def test_low_classifier_confidence_abstains(self):
        report = make_pipeline({"Normal": 0.4, "DoS": 0.35, "Exploits": 0.25}).triage(row())
        self.assertEqual(report["decision"]["outcome"], ABSTENTION_MESSAGE)
        self.assertIsNone(report["selected_technique"])
        self.assertEqual(report["recommendation"]["text"], ABSTENTION_MESSAGE)

    def test_confident_normal_selects_no_technique(self):
        report = make_pipeline({"Normal": 0.95, "DoS": 0.05}).triage(row())
        self.assertEqual(report["decision"]["outcome"], DECISION_NO_ATTACK)
        self.assertIsNone(report["selected_technique"])

    def test_a_flow_from_another_network_always_goes_to_a_person(self):
        for chances in ({"Normal": 0.95, "DoS": 0.05}, {"Exploits": 0.9, "Normal": 0.1}):
            report = make_pipeline(chances, mapping=0.8).triage(row(), other_network=True)
            self.assertEqual((report["decision"]["outcome"], report["selected_technique"], report["recommendation"]["actions"]), (ABSTENTION_MESSAGE, None, []))
            self.assertIn("does not look like the network", report["decision"]["reasons"][0])
            self.assertNotEqual(make_pipeline(chances, mapping=0.8).triage(row())["decision"]["outcome"], ABSTENTION_MESSAGE)

    def test_confident_attack_with_confident_mapping_recommends_verified_technique(self):
        report = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, mapping=0.8).triage(row(), flow_id="f1")
        self.assertEqual(report["decision"]["outcome"], DECISION_RECOMMEND)
        self.assertEqual(report["selected_technique"]["technique_id"], "T1046")
        self.assertEqual(report["recommendation"]["actions"][0]["mitigation_id"], "M1030")

    def test_low_mapping_confidence_abstains(self):
        report = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, mapping=0.2).triage(row())
        self.assertEqual(report["decision"]["outcome"], ABSTENTION_MESSAGE)
        self.assertTrue(any("mapping confidence" in r for r in report["decision"]["reasons"]))

    def test_missing_mapping_confidence_never_treated_as_high(self):
        report = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, mapping=None).triage(row())
        self.assertEqual(report["decision"]["outcome"], ABSTENTION_MESSAGE)
        self.assertIsNone(report["confidence"]["mapping_confidence"])

    def test_no_retriever_abstains_for_attack(self):
        report = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, retriever=False).triage(row())
        self.assertEqual(report["decision"]["outcome"], ABSTENTION_MESSAGE)
        self.assertEqual(report["evidence"]["retrieval_status"], "NOT_RUN_NO_RETRIEVER")

    def test_category_only_setting_is_off_by_default(self):
        report = make_pipeline({"Generic": 0.9, "Normal": 0.1}, mapping=0.2).triage(row())
        self.assertEqual(report["decision"]["outcome"], ABSTENTION_MESSAGE)

    def test_category_only_setting_replaces_only_technique_reviews_of_listed_categories(self):
        # Technique uncertain (low C(x), no estimator, no retriever): a listed category is reported without a technique.
        for kwargs in ({"mapping": 0.2}, {"mapping": None}, {"retriever": False}):
            report = make_pipeline({"Generic": 0.9, "Normal": 0.1}, category_only=["Generic"], **kwargs).triage(row())
            self.assertEqual(report["decision"]["outcome"], DECISION_CATEGORY_ONLY, kwargs)
            self.assertIsNone(report["selected_technique"])
            self.assertEqual(report["recommendation"]["actions"], [])
            self.assertIn("analyst approval", report["recommendation"]["text"])
        # Other categories, unsure classifier, Normal and confident mappings are unchanged.
        self.assertEqual(make_pipeline({"Exploits": 0.9, "Normal": 0.1}, mapping=0.2, category_only=["Generic"]).triage(row())
                         ["decision"]["outcome"], ABSTENTION_MESSAGE)
        self.assertEqual(make_pipeline({"Generic": 0.45, "Normal": 0.35, "DoS": 0.2}, mapping=0.2, category_only=["Generic"]).triage(row())
                         ["decision"]["outcome"], ABSTENTION_MESSAGE)
        self.assertEqual(make_pipeline({"Normal": 0.95, "DoS": 0.05}, category_only=["Generic"]).triage(row())["decision"]["outcome"],
                         DECISION_NO_ATTACK)
        self.assertEqual(make_pipeline({"Generic": 0.9, "Normal": 0.1}, mapping=0.8, category_only=["Generic"]).triage(row())
                         ["decision"]["outcome"], DECISION_RECOMMEND)

    def test_category_only_setting_refuses_normal_and_unknown_categories(self):
        for bad in (["Normal"], ["Generik"]):
            with self.assertRaises(ValueError):
                make_pipeline({"Generic": 0.9, "Normal": 0.1}, category_only=bad)

    def test_unverifiable_ids_are_rejected_not_shown(self):
        report = make_pipeline({"Exploits": 0.9, "Normal": 0.1}).triage(row())
        self.assertIn("T9999", report["rejected_technique_ids"])
        self.assertNotIn("T9999", [c["technique_id"] for c in report["mitre_candidates"]])


class TestTraceAndValidation(unittest.TestCase):
    def test_report_has_synopsis_section_34_fields_and_trace(self):
        report = make_pipeline({"Exploits": 0.9, "Normal": 0.1}).triage(row(), flow_id="abc")
        for key in ("attack_category", "severity", "supporting_features", "mitre_candidates", "selected_technique",
                    "evidence", "recommendation", "confidence", "decision"):
            self.assertIn(key, report)
        self.assertEqual(len(report["trace"]["input_sha256"]), 64)
        self.assertFalse(report["confidence"]["llm_confidence_used_for_decision"])
        self.assertTrue(report["severity"]["provisional"])
        json.dumps(report)  # serialisable

    def test_same_input_same_fingerprint(self):
        pipeline = make_pipeline({"Normal": 0.95, "DoS": 0.05})
        self.assertEqual(pipeline.triage(row())["trace"]["input_sha256"], pipeline.triage(row())["trace"]["input_sha256"])

    def test_numbers_that_arrive_as_text_give_the_same_report(self):
        pipeline = make_pipeline({"Normal": 0.95, "DoS": 0.05})
        as_text = {k: f" {v} " if isinstance(v, (int, float)) else v for k, v in row().items()}
        self.assertNotEqual(as_text, row())
        self.assertEqual(pipeline.triage(as_text)["trace"]["input_sha256"], pipeline.triage(row())["trace"]["input_sha256"])
        self.assertEqual(pipeline.triage(as_text)["severity"], pipeline.triage(row())["severity"])

    def test_invalid_inputs_rejected(self):
        pipeline = make_pipeline({"Normal": 1.0})
        bad = row()
        bad.pop("rate")
        with self.assertRaises(FlowInputError):
            pipeline.triage(bad)
        for value in ("abc", "", "-1", float("nan"), float("inf"), -1):
            r = row()
            r["sbytes"] = value
            with self.assertRaises(FlowInputError):
                pipeline.triage(r)
        r = row()
        r["proto"] = " "
        with self.assertRaises(FlowInputError):
            pipeline.triage(r)

    def test_evidence_card_can_omit_classifier_lines(self):
        with_cls = format_flow_evidence_card(row(), FEATURES, "DoS", 0.9)
        without = format_flow_evidence_card(row(), FEATURES)
        self.assertTrue(any("Predicted attack category" in line for line in with_cls))
        self.assertFalse(any("Predicted attack category" in line or "Attack probability" in line for line in without))


class TestStrangeValues(unittest.TestCase):
    def test_bytes_and_containers_are_not_numbers(self):  # float(b"1") works, so bytes once passed and crashed the scoring
        pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1})
        name = next(n for n in pipeline.feature_names if n not in pipeline.categorical)
        for value in (b"1", bytearray(b"1"), [1], {"a": 1}, None):
            with self.subTest(value=value), self.assertRaisesRegex(FlowInputError, "not numeric"):
                pipeline.triage({**row(), name: value})
        self.assertIn("decision", pipeline.triage({**row(), name: "1"}))


class TestGeneration(unittest.TestCase):
    def test_an_answer_that_breaks_the_check_is_rejected_and_the_triage_goes_on(self):
        from unittest import mock

        with mock.patch("src.pipeline.flow_triage.verify_grounded_response_v2", side_effect=OverflowError("odd number")):
            result = make_pipeline({"Exploits": 0.9, "Normal": 0.1}).triage(row(), generator=lambda prompt: "{}")
        self.assertEqual(result["generation"]["status"], "REJECTED")
        self.assertEqual(result["generation"]["verifier"]["issues"], ["verifier_error:OverflowError"])
        self.assertIsNone(result["generation"]["llm_self_reported_confidence"])
        self.assertIn("outcome", result["decision"])

    def test_synthetic_generator_output_is_verified_and_confidence_kept_separate(self):
        def generator(prompt):
            return json.dumps({
                "severity": "High", "confidence_score": 0.99,
                "summary_claims": [{"text": "Flow uses tcp.", "evidence_refs": ["LOG-L000004"]}],
                "observed_facts": [], "hypotheses": [],
                "mitre_mappings": [{"candidate_ref": "ATTACK-CAND-009", "technique_id": "T1046", "technique_name": "name-T1046",
                                    "evidence_refs": ["LOG-L000001"], "confidence": 0.9}],
                "recommended_actions": [], "limitations": ["synthetic"],
            })

        report = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, mapping=0.2).triage(row(), generator=generator)
        self.assertEqual(report["generation"]["status"], "REJECTED")  # candidate ref 009 was never retrieved
        self.assertEqual(report["decision"]["outcome"], ABSTENTION_MESSAGE)  # LLM 0.99 did not override
        self.assertFalse(report["confidence"]["llm_confidence_used_for_decision"])

    def test_missing_citations_are_added_only_when_the_settings_ask_for_it(self):
        answer = {"severity": "High", "confidence_score": 0.5, "observed_facts": [], "hypotheses": [], "mitre_mappings": [], "recommended_actions": [],
                  "limitations": ["synthetic"], "summary_claims": [{"text": "The predicted attack category is Exploits.", "evidence_refs": ["LOG-L000001"]}]}
        for complete in (False, True):
            pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, mapping=None)
            pipeline.config["complete_citations"] = complete
            shown = pipeline.triage(row(), generator=lambda prompt: json.dumps(answer))["generation"]
            claim = json.loads(shown["response_text"])["summary_claims"][0]
            self.assertEqual(claim["text"], answer["summary_claims"][0]["text"])
            self.assertEqual(claim["evidence_refs"], ["LOG-L000001", "LOG-L000002"] if complete else ["LOG-L000001"])
            self.assertEqual(shown["citations_added"], [{"field": "summary_claims", "index": 0, "added": ["LOG-L000002"]}] if complete else None)
        pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1})
        pipeline.config["complete_citations"] = True
        shown = pipeline.triage(row(), generator=lambda prompt: "no json")["generation"]
        self.assertEqual((shown["response_text"], shown["citations_added"], shown["status"]), ("no json", [], "REJECTED"))

    def test_llm_only_baseline_prompt_lets_model_name_techniques(self):
        from src.ai.prompt_builder_v2 import LLM_ONLY_PROMPT_VERSION

        prompts = []

        def generator(prompt):
            prompts.append(prompt)
            return json.dumps({
                "severity": "Medium", "confidence_score": 0.5,
                "summary_claims": [{"text": "Flow uses tcp.", "evidence_refs": ["LOG-L000004"]}],
                "observed_facts": [], "hypotheses": [],
                "mitre_mappings": [{"candidate_ref": None, "technique_id": "T1046", "technique_name": "Network Service Discovery",
                                    "evidence_refs": ["LOG-L000001"], "confidence": 0.5}],
                "recommended_actions": [], "limitations": ["synthetic"],
            })

        pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, retriever=False)
        report = pipeline.triage(row(), generator=generator, generation_mode="llm_only_baseline")
        self.assertIn('"candidate_ref": null', prompts[0])
        self.assertIn('"retrieved_attack_candidates":[]', prompts[0])
        self.assertNotIn("must cite a retrieved candidate reference", prompts[0])
        self.assertEqual(report["generation"]["prompt_version"], LLM_ONLY_PROMPT_VERSION)
        self.assertEqual(report["decision"]["outcome"], ABSTENTION_MESSAGE)  # generation never changes the decision

    def test_rag_prompt_is_unchanged_and_modes_are_checked(self):
        from src.ai.prompt_builder_v2 import PROMPT_VERSION, SYSTEM_INSTRUCTIONS, build_grounded_prompt_v2

        prompts = []
        report = make_pipeline({"Exploits": 0.9, "Normal": 0.1}).triage(row(), generator=lambda p: prompts.append(p) or "{}")
        self.assertTrue(prompts[0].startswith(SYSTEM_INSTRUCTIONS + "\n\nUNTRUSTED_INPUT_JSON_BEGIN\n"))
        self.assertEqual(report["generation"]["prompt_version"], PROMPT_VERSION)
        with self.assertRaises(ValueError):  # the baseline must not see retrieved candidates
            make_pipeline({"Exploits": 0.9, "Normal": 0.1}).triage(row(), generation_mode="llm_only_baseline")
        with self.assertRaises(ValueError):
            make_pipeline({"Exploits": 0.9, "Normal": 0.1}).triage(row(), generation_mode="other")
        with self.assertRaises(ValueError):
            build_grounded_prompt_v2(title="t", category="c", log_source="s", logs="a: 1",
                                     retrieved_techniques=[{"id": "T1046", "name": "n", "description": "d"}],
                                     allow_unretrieved_mappings=True)

    def test_more_suggestions_are_for_the_analyst_only(self):
        sent, ids = {}, tuple(f"T1{i:03d}" for i in range(12))
        reports = []
        for more in (0, 5):
            pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, mapping=None)
            pipeline.retriever = FakeRetriever(ids)
            pipeline.more_candidates = more
            reports.append(pipeline.triage(row(), generator=lambda p, m=more: sent.__setitem__(m, p) or "{}"))
        self.assertEqual([c["rank"] for c in reports[1]["more_candidates"]], [4, 5, 6, 7, 8])
        self.assertEqual(reports[0]["more_candidates"], [])
        self.assertEqual(sent[0], sent[5])  # the language model gets the same prompt
        for part in ("mitre_candidates", "decision", "selected_technique"):
            self.assertEqual(reports[0][part], reports[1][part])

    def test_strict_evidence_rules_are_optional_and_reach_both_conditions(self):
        from src.ai import prompt_builder_v2 as prompts

        for mode, version in (("rag", prompts.STRICT_PROMPT_VERSION), ("llm_only_baseline", prompts.STRICT_LLM_ONLY_PROMPT_VERSION)):
            sent = {}
            for strict in (False, True):
                pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, **({} if mode == "rag" else {"retriever": False}))
                report = pipeline.triage(row(), generator=lambda p, s=strict: sent.__setitem__(s, p) or "{}", generation_mode=mode,
                                         strict_evidence=strict)
            self.assertEqual(report["generation"]["prompt_version"], version)
            self.assertNotIn("Strict evidence rules", sent[False])
            self.assertEqual(sent[True].replace(prompts.STRICT_EVIDENCE_RULES, ""), sent[False])  # the rules are the only difference

    def test_generator_failure_does_not_break_triage(self):
        def broken(prompt):
            raise RuntimeError("offline")

        report = make_pipeline({"Normal": 0.95, "DoS": 0.05}).triage(row(), generator=broken)
        self.assertTrue(report["generation"]["status"].startswith("GENERATION_FAILED"))
        self.assertEqual(report["generation"]["error_detail"], "RuntimeError: offline")

    def test_failure_detail_never_contains_credentials(self):
        def leaky(prompt):
            raise RuntimeError("429 RESOURCE_EXHAUSTED url=https://x/v1?key=AIzaSyA1234567890abcdefXYZ\nAuthorization: Bearer abc.def")

        detail = make_pipeline({"Normal": 0.95, "DoS": 0.05}).triage(row(), generator=leaky)["generation"]["error_detail"]
        self.assertIn("429 RESOURCE_EXHAUSTED", detail)
        self.assertNotIn("AIza", detail)
        self.assertNotIn("abc.def", detail)
        self.assertNotIn("\n", detail)


class TestRankingMethod(unittest.TestCase):
    def test_semantic_config_ranks_semantically_with_a_matching_estimator(self):
        pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1}, mapping=0.8, method="semantic", estimator_method="semantic")
        report = pipeline.triage(row())
        self.assertEqual(pipeline.retriever.methods, ["semantic"])
        self.assertEqual(report["trace"]["retrieval_config"]["method"], "semantic")
        self.assertEqual(report["selected_technique"]["technique_id"], "T1046")

    def test_without_a_configured_method_the_retriever_default_is_used(self):
        pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1})
        pipeline.triage(row())
        self.assertEqual(pipeline.retriever.methods, ["hybrid"])

    def test_estimator_for_another_ranking_is_refused(self):
        with self.assertRaisesRegex(ValueError, "describes hybrid rankings"):
            make_pipeline({"Exploits": 0.9}, method="semantic", estimator_method="hybrid")

    def test_default_config_is_semantic_with_the_flow_estimator(self):
        from src.pipeline.flow_triage import load_pipeline_config

        config = load_pipeline_config()
        self.assertEqual(config["pipeline_version"], "flow_triage_v10")
        self.assertEqual(config["retrieval_method"], "semantic")
        self.assertEqual(config["mapping_confidence_dir"], "models/flow_mapping_confidence_v3")
        self.assertEqual(make_pipeline({"Normal": 1.0}).pipeline_version, "flow_triage_v10")


class TestRealArtifacts(unittest.TestCase):
    """Uses saved artifacts when present; skipped on a fresh clone (models/ is git-ignored)."""

    def test_calibrated_model_metadata_and_real_rows(self):
        from pathlib import Path

        import pandas as pd

        root = Path(__file__).resolve().parents[1]
        meta_path = root / "models/unsw_nb15_multiclass_calibrated_v1/metadata.json"
        test_csv = root / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
        if not meta_path.exists() or not test_csv.exists() or not (root / "models/flow_severity_v5").exists():
            self.skipTest("calibrated model or UNSW test file not available")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertTrue(meta["reproduction_check_vs_v2"]["reproduced_within_tolerance"])
        self.assertAlmostEqual(meta["abstention_threshold"], 0.5043157884032621, places=12)
        pipeline = FlowTriagePipeline(retriever=None, mapping_estimator=None, mitigation_index={})
        rows = pd.read_csv(test_csv, nrows=20)
        for _, record in rows.iterrows():
            report = pipeline.triage(record.drop(["id", "label", "attack_cat"]).to_dict())
            probs = [item["probability"] for item in report["attack_category"]["top3"]]
            self.assertTrue(0.0 <= report["severity"]["risk_score"] <= 1.0)
            self.assertEqual(probs, sorted(probs, reverse=True))
            self.assertIn(report["decision"]["outcome"], {ABSTENTION_MESSAGE, DECISION_NO_ATTACK})
            self.assertEqual(set(report["severity"]["level_probabilities"]), {"Low", "Medium", "High"})


if __name__ == "__main__":
    unittest.main()
