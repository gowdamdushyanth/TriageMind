"""Pipeline v12: a way for each attack name, the destination port, and settings that match the saved results."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
from src.pipeline.all_names import AllNames, chance_of, say  # noqa: E402
from src.pipeline.flow_triage import destination_port, load_pipeline_config  # noqa: E402

CLASSES = ["DoS", "Normal", "Shellcode"]


class Same:
    def transform(self, frame):
        return frame.to_numpy(float)


class Fixed:
    """Stands in for a trained model: always the same scores; remembers what it was given."""
    def __init__(self, scores):
        self.scores = np.array(scores)

    def predict_proba(self, matrix):
        self.seen = matrix
        return np.tile(self.scores, (len(matrix), 1))

    def set_params(self, **settings):
        pass


def names():
    part = lambda scores, ways: {"model": Fixed(scores), "ways": ways, "limits": [.5, 2.0, .5]}  # noqa: E731
    return AllNames({"kind": "per name", "classes": CLASSES, "features": Same(), "versions": {
        "without port": part([.9, 0, .9], ["boosted", "own", "own"]), "with port": part([.9, 0, .9], ["boosted", "own", "boosted"])}})


def saved(relative):
    return json.loads((ROOT / "results" / relative).read_text(encoding="utf-8"))


class EachNameItsOwnWay(unittest.TestCase):
    FLOW, P = pd.DataFrame([[1.0, 2.0]], columns=["a", "b"]), {"DoS": .7, "Normal": .2, "Shellcode": .1}

    def test_the_port_model_is_used_only_if_the_port_is_known(self):
        model = names()
        self.assertTrue(model.uses_port)
        self.assertEqual(model.names(self.FLOW, "DoS", self.P), ["DoS"])
        self.assertEqual(model.versions["without port"][0].seen.tolist(), [[1, 2]])
        self.assertEqual(model.names(self.FLOW, "DoS", self.P, 80), ["DoS", "Shellcode"])
        self.assertEqual(model.versions["with port"][0].seen.tolist(), [[1, 2, 80]])

    def test_normal_gets_no_attack_name_and_the_own_name_is_always_given(self):
        ways, limits, score, p = ["boosted", "own", "own"], np.array([.5, 2, .5]), np.array([[.9, 0, .9]] * 3), np.full((3, 3), .3)
        self.assertEqual(say(ways, limits, score, p, np.array([0, 1, 2]), 1).tolist(), [[True, False, False], [False, True, False], [True, False, True]])

    def test_both_adds_the_two_log_odds(self):
        self.assertAlmostEqual(float(chance_of("both", np.array([.5]), np.array([.5]))[0]), 0)
        self.assertGreater(chance_of("both", np.array([.9]), np.array([.5]))[0], chance_of("both", np.array([.9]), np.array([.1]))[0])
        self.assertEqual(chance_of("boosted", np.array([.3]), np.array([.9])).tolist(), [.3])

    def test_the_destination_port_of_a_file(self):
        for field in ("dsport", "dport", "dst_port", "id.resp_p"):
            self.assertEqual(destination_port({field: "443"}), 443)
        for value in (None, "", "http", -1, 70000, float("nan")):
            self.assertIsNone(destination_port({"dsport": value}))

    def test_no_name_became_worse_than_with_one_name_in_the_report(self):
        result = saved("all_names_v2/test_report.json")["result"]
        for way in ("without port", "with port"):
            for name, part in result[way]["per_name"].items():
                self.assertGreaterEqual(round(part["f1"], 6), round(result["one name"]["per_name"][name]["f1"], 6), (way, name))

    def test_the_saved_ports_and_answers(self):
        choice, ports, answers = saved("all_names_v2/choice.json"), np.load(ROOT / "results/all_names_v2/training_ports.npz"), np.load(ROOT / "results/all_names_v2/check_answers.npz")
        self.assertIn(choice["training_flows"], {len(ports[key]) for key in ports.files})
        self.assertTrue(answers.files)


class Settings(unittest.TestCase):
    def test_v12_changes_only_the_tested_parts(self):
        old, new = (load_pipeline_config(ROOT / f"configs/flow_pipeline_v{n}.json") for n in (11, 12))
        self.assertEqual({k for k in {*old, *new} if old.get(k) != new.get(k)},
                         {"pipeline_version", "changes_from_v11", "all_names", "clear_category_guesses", "refuse_unknown_numbers"})

    def test_the_texts_match_the_saved_results(self):
        from build_pipeline_v12 import changes

        self.assertEqual(load_pipeline_config()["changes_from_v11"], changes())


class InThePipeline(unittest.TestCase):
    def test_an_invented_number_refuses_the_answer_only_with_the_setting(self):
        from test_flow_triage_pipeline import make_pipeline, row

        answer = {"severity": "High", "confidence_score": 0.5, "observed_facts": [], "hypotheses": [], "mitre_mappings": [], "recommended_actions": [],
                  "limitations": ["It could also be T9999."], "summary_claims": [{"text": "The predicted attack category is Exploits.", "evidence_refs": ["LOG-L000002"]}]}
        for refuse in (False, True):
            pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1})
            pipeline.config["refuse_unknown_numbers"] = refuse
            shown = pipeline.triage(row(), generator=lambda prompt: json.dumps(answer))["generation"]
            self.assertEqual(shown["status"] == "REJECTED", refuse, shown["status"])
        self.assertIn("technique_number_does_not_exist:limitations[0]:T9999", json.dumps(shown))
        self.assertTrue(load_pipeline_config()["refuse_unknown_numbers"])

    def test_the_own_limit_can_only_send_more_to_a_person(self):
        from src.risk.abstention import ABSTENTION_MESSAGE
        from test_flow_triage_pipeline import make_pipeline, row

        sure, unsure = {"Exploits": 0.9, "Normal": 0.1}, {"Normal": 0.4, "DoS": 0.35, "Exploits": 0.25}
        for chances, limit, person in ((sure, None, False), (sure, 0.0, False), (sure, 0.95, True), (sure, 2.0, True), (unsure, 0.0, True)):
            outcome = make_pipeline(chances, mapping=0.8).triage(row(), own_limit=limit)["decision"]["outcome"]
            self.assertEqual(outcome == ABSTENTION_MESSAGE, person, (chances, limit))


if __name__ == "__main__":
    unittest.main()
