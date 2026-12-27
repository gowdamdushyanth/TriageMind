"""Pipelines v4 and v5: the blended classifier, the severity model learned from ratings, and the wider example search (small invented data)."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

import scripts.balance_categories_v1 as balance
import scripts.fit_flow_mapping_confidence_v2 as mapping
import scripts.select_severity_model_v4 as severity
from scripts.evaluate_example_search_splunk_v1 import splunk_questions
from src.pipeline.flow_triage import STUDY_CONFIG, load_pipeline_config, set_forest_threads
from src.retrieval.attack_examples import ExampleIndex, sigma_question, sigma_questions, strings
from src.retrieval.ranking import example_search_sum
from src.risk.flow_components import load_flow_risk_config
from src.risk.severity_model import LEVELS, LearnedSeverity, build_row, field_names
from src.triage.flow_classifier import BlendedFlowClassifier, FlowFeatures, share_factors, sharpen
from tests.test_flow_triage_pipeline import CLASSES, FEATURES, make_pipeline, row

ROOT = Path(__file__).resolve().parents[1]
RULE = {"id": "1", "title": "Port scan T1046", "author": "A. Person", "tags": ["attack.discovery", "attack.t1046", "attack.t9999"],
        "detection": {"selection": {"Image|endswith": "\\nmap.exe", "EventID": 1}, "filter_main": {"Image": "good.exe"}, "condition": "selection and not filter_main"}}


def saved(name):
    path = ROOT / "results" / name / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def flows(count=80, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({c: rng.integers(0, 50, count) for c in ("spkts", "dpkts", "sbytes", "dbytes", "sttl", "dttl", "stcpb", "dtcpb")})
    frame["proto"], frame["service"], frame["state"] = np.where(frame["spkts"] > 25, "tcp", "udp"), "-", "FIN"
    return frame


class TestBlendedClassifier(unittest.TestCase):
    def setUp(self):
        self.frame = flows()
        y = (self.frame["spkts"] > 25).astype(int).to_numpy()
        self.features = FlowFeatures().fit(self.frame)
        matrix = self.features.transform(self.frame)
        self.members = {n: RandomForestClassifier(5, random_state=i).fit(matrix, y) for i, n in enumerate("ab")}

    def test_average_and_calibration(self):
        model = BlendedFlowClassifier(self.features, self.members, ["Exploits", "Normal"], 1.3)
        p = model.predict_proba(self.frame)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        raw = np.mean([m.predict_proba(self.features.transform(self.frame)) for m in self.members.values()], axis=0)
        np.testing.assert_allclose(p, sharpen(raw, 1.3))
        self.assertEqual(p.argmax(axis=1).tolist(), raw.argmax(axis=1).tolist())
        self.assertEqual(model.predict(self.frame).tolist(), [["Exploits", "Normal"][i] for i in raw.argmax(axis=1)])

    def test_more_expected_normal_traffic_raises_only_normal(self):
        trained = np.array([0.5, 0.2, 0.3])
        factors = share_factors(trained, 2, 0.5)
        np.testing.assert_allclose(trained * factors, [0.5 / 0.7 * 0.5, 0.2 / 0.7 * 0.5, 0.5])
        plain = BlendedFlowClassifier(self.features, self.members, ["Exploits", "Normal"])
        shifted = BlendedFlowClassifier(self.features, self.members, ["Exploits", "Normal"], factors=share_factors(np.array([0.5, 0.5]), 1, 0.7))
        self.assertTrue((shifted.predict_proba(self.frame)[:, 1] >= plain.predict_proba(self.frame)[:, 1]).all())

    def test_random_tcp_numbers_are_ignored_and_unknown_text_is_accepted(self):
        model = BlendedFlowClassifier(self.features, self.members, ["Exploits", "Normal"])
        other = self.frame.assign(stcpb=7, dtcpb=9)
        np.testing.assert_array_equal(model.predict_proba(self.frame), model.predict_proba(other))
        self.assertEqual(model.predict_proba(self.frame.head(2).assign(proto="new", service="new")).shape, (2, 2))

    def test_threads_do_not_change_the_answer(self):
        model = BlendedFlowClassifier(self.features, self.members, ["Exploits", "Normal"])
        before = model.predict_proba(self.frame)
        self.assertEqual(set_forest_threads(model, 1), 2)
        self.assertTrue(all(m.n_jobs == 1 for m in self.members.values()))
        np.testing.assert_array_equal(before, model.predict_proba(self.frame))


class TestLearnedSeverity(unittest.TestCase):
    def setUp(self):
        self.names = field_names([*FEATURES, "stcpb"], CLASSES)
        rng = np.random.default_rng(3)
        self.x = rng.random((90, len(self.names)))
        self.y = (self.x[:, 0] * 3).astype(int)
        self.forests = [RandomForestClassifier(20, random_state=0).fit(self.x, self.y),
                        ExtraTreesClassifier(20, random_state=0, min_samples_leaf=2, class_weight="balanced").fit(self.x, self.y)]
        self.model = LearnedSeverity(self.forests, self.names)

    def test_fields(self):
        self.assertFalse({"proto", "service", "state", "stcpb"} & set(self.names))
        values = build_row({**row(3.0), "sbytes": -1}, {c: 0.1 for c in CLASSES}, {p: 0.5 for p in ("P_A", "C_A", "E_X", "I_P", "T_I")}, self.names)
        self.assertEqual((values[self.names.index("P_A")], values[self.names.index("P(Normal)")], values[self.names.index("sbytes")]), (0.5, 0.1, 0.0))
        self.assertAlmostEqual(values[self.names.index("rate")], np.log1p(3.0))

    def test_answer_equals_the_forests_and_the_reasons_add_up(self):
        expected = np.mean([f.predict_proba(self.x) for f in self.forests], axis=0)
        for i in range(0, 90, 9):
            chances, moves = self.model.explain(self.x[i])
            np.testing.assert_allclose(list(chances.values()), expected[i], atol=1e-12)
            np.testing.assert_allclose(self.model.start + sum(moves.values()), expected[i], atol=1e-12)

    def test_critical_needs_a_high_level_and_a_high_score(self):
        parts = {p: 0.99 for p in ("P_A", "C_A", "E_X", "I_P", "T_I")}
        ask = lambda score: self.model.assess(row(1.0), {c: 0.1 for c in CLASSES}, parts, score, 0.75)  # noqa: E731
        self.assertEqual((ask(0.5)["severity"], ask(0.8)["severity"]), ("High", "Critical"))
        parts["P_A"] = 0.01
        self.assertEqual(ask(0.8)["severity"], "Low")
        self.assertEqual(set(ask(0.8)["level_probabilities"]), set(LEVELS))
        self.assertTrue(all(r["moved"] > 0 for r in ask(0.8)["level_reasons"]))

    def test_report_shows_the_learned_level_next_to_the_formula(self):
        pipeline = make_pipeline({"Exploits": 0.9, "Normal": 0.1})
        self.assertNotIn("formula_severity", pipeline.triage(row())["severity"])
        names = field_names(FEATURES, CLASSES)
        x = np.random.default_rng(0).random((60, len(names)))
        pipeline.severity_model = LearnedSeverity([RandomForestClassifier(5, random_state=0).fit(x, np.arange(60) % 3)], names)
        shown = pipeline.triage(row())["severity"]
        self.assertEqual(shown["formula_severity"], pipeline.risk_scorer.assess(row(), {**{c: 0.0 for c in CLASSES}, "Exploits": 0.9, "Normal": 0.1}).severity)
        self.assertAlmostEqual(sum(shown["level_probabilities"].values()), 1, places=5)
        json.dumps(shown)


class TestSettings(unittest.TestCase):
    def test_v10_is_the_default_and_the_study_keeps_v3(self):
        config = load_pipeline_config()
        self.assertEqual(config["pipeline_version"], "flow_triage_v10")
        self.assertEqual(config["artifacts"]["calibrated_classifier"], "models/unsw_nb15_blend_v3/classifier.joblib")
        self.assertEqual(load_pipeline_config(STUDY_CONFIG)["pipeline_version"], "flow_triage_v3")

    def test_the_formula_is_unchanged_and_the_texts_match_the_result(self):
        old, new = (load_flow_risk_config(ROOT / f"configs/flow_risk_v{n}.json") for n in (3, 5))
        for key in ("weights", "severity_thresholds", "t_i_features", "extra_bounds_training_only", "category_criticality"):
            self.assertEqual(old[key], new[key])
        scores = saved("severity_model_v5")["cross_validated"]["chosen_inside"]
        text = new["severity_level"]["validation_status"]
        self.assertIn(f"accuracy {scores['accuracy']['mean']:.2f}", text)
        self.assertIn(f"macro-F1 {scores['macro_f1']['mean']:.2f}", text)
        self.assertIn(f"caught {scores['serious_caught']['mean']:.0%}", text)


class TestWiderExampleSearch(unittest.TestCase):
    def test_question_holds_the_attack_text_only(self):
        question = sigma_question(RULE, "text", {"T1046"})
        self.assertEqual(question["techniques"], ["T1046"])
        self.assertEqual(question["form"], "Port scan\n\\nmap.exe")  # no technique ID, no filter, no number
        self.assertEqual(question["author"], "A. Person")

    def test_rules_without_a_known_technique_or_from_atomic_tests_are_left_out(self):
        self.assertIsNone(sigma_question(RULE, "text", {"T1"}))
        self.assertIsNone(sigma_question(RULE, "see Atomic Red Team", {"T1046"}))

    def test_strings_reads_nested_lists(self):
        self.assertEqual(strings([{"a": ["x", {"b": " y "}]}, 3, ""]), ["x", "y"])

    def test_one_example_can_belong_to_two_techniques(self):
        index = ExampleIndex(["nmap scan", "other"], [[0, 2], [1]], np.eye(2, dtype=np.float32), 3)
        meaning, words, _, _ = index.search("nmap", np.array([1, 0], dtype=np.float32))
        self.assertEqual(meaning.tolist(), [1, 0, 1])
        self.assertEqual([bool(w) for w in words], [True, False, True])
        self.assertEqual((index.examples_of(2).tolist(), index.examples_of(1).tolist()), ([0], [1]))

    def test_simple_sum(self):
        best, second, none = np.array([.9, .5, .1]), np.array([.2, .8, .1]), np.zeros(3)
        self.assertEqual(int(np.argmax(example_search_sum(second, none, best, none, 0.5, 0.9))), 0)
        self.assertEqual(int(np.argmax(example_search_sum(second, none, best, none, 0.5, 0.0))), 1)

    def test_both_rule_collections_are_read(self):
        import yaml

        splunk = {"id": "s1", "name": "Detect Port Scan", "mitre_attack_id": ["T1046"], "search": 'where process="nmap.exe -sS" AND time="%H:%M"'}
        with tempfile.TemporaryDirectory() as folder:
            for name, files in (("sigma", {"x/rules/a.yml": RULE, "x/other/b.yml": RULE}),
                                ("splunk", {"x/detections/endpoint/a.yml": splunk, "x/detections/deprecated/b.yml": splunk,
                                            "x/detections/endpoint/c.yml": {**splunk, "description": "from Sigma"}})):
                with zipfile.ZipFile(Path(folder) / f"{name}.zip", "w") as archive:
                    for path, rule in files.items():
                        archive.writestr(path, yaml.safe_dump(rule))
            self.assertEqual([q["id"] for q in sigma_questions(Path(folder) / "sigma.zip", {"T1046"})], ["1"])
            questions, left_out = splunk_questions(Path(folder) / "splunk.zip", {"T1046"})
        self.assertEqual([(q["title"], q["log"]) for q in questions], [("Port Scan", "nmap.exe -sS")])
        self.assertEqual(left_out["mentions Sigma or Atomic Red Team"], 1)


class TestRebuildOnAnotherComputer(unittest.TestCase):
    """models/ and data/ are not in git, so the saved results must be enough to build the app's models again."""

    def test_the_rated_alerts_are_saved_with_the_results(self):
        with mock.patch.object(severity.cv, "KEY", ROOT / "no such file"):
            table = severity.labels()
        self.assertEqual((len(table), table["flow"].nunique()), (450, 450))
        for held_out in sorted((ROOT / "results").glob("severity_model_v*/held_out_levels.csv")):
            held_out = pd.read_csv(held_out).set_index("case_id")["label"]
            self.assertEqual(table["label"].to_dict(), held_out.to_dict())

    def test_mapping_confidence_is_the_same_again(self):
        before = saved("flow_mapping_confidence_v3")["mapping_confidence"]
        _, now, _ = mapping.fit_confidence(pd.read_csv(ROOT / "results/flow_mapping_confidence_v3/per_flow.csv"), before["corpus_version"])
        self.assertAlmostEqual(now["tau_map"], before["tau_map"], places=6)
        self.assertEqual(now["leave_one_out"]["operating_point"], before["leave_one_out"]["operating_point"])


class TestSavedResults(unittest.TestCase):
    def test_the_report_and_the_severity_table_repeat_the_recorded_scores(self):
        report, chosen, first = saved("app_classifier_v5")["models"], saved("category_balance_v1")["official_test"], saved("unsw_normal_share_v1")["official_test"]
        for name, recorded in (("app", chosen["with_factors"]), ("earlier_app", first["app_until_now"])):
            self.assertAlmostEqual(report[name]["all_flows"]["macro_f1"], recorded["macro_f1"])
        self.assertAlmostEqual(chosen["present"]["macro_f1"], first["new"]["macro_f1"])
        self.assertAlmostEqual(1 - report["app"]["error_at_threshold"], chosen["at_threshold"]["accuracy"])
        settings, model = saved("severity_settings_v2")["settings"], saved("severity_model_v5")["cross_validated"]
        for name, recorded in (("v5", "chosen_inside"), ("v3", "v3_as_the_app_had_it")):
            self.assertAlmostEqual(settings[name]["three_levels"]["macro_f1"]["mean"], model[recorded]["macro_f1"]["mean"])

    def test_every_change_met_its_rule(self):
        self.assertTrue(saved("unsw_normal_share_v1")["official_test"]["adopted_by_the_rule"])
        self.assertTrue(saved("category_balance_v1")["official_test"]["adopted_by_the_rule"])
        self.assertTrue(saved("severity_model_v5")["adopted_by_the_rule"])
        self.assertTrue(saved("flow_mapping_confidence_v3")["candidates"]["kept_by_the_rule"])
        search = saved("example_search_splunk_v1")
        self.assertGreater(search["test_half_mrr_differences"]["form"][f"{search['chosen']} - D"]["low"], 0)

    def test_search_settings_are_the_chosen_system(self):
        config = json.loads((ROOT / "configs/attack_example_search_v2.json").read_text(encoding="utf-8"))
        self.assertEqual(saved("example_search_splunk_v1")["chosen"], "H")
        self.assertEqual((config["semantic_weight"], config["example_weight"], config["simple_sum"]), (0.5, 0.9, True))
        self.assertEqual(config["rules_sha256"], saved("example_search_splunk_v1")["sources"]["sigma"]["sha256"])



class TestCategoryBalance(unittest.TestCase):
    """The factors that balance the attack categories (scripts/balance_categories_v1.py)."""

    def test_factors_help_a_category_that_is_always_second(self):
        rng = np.random.default_rng(0)
        y = np.repeat([0, 1, 2], [300, 60, 300])  # category 2 stands for normal traffic
        p = np.eye(3)[y] * 0.2 + rng.dirichlet([1, 1, 1], len(y)) * 0.2 + np.array([0.35, 0.05, 0.2])
        p /= p.sum(axis=1, keepdims=True)
        factors = balance.fit_factors(p, y, normal=2)
        self.assertEqual(factors[2], 1.0)
        self.assertGreater(factors[1] / factors[0], 1.0)
        after = balance.apply(p, factors)
        np.testing.assert_allclose(after.sum(axis=1), 1.0)
        self.assertGreater(balance.score(after.argmax(axis=1), y, 3), balance.score(p.argmax(axis=1), y, 3))

    def test_the_saved_factors_leave_normal_traffic_alone(self):
        result = saved("category_balance_v1")
        self.assertEqual(result["factors"]["Normal"], 1.0)
        self.assertEqual(result["looks_at_the_test_file"], 3)
        better = [fold["with_factors"]["macro_f1"] > fold["present"]["macro_f1"] for fold in result["by_fold"]]
        self.assertEqual(better, [True] * 5)


if __name__ == "__main__":
    unittest.main()
