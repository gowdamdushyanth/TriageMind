"""Pipeline v10: the ranking that uses ratings, the checker that reads sentences, the settings, and the detector for a new network."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts")]
from src.ai.entailment_check import EntailmentCheck  # noqa: E402
from src.ai.plain_evidence import SENTENCES, plain_evidence, plain_line  # noqa: E402
from src.pipeline import local_detector  # noqa: E402
from src.pipeline.flow_triage import DECISION_RECOMMEND, load_pipeline_config  # noqa: E402
from src.retrieval.feedback_ranking import learn, load, may_recommend, rank  # noqa: E402
from src.risk.abstention import ABSTENTION_MESSAGE  # noqa: E402
from test_flow_triage_pipeline import make_pipeline, row  # noqa: E402


def saved(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def alerts(category: str, technique: str, accepted: int, rated: int) -> list[dict]:
    return [{"category": category, "ranked": ["T1046", "T1595"], "rated": {technique: i < accepted, "T1046": False}} for i in range(rated)]


class TestRanking(unittest.TestCase):
    def test_ratings_move_a_technique_and_the_search_decides_without_them(self):
        learned = learn(alerts("DoS", "T1595", 6, 6))
        self.assertEqual([r["technique_id"] for r in rank(learned, "DoS", ["T1046", "T1595"])], ["T1595", "T1046"])
        self.assertEqual([r["technique_id"] for r in rank(learned, "Worms", ["T1046", "T1595"])][0], max(("T1046", "T1595"), key=lambda t: learned["places"]["first" if t == "T1046" else "2 to 5"]))
        unlisted = rank(learned, "DoS", ["T1046"])
        self.assertEqual((unlisted[0]["technique_id"], unlisted[0]["search_rank"]), ("T1595", None))

    def test_when_a_technique_may_be_recommended(self):
        top = {"technique_id": "T1", "chance": 0.7, "rated": 9}
        self.assertEqual(may_recommend(top, "T2", False, 0.7), "ratings")
        self.assertEqual(may_recommend({**top, "chance": 0.69}, "T1", True, 0.7), "present")
        self.assertIsNone(may_recommend({**top, "rated": 0}, "T2", False, 0.7))  # only its place speaks for it
        for first, passes in (("T2", True), ("T1", False)):
            self.assertIsNone(may_recommend({**top, "chance": 0.69}, first, passes, 0.7))

    def triage(self, learned, mapping, category="Exploits"):
        pipeline = make_pipeline({category: 0.9, "Normal": 0.1} if category != "Normal" else {"Normal": 1.0}, mapping=mapping)
        pipeline.technique_feedback = None if learned is None else {"least_chance": 0.7, **learned}
        return pipeline.triage(row())

    def test_the_pipeline_recommends_what_people_accepted(self):
        report = self.triage(learn(alerts("Exploits", "T1595", 9, 9)), 0.1)
        self.assertEqual(report["decision"]["outcome"], DECISION_RECOMMEND)
        self.assertEqual((report["selected_technique"]["technique_id"], report["selected_technique"]["chosen_by"], report["selected_technique"]["evidence_ref"]), ("T1595", "ratings", "ATTACK-CAND-002"))
        self.assertIn("accepted for 9 of 9 rated Exploits alerts", " ".join(report["decision"]["reasons"]))
        self.assertEqual([c["technique_id"] for c in report["mitre_candidates"]], ["T1046", "T1595"])  # the list for Gemini stays as the search made it
        json.dumps(report)

    def test_without_enough_support_an_analyst_decides(self):
        few = learn(alerts("Exploits", "T1595", 1, 6))
        self.assertEqual(self.triage(few, 0.9)["decision"]["outcome"], ABSTENTION_MESSAGE)  # C(x) passes, but the ratings put another technique first
        self.assertEqual(self.triage(learn(alerts("Exploits", "T1595", 9, 9)), None)["decision"]["outcome"], DECISION_RECOMMEND)
        self.assertEqual(self.triage(learn(alerts("Worms", "T1595", 9, 9)), None)["decision"]["outcome"], ABSTENTION_MESSAGE)  # another type
        unverified = self.triage(learn(alerts("Exploits", "T9999", 9, 9)), 0.1)
        self.assertEqual(unverified["decision"]["outcome"], ABSTENTION_MESSAGE)
        self.assertNotIn("T9999", [t["technique_id"] for t in unverified["technique_ranking"]])

    def test_a_type_that_nobody_rated_goes_to_an_analyst(self):
        report = self.triage(learn(alerts("Worms", "T1046", 0, 3)), 0.99)  # C(x) is high, but was never checked for Exploits
        self.assertEqual((report["decision"]["outcome"], report["decision"]["reasons"]), (ABSTENTION_MESSAGE, ["nobody has rated a technique for Exploits alerts yet"]))
        self.assertNotIn("Analysis", load(ROOT / "configs/technique_feedback_v1.json")["techniques"])

    def test_older_pipelines_and_normal_flows_are_untouched(self):
        self.assertNotIn("technique_ranking", self.triage(None, 0.9))
        self.assertNotIn("technique_ranking", self.triage(learn(alerts("Normal", "T1595", 9, 9)), 0.9, "Normal"))

    def test_the_reasons_have_words(self):
        from app.views.network_flow_view import reason_words

        for learned, mapping in ((learn(alerts("Exploits", "T1595", 9, 9)), 0.1), (learn(alerts("Exploits", "T1595", 1, 6)), 0.9), (learn(alerts("Worms", "T1595", 9, 9)), 0.1)):
            for reason in self.triage(learned, mapping)["decision"]["reasons"]:
                self.assertNotEqual(reason_words(reason), reason)
        self.assertEqual(reason_words("T1590.006 was accepted for 9 of 9 rated Reconnaissance alerts: chance 0.847 >= 0.700"),
                         "People accepted T1590.006 for 9 of 9 rated Reconnaissance alerts. The chance that it fits is 0.85 and must be at least 0.70.")


class TestPlainEvidence(unittest.TestCase):
    def test_every_value_is_copied_and_unknown_lines_stay(self):
        self.assertEqual(plain_line("dpkts: 0"), "The destination sent 0 packets back to the source. (dpkts: 0)")
        self.assertIn("no reply was recorded", plain_line("state: INT"))
        self.assertIn("No standard service", plain_line("service: -"))
        for line in ("something else", "unknown: 5"):
            self.assertEqual(plain_line(line), line)
        self.assertTrue(all("{v}" in text for text in SENTENCES.values()))

    def test_the_checker_reads_sentences_only_if_asked(self):
        answer, seen = {"observed_facts": [{"text": "No packet came back.", "evidence_refs": ["L1"]}]}, []
        for plain in (False, True):
            EntailmentCheck(lambda pairs: [seen.append(pairs[0][0]) or 1.0], 0.5, plain).flags(answer, {"L1": "dpkts: 0"})
        self.assertEqual(seen, ["dpkts: 0", plain_evidence(["dpkts: 0"])])


class TestSettings(unittest.TestCase):
    def test_v10_changes_only_the_tested_parts(self):
        old, new = (load_pipeline_config(ROOT / f"configs/flow_pipeline_v{n}.json") for n in (9, 10))
        self.assertEqual({k for k in {*old, *new} if old.get(k) != new.get(k)},
                         {"pipeline_version", "changes_from_v9", "accepted_techniques", "technique_feedback", "entailment_check", "decision_rule"})
        self.assertEqual({k: v for k, v in new["entailment_check"].items() if k not in ("cutoff", "evidence")}, {k: v for k, v in old["entailment_check"].items() if k != "cutoff"})
        self.assertEqual(new["entailment_check"]["cutoff"], saved("fact_checkers_v1/summary.json")["cutoff"])

    def test_the_texts_match_the_saved_results(self):
        from build_pipeline_v10 import changes

        self.assertEqual(load_pipeline_config(ROOT / "configs/flow_pipeline_v10.json")["changes_from_v9"], changes())
        feedback, ranking = load(ROOT / "configs/technique_feedback_v1.json"), saved("feedback_ranking_v2/summary.json")
        self.assertEqual((feedback["alerts"], feedback["least_chance"]), (ranking["alerts"], ranking["least_chance"]))
        from app.views import network_flow_view as view

        self.assertEqual(view.LEAST_CHANCE, feedback["least_chance"])
        records = saved("recording_truth_v1/summary.json")["names"]["recording"]["per_type"]
        self.assertEqual(view.SEVERAL_NAMES, {c: round(v["with_several_names"], 2) for c, v in records.items() if v["with_several_names"] >= 0.3})


class TestNewNetwork(unittest.TestCase):
    def flows(self, n=400):
        rng = np.random.default_rng(1)
        attack = np.arange(n) % 2 == 0
        return pd.DataFrame({"proto": np.where(rng.random(n) < 0.8, "TCP ", "udp"), "dur": rng.random(n), "spkts": np.where(attack, 200, 4) + rng.integers(0, 3, n), "dpkts": 3,
                             "sbytes": np.where(attack, 90_000, 400) + rng.integers(0, 50, n), "dbytes": 300}), attack

    def test_twenty_answers_teach_the_detector(self):
        table, attack = self.flows()
        part = local_detector.usable(table)
        rows = local_detector.flows_to_label(part)
        self.assertEqual((len(set(rows)), set(part.proto)), (local_detector.LABELS, {"tcp", "udp"}))
        chance = local_detector.attack_chances(part, {r: bool(attack[r]) for r in rows})
        self.assertTrue(((chance >= 0.5) == attack).all())
        self.assertIsNone(local_detector.attack_chances(part, dict.fromkeys(rows, True)))

    def test_it_is_the_way_that_was_tested(self):
        import evaluate_label_choice_v1 as tested
        from sklearn.preprocessing import StandardScaler

        part = local_detector.usable(self.flows()[0])
        x = tested.matrix(part, local_detector.common_protocols(part))
        np.testing.assert_allclose(x, local_detector.matrix(part, local_detector.common_protocols(part)))
        self.assertEqual(local_detector.flows_to_label(part, 20, 7), tested.nearest_to_centres(StandardScaler().fit_transform(x), 20, 7))
        kept = saved("label_choice_v1/summary.json")["results"]
        for network in ("ToN-IoT", "BoT-IoT"):
            self.assertEqual(round(kept[f"{network} | groups | 20"]["roc_auc_mean"], 2), 0.92)

    def test_broken_rows_are_left_out(self):
        table = self.flows(10)[0].astype(object)
        table.loc[0, "dur"], table.loc[1, "spkts"] = "x", -1
        self.assertEqual(local_detector.usable(table).index.tolist(), list(range(2, 10)))


if __name__ == "__main__":
    unittest.main()
