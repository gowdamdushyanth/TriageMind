"""Pipeline v11: every attack name that fits, the second reader, and settings that match the saved results."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.model_file import record_model  # noqa: E402
from src.pipeline.all_names import FILE, AllNames  # noqa: E402
from src.pipeline.flow_triage import load_pipeline_config  # noqa: E402

CLASSES = ["Analysis", "Backdoor", "Exploits", "Normal"]


class Same:
    def transform(self, frame):
        return frame.to_numpy(float)


class Scores:
    """Stands in for the trained model: the scores are the values of the row."""
    def predict_proba(self, matrix):
        return matrix

    def set_params(self, **settings):
        self.settings = settings


def bundle(**changes):
    return {"kind": "boosted", "add_own": True, "classes": CLASSES, "limits": np.array([.5, .3, .6, 2.0]), "features": Same(), "models": {"boosted": Scores()}, "table": None, **changes}


def saved(relative):
    return json.loads((ROOT / "results" / relative).read_text(encoding="utf-8"))


class EveryName(unittest.TestCase):
    def test_own_name_first_then_the_others_by_score(self):
        names = AllNames(bundle())
        flows = pd.DataFrame([[.6, .9, .1, 0], [.5, .29, .1, 0], [.1, .1, .1, .9], [.9, .9, .9, .1]], columns=CLASSES)
        self.assertEqual(names.table(flows, ["Exploits", "Analysis", "Backdoor", "Normal"]), [["Exploits", "Backdoor", "Analysis"], ["Analysis"], ["Backdoor"], ["Normal"]])
        self.assertEqual(names.names(flows.iloc[[0]], "Exploits"), ["Exploits", "Backdoor", "Analysis"])
        self.assertEqual(names.versions["without port"][0].settings, {"n_jobs": 1})
        self.assertFalse(names.uses_port)

    def test_only_the_tested_way_is_accepted(self):
        for wrong in ({"kind": "table"}, {"add_own": False}):
            with self.assertRaises(ValueError):
                AllNames(bundle(**wrong))

    def test_missing_model_is_no_error_and_a_changed_one_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(AllNames.load(Path(folder)))
            joblib.dump(bundle(), Path(folder) / FILE)
            with self.assertRaisesRegex(ValueError, "No SHA-256"):
                AllNames.load(Path(folder))
            record_model(Path(folder) / FILE)
            self.assertEqual(AllNames.load(Path(folder)).classes, CLASSES)
            with (Path(folder) / FILE).open("ab") as stream:
                stream.write(b"x")
            with self.assertRaisesRegex(ValueError, "not the recorded one"):
                AllNames.load(Path(folder))

    def test_the_saved_names_of_the_training_flows(self):
        packed, choice = np.load(ROOT / "results/all_names_v1/training_names.npz"), saved("all_names_v1/choice.json")
        names = np.unpackbits(packed["names"], axis=1)[:, :len(packed["classes"])]
        self.assertEqual((len(names), [str(c) for c in packed["classes"]]), (choice["training_flows"], choice["classes"]))
        self.assertAlmostEqual((names.sum(axis=1) > 1).mean(), choice["flows_with_several_names"], places=6)
        self.assertTrue((names.sum(axis=1) >= 1).all())


class Settings(unittest.TestCase):
    def test_v11_changes_only_the_tested_parts(self):
        old, new = (load_pipeline_config(ROOT / f"configs/flow_pipeline_v{n}.json") for n in (10, 11))
        self.assertEqual({k for k in {*old, *new} if old.get(k) != new.get(k)}, {"pipeline_version", "changes_from_v10", "all_names", "second_reader"})

    def test_the_texts_match_the_saved_results(self):
        from build_pipeline_v11 import changes

        self.assertEqual(load_pipeline_config(ROOT / "configs/flow_pipeline_v11.json")["changes_from_v10"], changes())

    def test_the_numbers_beside_the_names_match_the_report(self):
        text, first, now = (ROOT / "app/views/network_flow_view.py").read_text(encoding="utf-8"), saved("all_names_v1/test_report.json")["result"]["all test flows"], saved("all_names_v2/test_report.json")["result"]
        mean = [f"{r['mean_f1_of_the_nine_attack_names']:.2f}" for r in (now["without port"], now["with port"], first["short list"], now["one name"])]
        self.assertIn(f"is {mean[0]} with all names ({mean[1]} if the destination port is known), {mean[2]} with the earlier short list and {mean[3]} with one name", text)


class InThePipeline(unittest.TestCase):
    def test_names_are_shown_for_attacks_only_and_change_nothing_else(self):
        from test_flow_triage_pipeline import make_pipeline, row

        class Names:
            uses_port = False

            def names(self, frame, own, probabilities, port):
                return [own, "DoS"]

        for scores, expected in (({"Exploits": 0.9, "Normal": 0.1}, ["Exploits", "DoS"]), ({"Normal": 1.0}, None)):
            pipeline = make_pipeline(scores)
            pipeline.all_names = None
            before = pipeline.triage(row())
            pipeline.all_names = Names()
            after = pipeline.triage(row())
            if expected:
                self.assertEqual((after["attack_category"]["possible"], after["attack_category"]["possible_from"]), (expected, "all names"))
            else:
                self.assertEqual(before["attack_category"], after["attack_category"])
            for key in ("severity", "decision", "mitre_candidates", "selected_technique", "recommendation"):
                self.assertEqual(before[key], after[key])


if __name__ == "__main__":
    unittest.main()
