import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline.category_list import load_limits, possible_categories
from src.pipeline.flow_triage import PROJECT_ROOT, load_pipeline_config

LIMITS = {"DoS": 0.2, "Exploits": 0.3, "Backdoor": 0.05, "Normal": 0.55}


class CategoryListTests(unittest.TestCase):
    def test_each_category_has_its_own_limit_and_the_answer_comes_first(self):
        self.assertEqual(possible_categories({"DoS": 0.21, "Exploits": 0.6, "Backdoor": 0.06, "Normal": 0.13}, LIMITS), ["Exploits", "DoS", "Backdoor"])
        self.assertEqual(possible_categories({"DoS": 0.19, "Exploits": 0.75, "Backdoor": 0.04, "Normal": 0.02}, LIMITS), ["Exploits"])

    def test_the_list_is_never_empty(self):
        self.assertEqual(possible_categories({"DoS": 0.1, "Exploits": 0.25, "Backdoor": 0.04, "Normal": 0.5}, LIMITS), ["Normal"])

    def test_limits_must_fit_the_classifier(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "limits.json"
            for limits in ({"DoS": 0.2}, {**LIMITS, "DoS": 1.2}, {**LIMITS, "DoS": float("nan")}):
                path.write_text(json.dumps({"limits": limits}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_limits(path, list(LIMITS))

    def test_v7_is_v6_plus_the_list_and_uses_the_studys_limits(self):
        v6, v7 = (load_pipeline_config(PROJECT_ROOT / f"configs/flow_pipeline_v{n}.json") for n in (6, 7))
        limits = PROJECT_ROOT / v7["artifacts"].pop("category_limits")
        for name in ("changes_from_v6", "generation_pipeline_version"):
            v7.pop(name)
        self.assertEqual({**v6, "pipeline_version": ""}, {**v7, "pipeline_version": ""})
        study = json.loads((PROJECT_ROOT / "results/category_sets_v1/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(limits.read_text(encoding="utf-8"))["limits"], study["limits"])


if __name__ == "__main__":
    unittest.main()
