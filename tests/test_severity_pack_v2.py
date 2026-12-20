"""Unit tests for the severity review pack v2 and its form checks (synthetic inputs, no data files)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.evaluation.flow_studies import check_severity_form, parse_severity_form, read_csv  # noqa: E402
from prepare_severity_review_pack_v2 import CATEGORICAL, FIELDS, FORM_HEADER, compare_with_normal, md_to_html  # noqa: E402

CASES = ["SEV-AAAA000001", "SEV-AAAA000002", "SEV-AAAA000003"]


def form(changes=None):
    rows = [{"case_id": c, "reviewer_id": "AB", "evidence_sufficiency": "SUFFICIENT", "severity": "High",
             "rater_confidence": "MODERATE", "main_factor": "exploitation", "rationale": "server answered"} for c in CASES]
    for (index, column), value in (changes or {}).items():
        rows[index][column] = value
    return rows


class TestCheckSeverityForm(unittest.TestCase):
    def test_complete_form_has_no_problems(self):
        self.assertEqual(check_severity_form(form(), CASES), {"errors": [], "warnings": []})

    def test_errors_that_block_scoring(self):
        problems = check_severity_form(form({(0, "reviewer_id"): "", (1, "evidence_sufficiency"): "maybe",
                                               (2, "severity"): "Severe"}), CASES)
        self.assertEqual(len(problems["errors"]), 3)
        self.assertIn("reviewer_id is blank", problems["errors"][0])
        self.assertIn("SUFFICIENT or INSUFFICIENT", problems["errors"][1])
        self.assertIn("severity must be one of", problems["errors"][2])

    def test_case_set_duplicates_and_two_reviewers(self):
        rows = form()
        rows[2] = dict(rows[1], reviewer_id="CD")
        problems = check_severity_form(rows, CASES)
        joined = " | ".join(problems["errors"])
        self.assertIn("duplicate case_id", joined)
        self.assertIn("1 expected case(s) missing", joined)
        self.assertIn("more than one reviewer_id", joined)
        rows = form() + [dict(form()[0], case_id="SEV-ZZZZ999999")]
        self.assertIn("not in this phase", " | ".join(check_severity_form(rows, CASES)["errors"]))

    def test_warnings_do_not_block(self):
        problems = check_severity_form(form({(0, "evidence_sufficiency"): "INSUFFICIENT", (1, "rationale"): " ",
                                               (2, "rater_confidence"): "", (2, "main_factor"): "gut feeling"}), CASES)
        self.assertEqual(problems["errors"], [])
        self.assertEqual(len(problems["warnings"]), 4)

    def test_missing_column(self):
        rows = [{k: v for k, v in r.items() if k != "evidence_sufficiency"} for r in form()]
        self.assertEqual(check_severity_form(rows, CASES)["errors"], ["missing column 'evidence_sufficiency'"])

    def test_v2_columns_are_accepted_by_the_scorer(self):
        parsed = parse_severity_form(form({(0, "evidence_sufficiency"): "insufficient", (0, "severity"): ""}), "r1")
        self.assertEqual(parsed[CASES[0]]["sufficiency"], "INSUFFICIENT")
        self.assertEqual(parsed[CASES[1]]["severity"], "High")


class TestReadCsvEncodings(unittest.TestCase):
    def test_bom_and_windows_1252(self):
        with tempfile.TemporaryDirectory() as folder:
            bom = Path(folder) / "bom.csv"
            bom.write_bytes("﻿case_id,rationale\r\nSEV-1,\"a, \"\"quoted\"\"\r\nreason\"\r\n".encode("utf-8"))
            rows = read_csv(bom)
            self.assertEqual(list(rows[0]), ["case_id", "rationale"])
            self.assertEqual(rows[0]["rationale"], 'a, "quoted"\r\nreason')
            excel = Path(folder) / "excel.csv"
            excel.write_bytes("case_id,rationale\r\nSEV-1,server’s reply\r\n".encode("cp1252"))
            self.assertEqual(read_csv(excel)[0]["rationale"], "server’s reply")


class TestPackHelpers(unittest.TestCase):
    def test_fields_cover_42_unique_predictors(self):
        names = [f for f, _, _ in FIELDS]
        self.assertEqual(len(names), 42)
        self.assertEqual(len(set(names)), 42)
        self.assertTrue(CATEGORICAL <= set(names))
        self.assertIn("case_id", FORM_HEADER)

    def test_compare_with_normal_bands(self):
        normal = np.sort(np.arange(100, dtype=float))   # 0 .. 99
        self.assertEqual(compare_with_normal(50, normal), ("typical of normal flows", ""))
        self.assertEqual(compare_with_normal(80, normal)[0], "on the high side: higher than 80% of normal flows")
        self.assertEqual(compare_with_normal(10, normal)[0], "on the low side: lower than 89% of normal flows")
        self.assertEqual(compare_with_normal(97, normal), ("▲ unusually high: higher than 97% of normal flows", "high"))
        self.assertEqual(compare_with_normal(-1, normal)[1], "low")
        self.assertEqual(compare_with_normal(500, normal)[0], "▲ unusually high: higher than every normal flow")
        mostly_zero = np.sort(np.r_[np.zeros(90), np.arange(1, 11, dtype=float)])
        self.assertEqual(compare_with_normal(0, mostly_zero), ("same as most normal flows", ""))

    def test_md_to_html_subset_and_no_hang(self):
        out = md_to_html("# Title\n\nText with **bold** and *it*.\n#nospace line\n\n- a\n- b\n\n1. x\n\n| H | I |\n|---|---|\n| 1 | 2 |\n")
        self.assertIn("<h1>Title</h1>", out)
        self.assertIn("<b>bold</b>", out)
        self.assertIn("<i>it</i>", out)
        self.assertIn("#nospace line", out)
        self.assertIn("<ul><li>a</li><li>b</li></ul>", out)
        self.assertIn("<ol><li>x</li></ol>", out)
        self.assertIn("<th>H</th>", out)
        self.assertIn("<td>2</td>", out)
        self.assertNotIn("---", out)


class TestMain300Selection(unittest.TestCase):
    def test_pack_resolution(self):
        from evaluate_flow_human_study_v1 import resolve_pack
        self.assertEqual(resolve_pack("auto", "pilot"), "v2")
        self.assertEqual(resolve_pack("auto", "main"), "v2-main300")
        self.assertEqual(resolve_pack("v1", "main"), "v1")

    def test_selection_continues_the_same_shuffle(self):
        import pandas as pd
        from prepare_severity_main300_v1 import EXTRA, MAIN, PILOT, select
        rows = []
        for category, n in (("A", 40), ("B", 36)):
            for _ in range(n):
                rows.append({"id": len(rows) + 1, "label": int(category != "A"), "attack_cat": category,
                             "f1": len(rows) * 2, "f2": 0})   # unique feature vectors (row id 1 has f1 = 0)
        test = pd.DataFrame(rows)
        train = pd.DataFrame([{"id": 0, "label": 0, "attack_cat": "A", "f1": 0, "f2": 0}])   # makes test row id 1 not eligible
        pilot, main, extra = select(train, test)
        self.assertEqual((len(pilot), len(main), len(extra)), (2 * PILOT, 2 * MAIN, 2 * EXTRA))
        self.assertFalse(set(extra) & (set(pilot) | set(main)))
        self.assertNotIn(1, pilot + main + extra)


class TestAdoptedConfigCheck(unittest.TestCase):
    def test_scores_only_adjudicated_cases_with_the_pipeline_config(self):
        import json
        from evaluate_flow_human_study_v1 import SEVERITY_PIPELINE, adopted_config_check
        from src.pipeline.flow_triage import load_pipeline_config
        config = json.loads((ROOT / load_pipeline_config(SEVERITY_PIPELINE)["artifacts"]["risk_config"]).read_text(encoding="utf-8"))
        # I_P drives the score; with the adopted weights these land in Low, Medium and High.
        components = {"a": [0.1, 0.1, 0.1, 0.1, 0.1], "b": [0.5, 0.5, 0.5, 0.5, 0.5], "c": [0.7, 0.7, 0.7, 0.7, 0.7],
                      "agreed": [0.9, 0.9, 0.9, 0.9, 0.9]}
        labelled = {"a": "Low", "b": "High", "c": "High", "agreed": "Low"}
        queue = [{"case_id": c} for c in ("a", "b", "c", "insufficient")]
        default_w = {"P_A": 0.30, "C_A": 0.20, "E_X": 0.15, "I_P": 0.20, "T_I": 0.15}
        result = adopted_config_check(components, labelled, queue, default_w)
        self.assertEqual(result["status"], "COMPUTED")
        self.assertEqual(result["risk_config"].replace("\\", "/"), load_pipeline_config(SEVERITY_PIPELINE)["artifacts"]["risk_config"])
        self.assertEqual(result["cases"], 3)   # the agreed case and the INSUFFICIENT case are left out
        self.assertEqual(result["adopted"]["n"], 3)
        expected_c = "High" if 0.7 >= config["severity_thresholds"]["medium_high"] else "Medium"
        self.assertEqual(result["adopted"]["recall_by_class"]["High"], (expected_c == "High") / 2)
        self.assertEqual(adopted_config_check(components, labelled, [], default_w), {"status": "NO_ADJUDICATED_SEVERITY_LABELS"})


if __name__ == "__main__":
    unittest.main()
