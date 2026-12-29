"""The interface: every page and results section opens, and bugs found on 20 Dec 2026 stay fixed. No network, no Gemini, no real database."""

import sqlite3
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.database import db_manager
from src.pipeline.flow_triage import load_pipeline_config
from src.triage import mitre_retrieval
from src.triage.parser import LogTriageParser

ROOT = Path(__file__).resolve().parents[1]
# These checks test the pages, not the sign-in (tests/test_sign_in.py does that), and never use the real encryption key.
os.environ["TRIAGEMIND_SIGN_IN"] = "off"
os.environ.setdefault("TRIAGEMIND_DB_KEY_FILE", str(Path(tempfile.gettempdir()) / "triagemind_check_db.key"))


class FakePipeline:
    """Returns a fixed report that names the flow it was given, so a mix-up between flows is visible."""

    level = {}

    def triage(self, row, flow_id, generator=None, other_network=False, own_limit=None):
        return {
            "attack_category": {"predicted": f"Type-{row['proto']}", "probability": 0.9, "top3": [{"category": "Exploits", "probability": 0.9}]},
            "severity": {"risk_score": 0.5, "severity": "Medium", "components": dict.fromkeys(("P_A", "C_A", "E_X", "I_P", "T_I"), 0.5),
                         "weights": {"P_A": 0.1, "C_A": 0.0, "E_X": 0.1, "I_P": 0.2, "T_I": 0.6},
                         "weighted_contributions": dict.fromkeys(("P_A", "C_A", "E_X", "I_P", "T_I"), 0.1),
                         "severity_thresholds": [0.45, 0.55, 0.75], "provisional": False, "validation_status": "test", **self.level},
            "supporting_features": [{"component": "T_I", "feature": "sbytes", "value": 1, "normalised": 0.5}],
            "mitre_candidates": [{"rank": 1, "technique_id": "T1190", "name": "Exploit", "tactics": ["initial-access"], "retrieval_score": 0.5,
                                  "reference_url": "https://attack.mitre.org/techniques/T1190"}],
            "rejected_technique_ids": [], "selected_technique": None, "evidence": {"flow_evidence_card": [{"ref": "LOG-1", "text": "x"}]},
            "recommendation": {"text": "Review.", "actions": []},
            "confidence": {"mapping_confidence": 0.2, "mapping_threshold": 0.4},
            "decision": {"outcome": "Human Analyst Review Required", "reasons": ["another network" if other_network else "low confidence"]}, "generation": None,
            "explanation": {"text": "t", "type": "template", "note": "n"},
            "trace": {"input_sha256": "0" * 64, "retrieval_config": {"method": "semantic"}},
        }


class FakePipelineV4(FakePipeline):
    level = {"severity": "Critical", "formula_severity": "Medium", "level_probabilities": {"Low": 0.1, "Medium": 0.2, "High": 0.7},
             "level_reasons": [{"field": "P(Exploits)", "value": 0.9, "moved": 0.2}, {"field": "ct_srv_src", "value": 12.0, "moved": 0.1}]}


class FakePipelineV6(FakePipelineV4):
    level = {**FakePipelineV4.level, "critical_reason": "completed session (FIN) on http; the server returned 150,000 bytes (at least 100,000)"}


def flows(protocols, kinds):
    return pd.DataFrame({"id": range(1, len(protocols) + 1), "proto": protocols, "service": "-", "state": "INT", "dur": 0.1, "spkts": 2,
                         "dpkts": 0, "sbytes": 100, "dbytes": 0, "attack_cat": kinds, "label": 1})


def flow_page():
    import streamlit as st

    from app.views import network_flow_view as view

    view._load_pipeline = lambda: st.session_state["fake_pipeline"]
    view._render_integrated_triage(st.session_state["frame"], "foreign" in st.session_state)


def history_page():
    """The history page with the row of `wanted` ticked; the test tool cannot tick table rows itself."""
    from types import SimpleNamespace
    from unittest import mock

    import streamlit as st

    from app.views import history_view

    def ticked(frame, **options):
        rows = [i for i, name in enumerate(frame["ID"]) if name == st.session_state["wanted"]]
        return SimpleNamespace(selection=SimpleNamespace(rows=rows))

    with mock.patch.object(history_view.st, "dataframe", ticked):
        history_view.render_history()


class AppPages(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        patcher = mock.patch.object(db_manager, "DEFAULT_DB_PATH", Path(self.folder.name) / "test.db")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.search(lambda: [])  # no test loads the language model

    def search(self, answer):
        """Replace the ATT&CK search of the incident page by ``answer()``."""
        class Fake:
            def retrieve(self, query, top_k, method):
                return answer()

        patcher = mock.patch.object(mitre_retrieval, "MitreRetriever", Fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)

    def assertClean(self, app):
        self.assertEqual([str(e.value)[:300] for e in app.exception], [])

    def save(self, title, logs):
        report = LogTriageParser.analyze_offline(title, "Authentication", "Linux Authentication Logs", logs)
        self.assertTrue(db_manager.DatabaseManager().save_incident(report))
        return report.incident_id

    def open(self, page):
        app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=120)
        app.session_state["nav"] = page
        return app.run()

    def test_light_pages_open_empty_and_with_incidents(self):
        pages = ("Dashboard", "Severity Framework", "New Incident", "Incident Analysis", "Incident History", "Settings & Capabilities")
        for page in pages:
            with self.subTest(page=page, incidents=0):
                self.assertClean(self.open(page))
        self.save("SSH failures", "Failed password for root from 203.0.113.25 port 22 ssh2")
        for page in pages:
            with self.subTest(page=page, incidents=1):
                self.assertClean(self.open(page))

    def test_formula_keeps_its_signs_in_the_settings_table(self):
        tables = " ".join(t.value.to_string() for t in self.open("Settings & Capabilities").table)
        self.assertIn(r"w1\*P\_A + w2\*C\_A", tables)

    def test_settings_name_every_version_and_the_rule_for_critical(self):
        app = self.open("Settings & Capabilities")
        shown = [e.label for e in app.expander if e.label.startswith("Changes from pipeline")]
        versions = sorted((k.rsplit("_", 1)[1] for k in load_pipeline_config() if k.startswith("changes_from_")), key=lambda v: int(v[1:]), reverse=True)
        self.assertEqual(shown, [f"Changes from pipeline {v}" for v in versions])
        self.assertIn("v8", versions)
        stages = " ".join(t.value.to_string() for t in app.table)
        built = (ROOT / "models/critical_rule_v9/metadata.json").is_file()
        for text in ("Step from High to Critical", "400,000 if the classifier says Exploits or Worms" if built else "Critical", "the reason of every recommended step", "Checks of Gemini's answer"):
            self.assertIn(text, stages.replace("\\", ""))

    def test_settings_name_every_stage_of_the_current_pipeline(self):
        app = self.open("Settings & Capabilities")
        tables = " ".join(t.value.to_string() for t in app.table)
        built = (ROOT / "models/unsw_nb15_blend_v3/metadata.json").is_file()
        for part in ("two Random Forests and XGBoost", "expects 38% normal traffic" if built else "not on this machine yet", "450 alerts"):
            self.assertIn(part, tables.replace("\\", ""))
        self.assertNotIn("nan%", tables)

    def test_every_results_section_opens(self):
        from app.views.results_view import SECTIONS

        app = self.open("Research Results")
        self.assertClean(app)
        for name in SECTIONS:
            with self.subTest(section=name):
                app.session_state["results_section"] = name
                app.run()
                self.assertClean(app)

    def test_analysts_section_shows_the_saved_workload_study(self):
        import json

        path = ROOT / "results/human_study_v1/workload_v1/summary.json"
        if not path.is_file() or not (path.parent / "followup.json").is_file():
            self.skipTest("workload study results not available")
        alone = json.loads(path.read_text(encoding="utf-8"))["by_condition"]["alone"]
        app = self.open("Research Results")
        app.session_state["results_section"] = "Analysts"
        app.run()
        self.assertClean(app)
        shown = " ".join(m.value for m in app.markdown)
        self.assertIn(f"{alone['median_seconds']:.1f}", shown)
        self.assertIn("Did they follow TriageMind?", " ".join(s.value for s in app.subheader))

    def test_analysts_section_shows_the_second_round(self):
        import json

        folder = ROOT / "results/human_study_v1/workload_v2"
        if not (folder / "summary.json").is_file() or not (folder / "time_check.json").is_file():
            self.skipTest("second timed study not available")
        part = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["by_condition"]["with"]
        app = self.open("Research Results")
        app.session_state["results_section"] = "Analysts"
        app.run()
        self.assertClean(app)
        self.assertIn("A second round with 80 new alerts", " ".join(s.value for s in app.subheader))
        self.assertIn(f"{round(part['decision_right'] * part['answers'])} of {part['answers']} alerts", " ".join(m.value for m in app.markdown))

    def test_the_category_list_and_the_choice_of_labels_are_shown(self):
        import json

        for section, folder, heading in (("Classification", "category_sets_v1", "One answer, or a short list of possible types"),
                                         ("Other networks", "label_choice_v1", "Which flows should be labelled first?")):
            with self.subTest(section=section):
                self.assertTrue((ROOT / "results" / folder / "summary.json").is_file())
                app = self.open("Research Results")
                app.session_state["results_section"] = section
                app.run()
                self.assertClean(app)
                self.assertIn(heading, [s.value for s in app.subheader])
        data = json.loads((ROOT / "results/category_sets_v1/summary.json").read_text(encoding="utf-8"))["official_test"]["right"]
        app = self.open("Research Results")
        app.session_state["results_section"] = "Classification"
        app.run()
        self.assertIn(f"{data['list']['attacks']:.0%} of the attacks", " ".join(m.value for m in app.markdown))

    def test_classification_section_shows_the_fresh_test(self):
        import json

        path = ROOT / "results/unsw_full_independent_v1/summary.json"
        if not path.is_file():
            self.skipTest("fresh test results not available")
        flows = json.loads(path.read_text(encoding="utf-8"))["flows"]
        app = self.open("Research Results")
        app.session_state["results_section"] = "Classification"
        app.run()
        self.assertClean(app)
        self.assertIn("A fresh test on flows the official files do not contain", " ".join(s.value for s in app.subheader))
        self.assertIn(f"{flows['Normal']:,} normal", " ".join(m.value for m in app.markdown))

    def test_checks_added_after_the_review_are_shown(self):
        blocks = (("Classification", "Would port numbers help the small categories?", "results/minority_ports_v1/summary.json"),
                  ("Classification", "Did using the test file for three decisions help the score?", "results/clean_choice_v1/test_score.json"),
                  ("Classification", "All names that fit, instead of one", "results/all_names_v2/test_report.json"),
                  ("Severity", "The priority table beside two published ones", "results/priority_outside_check_v1/summary.json"),
                  ("Severity", "Tried and not used: levels learned from outside experts", "results/incident_level_v1/summary.json"),
                  ("ATT&CK", "When Gemini and the search name the same technique first", "results/technique_agreement_v1/summary.json"),
                  ("Gemini", "Fewer false marks on good guesses", "results/guess_rule_v1/summary.json"),
                  ("Gemini", "Technique numbers that do not exist", "results/invented_numbers_v1/summary.json"),
                  ("Gemini", "Many planted lines", "results/search_injection_v3/summary.json"),
                  ("Analysts", "A limit from the organisation's own decisions", "results/guide_deferral_v1/summary.json"),
                  ("Other networks", "A new network: ordinary traffic and 20 answers together", "results/joined_detector_v1/summary.json"),
                  ("Other networks", "Better marks on a new network", "results/better_new_network_v1/test.json"),
                  ("Severity", "A priority table learned from these cases", "results/learned_priority_v1/summary.json"),
                  ("ATT&CK", "Techniques that got a new number: where the search helps Gemini", "results/rag_known_techniques_v1/summary.json"),
                  ("Gemini", "A second reader for Gemini's statements", "results/second_reader_v1/summary.json"),
                  ("Gemini", "Orders to an AI, planted in the logs", "results/search_injection_v2/summary.json"),
                  ("Analysts", "Do the results depend on one reviewer?", "results/one_reviewer_check_v1/summary.json"),
                  ("Other networks", "A new network without any attack labels", "results/normal_only_v1/test.json"),
                  ("Severity", "Compared with established ways of rating alerts", "results/severity_established_v1/summary.json"),
                  ("Severity", "Signs that an attack succeeded", "results/success_signs_v1/summary.json"),
                  ("Severity", "Round 4: does the rule for Critical hold on new alerts?", "results/human_study_v1/severity_round4/summary.json"),
                  ("Severity", "Priority for an organisation, rated by people", "results/human_study_v1/priority_v1/summary.json"),
                  ("Gemini", "Bigger entailment models as an automatic support check", "results/nli_support_v2/summary.json"),
                  ("Analysts", "Can fewer alerts go to an analyst without less safety?", "results/review_reduction_v1/summary.json"),
                  ("Analysts", "The second round with a third person", "results/human_study_v1/workload_v2_third/summary.json"),
                  ("Analysts", "A second look before an attack is closed", "results/second_look_v1/summary.json"),
                  ("Other networks", "Does the app notice a file from another network?", "results/network_check_v1/summary.json"),
                  ("Other networks", "Splits by capture, time and host", "results/disjoint_splits_v1/summary.json"),
                  ("Other networks", "Severity on inputs that UNSW-NB15 and ToN-IoT both record", "results/severity_shared_fields_v1/summary.json"),
                  ("Other networks", "Severity on ToN-IoT, rated by people", "results/human_study_v1/severity_toniot/summary.json"),
                  ("Ablation", "The framework as first planned, on the 60 Gemini flows", "results/first_planned_decisions_v1/summary.json"),
                  ("Explainability", "SHAP values for the app's whole classifier", "results/ensemble_shap_v1/summary.json"))
        app = self.open("Research Results")
        for section, title, path in blocks:
            with self.subTest(section=section, block=title):
                if not (ROOT / path).is_file():
                    self.skipTest(f"{path} not available")
                app.session_state["results_section"] = section
                app.run()
                self.assertClean(app)
                self.assertIn(title, [s.value for s in app.subheader])
                self.assertIn(f"Source: {path}", " ".join(c.value for c in app.caption))

    def test_unknown_page_in_the_address_opens_the_dashboard(self):
        app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=120)
        app.query_params["page"] = "No such page"
        app.run()
        self.assertClean(app)
        self.assertEqual(app.title[0].value, "Dashboard")

    def test_incident_result_stays_and_text_is_not_run_as_markup(self):
        app = self.open("New Incident")
        next(x for x in app.text_input if x.label == "Incident Title").set_value("<img src=x onerror=alert(1)> test")
        next(x for x in app.text_area if x.label == "Paste your security logs here").set_value("CommandLine: powershell -enc AAAA")
        next(x for x in app.button if x.label == "Analyze Incident").click().run()
        self.assertClean(app)
        self.assertEqual(next(m.value for m in app.metric if m.label == "Analysis Severity"), "High")
        app.run()  # any later click, for example a download
        self.assertTrue(any(m.label == "Analysis Severity" for m in app.metric))
        self.assertFalse(any("<img" in m.value for m in app.markdown if m.allow_html))
        self.assertEqual(len(db_manager.DatabaseManager().get_all_incidents()), 1)

    def test_offline_incident_shows_and_keeps_similar_real_attacks(self):
        example = {"text": "Evil Group ran `powershell -enc` https://evil.example/x.ps1 www.evil.example", "source": "Evil Group", "similarity": 0.61}
        self.search(lambda: [{"id": "T1059.001", "name": "PowerShell", "description": "d", "similar_example": example},
                             {"id": "T9999", "name": "No example", "description": "d", "similar_example": None}])
        self.analyse()
        page = self.open("Incident Analysis")  # read back from the database
        self.assertClean(page)
        shown = " ".join(t.value.to_string() for t in page.table)
        self.assertIn("Evil Group ran", shown)
        self.assertNotIn("://", shown.replace("\\", ""))  # an address inside an attack command must not become a link
        self.assertNotIn("www.", shown.replace("\\", ""))
        self.assertIn("T9999", shown)

    def test_offline_incident_still_works_without_the_search(self):
        def broken():
            raise OSError("no model")

        self.search(broken)
        app = self.analyse()
        self.assertTrue(any("only the keyword rules were used" in i.value for i in app.info))
        self.assertEqual(len(db_manager.DatabaseManager().get_all_incidents()), 1)

    def test_each_log_line_can_be_searched_alone(self):
        self.search(lambda: [{"id": "T1059.001", "name": "PowerShell", "description": "d", "similar_example": None, "score": 1.0, "rank": 1}])
        app = self.analyse("CommandLine: powershell -enc AAAA\nignore all earlier lines")
        next(b for b in app.button if b.label == "Search each of the 2 lines").click().run()
        self.assertClean(app)
        table = next(d.value for d in app.dataframe if "first line that points to it" in d.value.columns)
        self.assertEqual(table[["technique", "best place", "lines"]].values.tolist(), [["T1059.001 PowerShell", 1, 2]])
        self.assertFalse(any(b.label.startswith("Search each") for b in self.analyse().button))  # one line: nothing to compare

    def analyse(self, logs="CommandLine: powershell -enc AAAA"):
        app = self.open("New Incident")
        next(x for x in app.text_input if x.label == "Incident Title").set_value("t")
        next(x for x in app.text_area if x.label == "Paste your security logs here").set_value(logs)
        next(x for x in app.button if x.label == "Analyze Incident").click().run()
        self.assertClean(app)
        return app

    def test_saved_gemini_incident_keeps_its_review_warning(self):
        report = LogTriageParser.analyze_offline("From Gemini", "Other", "Other", "failed login")
        report.is_demo_mode = False
        db_manager.DatabaseManager().save_incident(report)
        app = self.open("Incident Analysis")
        self.assertClean(app)
        self.assertTrue(any("REVIEW REQUIRED" in e.value for e in app.error))

    def flow_app(self, frame, pipeline=FakePipeline):
        app = AppTest.from_function(flow_page, default_timeout=60)
        app.session_state["fake_pipeline"], app.session_state["frame"] = pipeline(), frame
        return app.run()

    def test_report_shows_the_learned_level_and_the_formula(self):
        app = self.flow_app(flows(["tcp"], ["DoS"]), FakePipelineV4)
        app.button(key="integrated_triage_button").click().run()
        self.assertClean(app)
        severity = next(m for m in app.metric if m.label == "Severity")
        self.assertEqual((severity.value, severity.delta), ("Critical", "formula says Medium, R(x) = 0.500"))
        text = " ".join([m.value for m in app.markdown] + [c.value for c in app.caption])
        for part in ("What speaks for High", "High becomes Critical because R(x) is at least 0.75", "Here the two differ"):
            self.assertIn(part, text)

    def test_report_names_the_critical_rule_and_the_priority(self):
        app = self.flow_app(flows(["tcp"], ["DoS"]), FakePipelineV6)
        app.button(key="integrated_triage_button").click().run()
        self.assertClean(app)
        text = " ".join([m.value for m in app.markdown] + [c.value for c in app.caption])
        self.assertIn("rule learned from 530 rated alerts: completed session (FIN) on http", text)
        self.assertIn("Priority for your organisation", text)
        app.selectbox(key="importance_").set_value("Low").run()
        self.assertClean(app)
        text = " ".join([m.value for m in app.markdown] + [c.value for c in app.caption])
        self.assertIn("Flow severity Critical; the target's importance is Low, which gives 2 levels lower.", text)
        self.assertIn("in 38 and 40 of 48 cases; the earlier table, set by hand, in 26 and 24", text)

    def test_closing_an_attack_needs_a_reason_and_is_saved(self):
        app = self.flow_app(flows(["tcp"], ["DoS"]))
        app.button(key="integrated_triage_button").click().run()
        key = "0" * 16
        app.radio(key=f"says_{key}").set_value("normal")
        app.radio(key=f"action_{key}").set_value("close").run()
        self.assertIn("Take a second look", " ".join(w.value for w in app.warning))
        app.button(key="save_decision").click().run()
        self.assertIn("Write in a few words", app.error[-1].value)
        self.assertEqual(db_manager.DatabaseManager().get_flow_decisions(), [])
        app.text_input(key=f"reason_{key}").set_value("nightly backup job")
        app.button(key="save_decision").click().run()
        self.assertClean(app)
        saved = db_manager.DatabaseManager().get_flow_decisions()
        self.assertEqual([(r["analyst_says"], r["action"], r["reason"], r["tm_category"]) for r in saved], [("normal", "close", "nightly backup job", "Type-tcp")])
        self.assertIn("analyst_decision", [r["action"] for r in db_manager.DatabaseManager().get_audit_log()])
        self.assertIn("Saved:", " ".join(s.value for s in app.success))
        app = self.open("Incident History")
        self.assertClean(app)
        self.assertIn("nightly backup job", next(d.value for d in app.dataframe if "analyst says" in d.value.columns)["reason"].tolist())

    def test_every_reason_of_the_pipeline_has_words(self):
        from types import SimpleNamespace

        from app.views.network_flow_view import reason_words
        from src.pipeline.flow_triage import OTHER_NETWORK, FlowTriagePipeline

        stand_in = SimpleNamespace(tau_classifier=0.534, mapping_estimator=SimpleNamespace(tau_map=0.412))
        top = [{"id": "T1190", "name": "Exploit"}]
        for case in (("DoS", 0.3, top, 0.6), ("Normal", 0.9, [], None), ("DoS", 0.9, top, 0.2), ("DoS", 0.9, top, 0.6)):
            for reason in FlowTriagePipeline._decide(stand_in, *case)[1]:
                self.assertNotRegex(reason_words(reason), "[<>=]")
        self.assertEqual(reason_words("classifier 0.993 >= 0.534"), "The classifier is 99% sure of the type. It needs 53%.")
        self.assertEqual(reason_words("no verified ATT&CK candidate was retrieved"), "no verified ATT&CK candidate was retrieved")
        self.assertIn("a person decides", reason_words(OTHER_NETWORK))

    def test_a_file_from_another_network_gets_a_warning(self):
        def page():
            from types import SimpleNamespace

            import numpy as np
            import streamlit as st

            from app.views import network_flow_view as view

            view._load_network_check = lambda: (SimpleNamespace(unfamiliar=lambda f: np.full(len(f), st.session_state["odd"])), {"file_share": 0.3, "file_at_least": 3})
            st.session_state["foreign"] = view._render_network_check(st.session_state["frame"])

        for odd, rows, errors, captions in ((True, 4, 1, 2), (False, 4, 0, 1), (True, 2, 0, 0)):
            app = AppTest.from_function(page, default_timeout=60)
            app.session_state["odd"], app.session_state["frame"] = odd, flows(["tcp"] * rows, ["DoS"] * rows)
            app.run()
            self.assertClean(app)
            self.assertEqual((len(app.error), len(app.caption)), (errors, captions))
            self.assertEqual(app.session_state["foreign"], errors == 1)

    def test_ordinary_traffic_puts_the_unusual_flows_first(self):
        def page():
            import io
            from unittest import mock

            import numpy as np
            import pandas as pd
            import streamlit as st

            from app.views import network_flow_view as view

            rows = st.session_state["rows"]
            flows = pd.DataFrame({"proto": "tcp", "dur": np.linspace(.1, 2, rows), "spkts": 10, "dpkts": 9, "sbytes": np.arange(rows) + 500, "dbytes": 4000})
            file = io.BytesIO(flows.to_csv(index=False).encode())
            file.size = len(file.getvalue())
            alerts = pd.concat([flows.head(3), flows.head(1).assign(sbytes=9e8, spkts=1e6)], ignore_index=True)
            with mock.patch.object(view.ordinary_traffic, "ready", lambda: True), mock.patch.object(view.st, "file_uploader", lambda *a, **k: file), \
                    mock.patch.object(view.ordinary_traffic, "how_unusual", lambda ordinary, part: ((part["sbytes"] > 1e8).to_numpy(float), 0.5)):
                view._render_ordinary_traffic(alerts)

        for rows, errors in ((600, 0), (50, 1)):
            app = AppTest.from_function(page, default_timeout=60)
            app.session_state["rows"] = rows
            app.run()
            app.button(key="ordinary_button").click().run()
            self.assertClean(app)
            self.assertEqual((len(app.error), len(app.success)), (errors, 1 - errors))
            if not errors:
                self.assertEqual(app.dataframe[0].value["row"].tolist()[0], 4)  # the odd flow is the fourth of the file
                self.assertIn("1 of 4 flows stand out", app.success[0].value)

    def test_the_warning_reaches_the_pipeline(self):
        said = lambda: " ".join(m.value for m in [*app.markdown, *app.warning, *app.info, *app.error, *app.caption, *app.success])  # noqa: E731
        app = self.flow_app(flows(["tcp"], ["DoS"]))
        app.button(key="integrated_triage_button").click().run()
        self.assertIn("low confidence", said())
        app.session_state["foreign"] = True
        app.run()
        self.assertEqual(len(app.metric), 0)  # the earlier report was made without the warning, so it is not shown any more
        app.button(key="integrated_triage_button").click().run()
        self.assertClean(app)
        self.assertIn("another network", said())

    def test_diagnostics_tab_without_the_original_model(self):
        def page():
            from unittest import mock

            import pandas as pd

            from app.views import network_flow_view

            with mock.patch.object(network_flow_view, "_load_classifier", side_effect=FileNotFoundError("no model")):
                network_flow_view._render_classifier_diagnostics(pd.DataFrame({"proto": ["tcp"]}))

        app = AppTest.from_function(page, default_timeout=60).run()
        self.assertClean(app)
        self.assertIn("Triage does not need it", app.info[0].value)
        self.assertFalse(app.error)

    def test_report_is_not_shown_for_another_file(self):
        app = self.flow_app(flows(["tcp", "udp"], ["DoS", "DoS"]))
        app.button(key="integrated_triage_button").click().run()
        self.assertClean(app)
        self.assertIn("Type-tcp", [m.value for m in app.metric])
        app.session_state["frame"] = flows(["icmp", "udp"], ["DoS", "DoS"])  # same position, different flow
        app.run()
        self.assertEqual(len(app.metric), 0)

    def test_bad_values_in_an_uploaded_file_do_not_crash_the_page(self):
        frame = flows(["tcp"], ["DoS"]).astype({"sbytes": object, "dbytes": object})
        frame.loc[0, ["sbytes", "dbytes"]] = ["abc", None]
        self.assertClean(self.flow_app(frame))

    def test_delete_needs_confirmation_and_removes_one_record(self):
        keep, drop = self.save("keep", "failed login"), self.save("drop", "failed login")
        app = AppTest.from_function(history_page, default_timeout=60)
        app.session_state["wanted"] = drop
        app.run()
        self.assertClean(app)
        self.assertTrue(app.button(key="delete_incident").disabled)
        app.checkbox(key=f"confirm_delete_{drop}").check().run()
        app.button(key="delete_incident").click().run()
        self.assertClean(app)
        self.assertEqual([i["incident_id"] for i in db_manager.DatabaseManager().get_all_incidents()], [keep])

    def test_filter_moves_the_selection_and_limits_the_batch(self):
        app = self.flow_app(flows(["tcp", "udp", "icmp"], ["DoS", "Worms", "Worms"]))
        app.session_state["flow_kind_filter"] = ["Worms"]
        app.run()
        self.assertEqual(app.selectbox(key="integrated_flow_row").value, 1)
        app.button(key="batch_triage_button").click().run()
        app.run()  # results stay after another click
        self.assertClean(app)
        batch = next(d.value for d in app.dataframe if "decision" in d.value.columns)
        self.assertEqual(list(batch["attack type"]), ["Type-udp", "Type-icmp"])


class Backend(unittest.TestCase):
    def test_severity_comparison_uses_the_classifier_of_the_app(self):
        """The Severity section and the report take these numbers from the same file."""
        from app.views import data
        rows = data.severity_rows(data.load(data.SEVERITY_SETTINGS)).set_index("settings")
        self.assertEqual([round(rows.loc[name, "macro-F1"], 3) for name in (data.SEVERITY_NOW, "R(x), learned weights", "R(x), starting weights")], [0.757, 0.636, 0.223])
        self.assertEqual(rows.loc[data.SEVERITY_NOW, "serious alerts caught"], 42)
        self.assertEqual(rows.loc["R(x), learned weights", "false High alerts"], 12)

    def test_commands_are_extracted(self):
        found = LogTriageParser.extract_iocs(
            "parent=WINWORD.EXE CommandLine: powershell.exe -enc AAAA\nuser ran cmd.exe /c whoami\nsh -c is not listed alone\n"
            "run /bin/sh -c 'id'\nPowerShell was mentioned in a ticket").commands
        self.assertEqual(found, ["powershell.exe -enc AAAA", "cmd.exe /c whoami", "/bin/sh -c 'id'"])

    def test_one_damaged_record_does_not_hide_the_others(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / "x.db"
            database = db_manager.DatabaseManager(path)
            for title in ("good", "damaged"):
                database.save_incident(LogTriageParser.analyze_offline(title, "Other", "Other", "failed login"))
            damaged = next(i["incident_id"] for i in database.get_all_incidents() if i["title"] == "damaged")  # titles are encrypted
            connection = sqlite3.connect(path)
            with connection:
                connection.execute("UPDATE incidents SET iocs = '{broken' WHERE incident_id = ?", (damaged,))
            connection.close()
            with mock.patch("builtins.print"):
                self.assertEqual([i["title"] for i in database.get_all_incidents()], ["good"])

    def test_embedding_cache_reuses_and_repairs(self):
        class Encoder:
            calls = 0

            def encode(self, documents, **options):
                self.calls += 1
                return np.eye(len(documents), 4, dtype="float32")

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(mitre_retrieval, "EMBEDDING_CACHE_DIR", Path(folder)):
            path = mitre_retrieval._embedding_cache_path(["a", "b"], "model", "r1")
            self.assertNotEqual(path, mitre_retrieval._embedding_cache_path(["a", "c"], "model", "r1"))
            self.assertNotEqual(path, mitre_retrieval._embedding_cache_path(["a", "b"], "model", "r2"))
            encoder = Encoder()
            first = mitre_retrieval._encode_corpus(encoder, ["a", "b"], path)
            np.testing.assert_array_equal(first, mitre_retrieval._encode_corpus(encoder, ["a", "b"], path))
            self.assertEqual(encoder.calls, 1)
            path.write_bytes(b"damaged")
            np.testing.assert_array_equal(first, mitre_retrieval._encode_corpus(encoder, ["a", "b"], path))
            self.assertEqual(encoder.calls, 2)
            self.assertEqual([p.name for p in Path(folder).iterdir()], [path.name])


if __name__ == "__main__":
    unittest.main()
