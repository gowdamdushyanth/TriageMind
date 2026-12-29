"""Ordinary traffic and 20 answers learned together for an unknown network (guide's point 47). Uses made-up flows."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.database import db_manager  # noqa: E402
from src.pipeline import joined_detector as j  # noqa: E402


def traffic(ordinary: int, attacks: int, seed: int = 0, counts: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Ordinary web traffic and a flood that sends many small packets."""
    rng, n = np.random.default_rng(seed), ordinary + attacks
    bad = np.arange(n) >= ordinary
    packets = np.where(bad, rng.integers(200, 400, n), rng.integers(4, 40, n))
    frame = pd.DataFrame({"proto": np.where(bad, "UDP", "tcp"), "dur": rng.random(n) + 0.1, "spkts": packets, "dpkts": np.where(bad, 0, packets - 1), "sbytes": packets * 60, "dbytes": np.where(bad, 0, packets * 500)})
    if counts:
        for name in j.COUNTS:
            frame[name] = np.where(bad, 40, 2)
    return frame, bad


class JoinedDetector(unittest.TestCase):
    def test_finds_the_attacks_with_twenty_answers(self):
        ordinary, (flows, bad) = j.recording(traffic(700, 0, 1)[0]), traffic(150, 50, 2)
        flows = j.with_counts(flows)
        rows = j.flows_to_ask(ordinary, flows)
        self.assertEqual((len(rows), len(set(rows))), (j.ANSWERS, j.ANSWERS))
        chance = j.attack_chances(ordinary, flows, {r: bool(bad[r]) for r in rows})
        self.assertGreater(roc_auc_score(bad, chance), 0.99)
        np.testing.assert_array_equal(chance, j.attack_chances(ordinary, flows, {r: bool(bad[r]) for r in rows}))

    def test_the_limit_is_learned_and_never_above_one_half(self):
        ordinary, (flows, bad) = j.recording(traffic(700, 0, 1)[0]), traffic(150, 50, 2)
        flows = j.with_counts(flows)
        answers = {r: bool(bad[r]) for r in j.flows_to_ask(ordinary, flows)}
        limit, chance = j.attack_limit(ordinary, flows, answers), j.attack_chances(ordinary, flows, answers)
        self.assertTrue(0 <= limit <= 0.5)
        marked = j.marks(chance, limit)
        self.assertGreater(marked[bad].mean(), 0.95)
        self.assertLess(marked[~bad].mean(), 0.05)
        self.assertEqual(limit, j.attack_limit(ordinary, flows, answers))
        self.assertEqual(j.marks(np.array([0.4, 0.5, 0.6]), 0.5).tolist(), [False, True, True])  # as before the learned limit
        self.assertEqual(j.marks(np.array([0.0, 0.1]), 0.0).tolist(), [False, True])  # a chance of 0 is never marked

    def test_the_saved_result_of_the_limit_and_the_counts(self):
        folder = ROOT / "results/better_new_network_v1"
        choice, test, app = (json.loads((folder / f"{n}.json").read_text(encoding="utf-8")) for n in ("choice", "test", "app"))
        self.assertEqual((choice["way"], choice["limit"], test["adopt_way"], test["adopt_limit"]), ("add", "low", True, True))
        for row in app["app"]:
            tested = test["mean"][row["network"]]
            self.assertEqual((row["attacks marked"], row["ordinary marked"]), (tested["attacks low"], tested["ordinary low"]))
        home = app["app"][1]
        self.assertEqual([round(home[n], 2) for n in ("attacks marked", "alone auc with counts", "alone attacks above with counts")], [0.91, 0.80, 0.0])  # the numbers on the page

    def test_without_an_attack_among_the_answers_nothing_is_learned(self):
        ordinary, flows = j.recording(traffic(700, 0, 1)[0]), j.with_counts(traffic(60, 0, 2)[0])
        self.assertIsNone(j.attack_chances(ordinary, flows, dict.fromkeys(j.flows_to_ask(ordinary, flows), False)))
        self.assertEqual(len(j.attack_chances(ordinary, flows, dict.fromkeys(range(20), True))), 60)  # only attacks: the recording is the other side

    def test_the_counts_are_used_only_if_every_flow_has_them(self):
        full, _ = traffic(700, 0, 1, counts=True)
        self.assertEqual(list(j.with_counts(full).columns), ["proto", "dur", "spkts", "dpkts", "sbytes", "dbytes", *j.COUNTS])
        self.assertTrue(j.has_counts(full, full))
        self.assertFalse(j.has_counts(full, traffic(5, 0)[0]))
        for broken in (full.drop(columns="ct_src_ltm"), full.assign(ct_src_ltm=["x"] + [1] * 699)):
            self.assertEqual(j.with_counts(broken).shape[1], 6)

    def test_a_short_recording_is_refused(self):
        with self.assertRaisesRegex(ValueError, "different usable flows"):
            j.recording(traffic(100, 0)[0])

    def test_the_saved_result(self):
        saved = json.loads((ROOT / "results/joined_detector_v1/summary.json").read_text(encoding="utf-8"))
        table = saved["summary"]
        self.assertTrue(saved["adopted"])
        for setting in ("clean", "5% attacks inside"):
            self.assertEqual(max(table[setting], key=lambda way: table[setting][way]["mean"]), "joined")
            self.assertEqual(table[setting]["joined"]["captures_at_least_0.80"], len(saved["captures"]))
        numbers = [round(table[s][w]["lowest_capture"][1] if low else table[s][w]["mean"], 2) for w in ("joined", "ordinary", "joined six") for s, low in (("clean", 0), ("clean", 1), ("5% attacks inside", 0))]
        self.assertEqual(numbers, [0.98, 0.90, 0.97, 0.91, 0.77, 0.74, 0.95, 0.75, 0.94])  # the numbers in the app and in the module

    def test_the_page(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        for patch in (mock.patch.object(db_manager, "DEFAULT_DB_PATH", Path(folder.name) / "test.db"), mock.patch.dict(os.environ, {"TRIAGEMIND_SIGN_IN": "off"})):
            patch.start()
            self.addCleanup(patch.stop)

        def page():
            import io
            import sys
            from unittest import mock

            import streamlit as st

            from app.views import network_flow_view as view

            sys.path.insert(0, "tests")
            from test_joined_detector import traffic

            recording = traffic(700, 0, 1, counts=True)[0]
            file = io.BytesIO(recording.to_csv(index=False).encode())
            file.size = len(file.getvalue())
            alerts = traffic(150, 50, 2, counts=st.session_state["counts"])[0]
            with mock.patch.object(view.ordinary_traffic, "ready", lambda: True), mock.patch.object(view.st, "file_uploader", lambda *a, **k: file), \
                    mock.patch.object(view.ordinary_traffic, "how_unusual", lambda ordinary, part: ((part["proto"] == "udp").to_numpy(float), 0.5)):
                view._render_ordinary_traffic(alerts)

        for counts, words in ((True, "Both files hold the counts"), (False, "are not in both files")):
            app = AppTest.from_function(page, default_timeout=60)
            app.session_state["counts"] = counts
            app.run()
            app.button(key="ordinary_button").click().run()
            self.assertEqual(len(app.exception), 0, app.exception)
            self.assertTrue(app.button(key="joined_button").disabled)
            self.assertTrue(any(words in c.value for c in app.caption))
            key, _, alerts, rows = app.session_state["joined"]
            app.checkbox(key=f"joined_looked_{key}").check().run()
            app.button(key="joined_button").click().run()
            self.assertTrue(any("nothing new can be learned" in i.value for i in app.info))  # no box was ticked
            with mock.patch("streamlit.data_editor", side_effect=lambda t, **k: t.assign(attack=t["proto"] == "udp")):
                app.button(key="joined_button").click().run()
            self.assertEqual(len(app.exception), 0, app.exception)
            result = app.session_state["joined_result"][1]
            self.assertGreater(result.loc[result["proto"] == "udp", "marked"].mean(), 0.95)
            self.assertTrue(any("are marked as attacks" in m.value for m in app.success))


if __name__ == "__main__":
    unittest.main()
