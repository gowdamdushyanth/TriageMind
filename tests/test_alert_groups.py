"""Grouped review of alerts that look the same (pipeline v10)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from src.database import db_manager  # noqa: E402
from src.pipeline.alert_groups import OPEN, ReviewQueue, decide, group_numbers, next_step, size_class, to_open  # noqa: E402


def flows(n: int, **changes) -> pd.DataFrame:
    return pd.DataFrame({"proto": ["tcp"] * n, "service": ["http"] * n, "state": ["FIN"] * n, "sbytes": [1000] * n, "dbytes": [500] * n} | changes)


def review_page() -> None:
    """The grouped review alone, with 30 alerts of one group and one other alert."""
    import numpy as np
    import pandas as pd
    import streamlit as st

    from app.views import network_flow_view as view

    if "group_review" not in st.session_state:
        flows = pd.DataFrame({"proto": "tcp", "service": ["http"] * 30 + ["dns"], "state": "FIN", "dur": 1.0, "spkts": 3, "dpkts": 2, "sbytes": 1000, "dbytes": 500})
        said = pd.DataFrame({"flow": [str(i) for i in range(31)], "attack type": "DoS", "severity": ["Low"] * 30 + ["High"], "decision": view.ABSTENTION_MESSAGE})
        view._start_group_review(flows, said, np.linspace(0, 1, 31))
    view._render_group_review()


class TestPage(unittest.TestCase):
    def setUp(self):  # the page writes to the audit log: never to the real one
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        for patch in (mock.patch.object(db_manager, "DEFAULT_DB_PATH", Path(folder.name) / "test.db"), mock.patch.dict(os.environ, {"TRIAGEMIND_SIGN_IN": "off"})):
            patch.start()
            self.addCleanup(patch.stop)

    def test_an_analyst_can_work_through_the_groups(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(review_page, default_timeout=60).run()
        self.assertIn("1 alert", app.markdown[1].value)  # the High alert comes first
        app.button[0].click().run()
        self.assertIn("Choose one of the three answers", app.error[0].value)
        app.radio[0].set_value("None shown is an attack").run()
        app.button[0].click().run()
        self.assertIn("30 alerts", app.markdown[1].value)
        app.radio[0].set_value("All shown are attacks").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("All 31 alerts have an answer: 30 attacks and 1 others. You opened 11 of them (35%).", app.success[0].value)


class TestGroups(unittest.TestCase):
    def test_only_alike_alerts_share_a_group(self):
        self.assertEqual(size_class(pd.Series([0, 1, 2, 3, 6, 7])).tolist(), [0, 1, 1, 2, 2, 3])
        table = flows(5, service=["http", "HTTP ", "dns", "http", "http"], sbytes=[1000, 1010, 1000, 5000, 1000])
        self.assertEqual(group_numbers(table, ["DoS", "DoS", "DoS", "DoS", "Worms"]).tolist(), [0, 0, 1, 2, 3])

    def test_a_sample_covers_the_whole_order(self):
        chance = np.arange(100) / 100
        self.assertEqual(to_open(np.arange(100), chance)[[0, -1]].tolist(), [0, 99])
        self.assertEqual((len(to_open(np.arange(100), chance)), len(to_open(np.arange(4), chance))), (OPEN, 4))

    def test_nothing_is_closed_without_a_look(self):
        group, chance = np.arange(50), np.linspace(0, 1, 50)
        sample = {int(a): False for a in to_open(group, chance)}
        step, rest = next_step(group, chance, sample)
        self.assertEqual((step, len(rest[0])), ("open", 50 - OPEN))
        self.assertEqual(next_step(group, chance, sample, close_unopened=True)[0], "done")  # the first version, kept for its test
        self.assertEqual(next_step(group, chance, dict.fromkeys(sample, True))[0], "done")
        self.assertEqual(sum(decide(group, dict.fromkeys(sample, True)).values()), 50)

    def test_the_queue_never_closes_an_attack_and_gives_every_alert_an_answer(self):
        rng = np.random.default_rng(3)
        table = flows(400, service=rng.choice(["http", "dns", "ftp"], 400), sbytes=rng.integers(1, 4000, 400))
        truth = rng.random(400) < np.where(table.service == "http", 1.0, np.where(table.service == "dns", 0.0, 0.7))
        queue = ReviewQueue(table, ["DoS"] * 400, rng.random(400), urgency=table.service == "ftp")
        first = queue.next()[0]
        self.assertEqual(set(table.service.iloc[first]), {"ftp"})  # the urgent groups come first
        while (step := queue.next()) is not None:
            self.assertTrue(all(int(a) not in queue.answers for a in step[1]))
            queue.answer({int(a): truth[a] for a in step[1]})
        self.assertEqual((sorted(queue.decided), queue.left()), (list(range(400)), 0))
        self.assertFalse([a for a in range(400) if truth[a] and not queue.decided[a]])
        self.assertTrue(all(a in queue.answers for a, attack in queue.decided.items() if not attack))
        self.assertLess(len(queue.answers), 400)

    def test_an_empty_queue_is_finished(self):
        self.assertIsNone(ReviewQueue(flows(0), [], []).next())

    def test_the_saved_test_supports_the_offer(self):
        first, second = (json.loads((ROOT / f"results/alert_groups_v{n}/summary.json").read_text(encoding="utf-8")) for n in (1, 2))
        self.assertGreater(first["grouped_queue"]["attacks_closed_by_mistake"], 0)  # why version 1 is not offered
        self.assertEqual((second["grouped_queue"]["attacks_closed_by_mistake"], second["offered_in_the_app"]), (0, True))
        self.assertEqual(second["most_opened_per_group"], OPEN)


if __name__ == "__main__":
    unittest.main()
