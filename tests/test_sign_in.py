"""Sign-in is on by default (point 53 of the guide's review): first administrator only from the computer, lockout, idle timeout."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from src.database import db_manager
from src.security import access

ROOT = Path(__file__).resolve().parents[1]
PAGE = f"""
import sys
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'app')!r}]
import streamlit as st
from views.access import current_user, sign_in_gate
sign_in_gate()
st.write("PAGE OPEN as " + current_user()["username"])
"""


class TestSignInGate(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.users = Path(self.folder.name) / "users.json"
        self.patches = [mock.patch.dict(os.environ, {"TRIAGEMIND_SIGN_IN": "on", "TRIAGEMIND_USERS_FILE": str(self.users),
                                                     "TRIAGEMIND_DB_KEY_FILE": str(Path(self.folder.name) / "key")}),
                        mock.patch.object(db_manager, "DEFAULT_DB_PATH", Path(self.folder.name) / "t.db"),
                        mock.patch.object(access, "ITERATIONS", 1000)]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.folder.cleanup()

    def page(self):
        return AppTest.from_string(PAGE, default_timeout=60)

    @staticmethod
    def text(app):
        return " ".join(str(e.value) for kind in ("markdown", "error", "info", "code") for e in getattr(app, kind))

    def sign_in(self, app, name, password):
        app.text_input[0].input(name)
        app.text_input[1].input(password)
        app.button[0].click()
        return app.run()

    def test_on_by_default_and_without_users_only_the_setup_steps_show(self):
        os.environ.pop("TRIAGEMIND_SIGN_IN")
        self.assertTrue(access.sign_in_required())
        app = self.page().run()
        self.assertIn("no user yet", self.text(app))
        self.assertIn("manage_users.py add", self.text(app))
        self.assertNotIn("PAGE OPEN", self.text(app))
        self.assertEqual(len(app.text_input), 0)  # nobody can create the administrator through the page

    def test_switching_off_on_purpose_gives_the_local_user(self):
        for value in ("off", "0", "false", "NO"):
            with mock.patch.dict(os.environ, {"TRIAGEMIND_SIGN_IN": value}):
                self.assertFalse(access.sign_in_required())
                self.assertIn("PAGE OPEN as local user", self.text(self.page().run()))

    def test_wrong_password_is_refused_and_the_right_one_opens_the_page(self):
        access.save_user("ana", "analyst password", "analyst", self.users)
        app = self.page().run()
        self.assertNotIn("PAGE OPEN", self.text(app))
        app = self.sign_in(app, "ana", "not the password")
        self.assertIn("wrong", self.text(app))
        app = self.sign_in(app, "ana", "analyst password")
        self.assertIn("PAGE OPEN as ana", self.text(app))
        actions = [row["action"] for row in db_manager.DatabaseManager().get_audit_log()]
        self.assertEqual(actions[:2], ["sign_in", "sign_in_failed"])

    def test_five_wrong_passwords_lock_the_name(self):
        access.save_user("ana", "analyst password", "analyst", self.users)
        app = self.page().run()
        for _ in range(access.MAX_FAILURES):
            app = self.sign_in(app, "ana", "not the password")
        app = self.sign_in(app, "ana", "analyst password")
        self.assertIn("Too many wrong passwords", self.text(app))
        self.assertNotIn("PAGE OPEN", self.text(app))
        self.assertEqual(db_manager.DatabaseManager().get_audit_log()[0]["action"], "sign_in_locked")

    def test_idle_session_and_changed_role_end_the_session(self):
        access.save_user("ana", "analyst password", "analyst", self.users)
        app = self.sign_in(self.page().run(), "ana", "analyst password")
        self.assertIn("PAGE OPEN as ana", self.text(app))
        app.session_state["tm_seen"] = time.time() - access.IDLE_MINUTES * 60 - 5
        app = app.run()
        self.assertIn("without use", self.text(app))
        self.assertNotIn("PAGE OPEN", self.text(app))
        app = self.sign_in(app, "ana", "analyst password")
        access.save_user("ana", "analyst password", "viewer", self.users)
        app = app.run()
        self.assertIn("changed or removed", self.text(app))
        self.assertNotIn("PAGE OPEN", self.text(app))


if __name__ == "__main__":
    unittest.main()
