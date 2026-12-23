"""Tests that save incidents use a throw-away encryption key, never the user's own key (~/.triagemind/db.key)."""

import os
import tempfile
from pathlib import Path

_folder = tempfile.TemporaryDirectory(prefix="triagemind_test_key_")
if not os.environ.get("TRIAGEMIND_DB_KEY"):
    os.environ["TRIAGEMIND_DB_KEY_FILE"] = str(Path(_folder.name) / "db.key")
