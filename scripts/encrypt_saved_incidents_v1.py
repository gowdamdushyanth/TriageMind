"""Encrypt the incidents saved before encryption at rest existed, or turn them back into plain text (23 Dec 2026).

The app encrypts every incident it saves (src/security/storage_crypto.py). Rows saved earlier are plain text; this script
encrypts them in one transaction. Before it commits, it decrypts every new value and checks that it equals the old one, so a
failure changes nothing. Afterwards it runs VACUUM, because SQLite keeps old pages in the file, and they would still hold the
plain text. The audit log is not touched.

Usage: python scripts/encrypt_saved_incidents_v1.py [--database PATH] [--decrypt]
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.database.db_manager import DEFAULT_DB_PATH, ENCRYPTED_FIELDS  # noqa: E402
from src.security.storage_crypto import decrypt, encrypt, is_encrypted, key_file  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--decrypt", action="store_true", help="turn encrypted rows back into plain text")
    arguments = parser.parse_args()
    if not arguments.database.is_file():
        raise SystemExit(f"No database at {arguments.database}")
    connection = sqlite3.connect(arguments.database)
    connection.row_factory = sqlite3.Row
    changed = rows = 0
    try:
        with connection:
            for row in connection.execute(f"SELECT incident_id, {', '.join(ENCRYPTED_FIELDS)} FROM incidents").fetchall():
                rows += 1
                updates = {}
                for field in ENCRYPTED_FIELDS:
                    value = row[field]
                    if arguments.decrypt and is_encrypted(value):
                        updates[field] = decrypt(value)
                    elif not arguments.decrypt and not is_encrypted(value):
                        updates[field] = encrypt(value)
                        if decrypt(updates[field]) != value:
                            raise RuntimeError(f"{row['incident_id']}: {field} does not decrypt to the saved text")
                if updates:
                    changed += 1
                    connection.execute(f"UPDATE incidents SET {', '.join(f'{f} = ?' for f in updates)} WHERE incident_id = ?",
                                       [*updates.values(), row["incident_id"]])
        connection.execute("VACUUM")
    finally:
        connection.close()
    state = "plain text" if arguments.decrypt else f"encrypted (key: {'TRIAGEMIND_DB_KEY' if os.environ.get('TRIAGEMIND_DB_KEY') else key_file()})"
    print(f"{changed} of {rows} incidents changed; all are now {state}.")


if __name__ == "__main__":
    main()
