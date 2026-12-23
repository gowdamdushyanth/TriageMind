"""Add or list the users of the optional sign-in (src/security/access.py). The password is asked for, never passed as an argument.

Usage: python scripts/manage_users.py add <user name> <viewer|analyst|admin>
       python scripts/manage_users.py list
Sign-in turns on as soon as data/users.json exists. Delete that file to turn it off again.
"""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.security.access import USERS_FILE, load_users, save_user  # noqa: E402


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "list":
        for name, record in sorted(load_users().items()):
            print(f"{name:24s} {record['role']}")
        return
    if len(sys.argv) != 4 or sys.argv[1] != "add":
        raise SystemExit(__doc__)
    name, role = sys.argv[2], sys.argv[3]
    password = getpass.getpass(f"Password for {name} (at least 10 characters): ")
    if password != getpass.getpass("The same password again: "):
        raise SystemExit("The two passwords differ.")
    save_user(name, password, role)
    print(f"Saved {name} as {role} in {USERS_FILE.relative_to(ROOT)}. Sign-in is now on.")


if __name__ == "__main__":
    main()
