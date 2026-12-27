"""Sign-in with three roles (added 22 Dec 2026; on by default since 23 Dec 2026, point 53 of the guide's review).

Every visitor must sign in, and each role may do only what is listed in PERMISSIONS:
  viewer    read dashboards, results and saved incidents
  analyst   also triage flows and incidents, approve a Gemini run, save incidents
  admin     also delete incidents and read the audit log
Users live in data/users.json (not in git). The first administrator is created on the computer itself with
scripts/manage_users.py, never through the web page, so nobody who reaches the page first can make themselves administrator.
Until a user exists the app shows only how to create one.
Passwords are stored as PBKDF2-HMAC-SHA256 hashes with a random salt (OWASP Password Storage Cheat Sheet); the password itself
is never stored or logged. After MAX_FAILURES wrong passwords for one name within LOCKOUT_MINUTES that name is locked for the
rest of that time, and a session ends after IDLE_MINUTES without use.
Sign-in can be switched off only on purpose, for a single-user demo on one computer: start the app with TRIAGEMIND_SIGN_IN=off.
The person at the computer is then the "local user" with every permission, and the sidebar says so.
Limits: users are local to this file. There is no link to a company directory (LDAP, Active Directory, single sign-on) and no
second factor; a SOC would put the app behind its own sign-in service for that.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
USERS_FILE = PROJECT_ROOT / "data" / "users.json"
ROLES = ("viewer", "analyst", "admin")
PERMISSIONS = {
    "view": {"viewer", "analyst", "admin"},
    "triage": {"analyst", "admin"},
    "use_llm": {"analyst", "admin"},
    "save_incident": {"analyst", "admin"},
    "delete_incident": {"admin"},
    "read_audit_log": {"admin"},
}
ITERATIONS = 600_000
LOCAL_USER = {"username": "local user", "role": "admin", "sign_in": "off"}
MAX_FAILURES, LOCKOUT_MINUTES, IDLE_MINUTES = 5, 15, 30


def sign_in_required() -> bool:
    """On unless the app was started with TRIAGEMIND_SIGN_IN=off (or 0, false, no)."""
    return os.environ.get("TRIAGEMIND_SIGN_IN", "on").strip().lower() not in ("off", "0", "false", "no")


def hash_password(password: str, salt: bytes | None = None, iterations: int = ITERATIONS) -> dict[str, Any]:
    if not isinstance(password, str) or len(password) < 10:
        raise ValueError("A password needs at least 10 characters.")
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return {"salt": salt.hex(), "hash": digest.hex(), "iterations": iterations}


def verify_password(password: str, record: dict[str, Any]) -> bool:
    try:
        digest = hashlib.pbkdf2_hmac("sha256", str(password).encode("utf-8"), bytes.fromhex(record["salt"]), int(record["iterations"]))
        return hmac.compare_digest(digest.hex(), str(record["hash"]))
    except (KeyError, TypeError, ValueError):
        return False


def users_file(path: Path | None = None) -> Path:
    """Where the users are: ``path``, else TRIAGEMIND_USERS_FILE, else data/users.json. The app and manage_users.py use the same place."""
    return Path(path or os.environ.get("TRIAGEMIND_USERS_FILE") or USERS_FILE)


def load_users(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """The users file, or {} when there is none yet. A damaged file is refused rather than ignored."""
    path = users_file(path)
    if not path.is_file():
        return {}
    users = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(users, dict) or any(not isinstance(u, dict) or u.get("role") not in ROLES for u in users.values()):
        raise ValueError(f"{path.name} is damaged: every user needs a role out of {', '.join(ROLES)}.")
    return users


def save_user(username: str, password: str, role: str, path: Path | None = None) -> None:
    if role not in ROLES:
        raise ValueError(f"The role must be one of {', '.join(ROLES)}.")
    username = str(username).strip()
    if not username or len(username) > 64 or not username.replace("_", "").replace("-", "").replace(".", "").isalnum():
        raise ValueError("A user name has 1 to 64 letters, digits, '.', '_' or '-'.")
    path = users_file(path)
    users = load_users(path)
    users[username] = {"role": role, **hash_password(password)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(users, indent=2), encoding="utf-8")


def authenticate(username: str, password: str, users: dict[str, dict[str, Any]]) -> dict[str, str] | None:
    record = users.get(str(username).strip())
    if record is None:
        verify_password(password, {"salt": "00" * 16, "hash": "", "iterations": ITERATIONS})  # same time for unknown names
        return None
    return {"username": str(username).strip(), "role": record["role"], "sign_in": "on"} if verify_password(password, record) else None


def allowed(user: dict[str, str] | None, permission: str) -> bool:
    if permission not in PERMISSIONS:
        raise ValueError(f"Unknown permission {permission!r}")
    return bool(user) and user.get("role") in PERMISSIONS[permission]
