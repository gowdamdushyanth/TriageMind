"""Optional sign-in with three roles (added 22 Dec 2026).

Sign-in is OFF until a users file exists (data/users.json, not in git; create it with scripts/manage_users.py). Then every
visitor must sign in, and each role may do only what is listed in PERMISSIONS:
  viewer    read dashboards, results and saved incidents
  analyst   also triage flows and incidents, approve a Gemini run, save incidents
  admin     also delete incidents and read the audit log
Passwords are stored as PBKDF2-HMAC-SHA256 hashes with a random salt (OWASP Password Storage Cheat Sheet); the password itself
is never stored or logged. With sign-in off the app behaves as before for the one person at the computer ("local user", admin).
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


def load_users(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """The users file, or {} when sign-in is off. A damaged file is refused rather than ignored."""
    path = Path(path or os.environ.get("TRIAGEMIND_USERS_FILE") or USERS_FILE)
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
    path = Path(path or USERS_FILE)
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
