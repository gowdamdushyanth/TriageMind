"""Encryption of saved incident records at rest (added 23 Dec 2026; asked by the project guide, point 54).

The text of every saved incident (title, summary, evidence, hypotheses, ATT&CK mappings, actions, limitations, raw logs and
indicators) is encrypted before it is written to SQLite, with Fernet from the cryptography library: AES-128 in CBC mode with an
HMAC-SHA256 tag, so a changed record is refused rather than read. The identifier, category, log source, severity, confidence,
time and demo flag stay readable so that the list can be sorted without the key.

The key is read from, in this order:
  TRIAGEMIND_DB_KEY        a Fernet key (for a server that keeps secrets in its environment)
  TRIAGEMIND_DB_KEY_FILE   a file that holds one
  ~/.triagemind/db.key     the default, created with a random key the first time a record is written (owner-only on Linux and
                           macOS; on Windows the user profile's own permissions apply)
The key is kept outside the project folder on purpose: a copied database file or a zipped project holds no readable incident.
What it does not protect against: someone who can read the user's profile or run code as that user can read the key too.
Losing the key loses the saved incidents; scripts/encrypt_saved_incidents_v1.py --decrypt turns them back into plain text.
Rows saved before this change are plain text and are still read; that script encrypts them.
"""

from __future__ import annotations

import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

PREFIX = "enc1:"
DEFAULT_KEY_FILE = Path.home() / ".triagemind" / "db.key"


def key_file() -> Path:
    return Path(os.environ.get("TRIAGEMIND_DB_KEY_FILE") or DEFAULT_KEY_FILE)


def _fernet(create: bool) -> Fernet | None:
    if os.environ.get("TRIAGEMIND_DB_KEY"):
        return Fernet(os.environ["TRIAGEMIND_DB_KEY"].strip().encode("ascii"))
    path = key_file()
    if not path.is_file():
        if not create:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # never overwrites an existing key
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(Fernet.generate_key())
    return Fernet(path.read_bytes().strip())


def is_encrypted(value: object) -> bool:
    return isinstance(value, str) and value.startswith(PREFIX)


def encrypt(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"only text is encrypted, not {type(text).__name__}")
    return PREFIX + _fernet(create=True).encrypt(text.encode("utf-8")).decode("ascii")


def decrypt(value: str) -> str:
    """The plain text. A value without the prefix was saved before encryption and is returned as it is."""
    if not is_encrypted(value):
        return value
    fernet = _fernet(create=False)
    if fernet is None:
        raise ValueError(f"this record is encrypted, but there is no key ({key_file()} is missing)")
    try:
        return fernet.decrypt(value[len(PREFIX):].encode("ascii")).decode("utf-8")
    except InvalidToken as error:
        raise ValueError("this record cannot be decrypted: wrong key, or the record was changed") from error
