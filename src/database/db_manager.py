"""
SQLite database manager for Triage Mind.

Stores and retrieves incident reports locally.
Uses Python's built-in sqlite3 module. The text of each incident is encrypted at rest (src/security/storage_crypto.py).
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from src.security.storage_crypto import decrypt, encrypt
from src.triage.models import TriageReport


# Project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Database location: TriageMind/data/triage_mind.db
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "triage_mind.db"

# Columns whose text is encrypted at rest. The others (identifier, category, log source, severity, confidence, time, demo
# flag) stay readable so that the list can be sorted and counted without the key.
ENCRYPTED_FIELDS = ("title", "summary", "observed_evidence", "ai_hypotheses", "mitre_mappings", "recommended_actions",
                    "limitations", "raw_logs", "iocs")


class DatabaseManager:
    """Handles persistent storage of incident triage reports."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH

        # Create the parent directory if it does not exist.
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._initialize_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Create a database connection with dictionary-like rows."""
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Commit/roll back and always close a short-lived SQLite connection."""
        connection = self._get_connection()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize_db(self) -> None:
        """Create the incidents table if it does not already exist."""

        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    log_source TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence_score REAL NOT NULL,
                    summary TEXT NOT NULL,
                    observed_evidence TEXT NOT NULL,
                    ai_hypotheses TEXT NOT NULL,
                    mitre_mappings TEXT NOT NULL,
                    recommended_actions TEXT NOT NULL,
                    limitations TEXT NOT NULL,
                    raw_logs TEXT NOT NULL,
                    iocs TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    is_demo_mode INTEGER NOT NULL
                )
                """
            )

    def save_incident(self, report: TriageReport) -> bool:
        """Save an incident report. Return False if saving fails."""

        iocs_data = {
            "ipv4_addresses": report.iocs.ipv4_addresses,
            "domains": report.iocs.domains,
            "file_hashes": report.iocs.file_hashes,
            "commands": report.iocs.commands,
        }

        try:
            values = (
                report.incident_id,
                encrypt(report.title),
                report.category,
                report.log_source,
                report.severity,
                report.confidence_score,
                encrypt(report.summary),
                encrypt(json.dumps(report.observed_evidence)),
                encrypt(json.dumps(report.ai_hypotheses)),
                encrypt(json.dumps(report.mitre_mappings)),
                encrypt(json.dumps(report.recommended_actions)),
                encrypt(json.dumps(report.limitations)),
                encrypt(report.raw_logs),
                encrypt(json.dumps(iocs_data)),
                report.created_at,
                int(report.is_demo_mode),
            )
            with self._connection() as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO incidents (
                        incident_id, title, category, log_source,
                        severity, confidence_score, summary,
                        observed_evidence, ai_hypotheses,
                        mitre_mappings, recommended_actions,
                        limitations, raw_logs, iocs,
                        created_at, is_demo_mode
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values,
                )

            return True

        except (sqlite3.Error, TypeError, ValueError, OSError) as error:
            print(f"[DatabaseManager] Could not save incident: {error}")
            return False

    @staticmethod
    def _deserialize_incident(row: sqlite3.Row) -> dict[str, Any]:
        """Convert a database row into a Python dictionary."""

        incident = dict(row)
        for field_name in ENCRYPTED_FIELDS:
            incident[field_name] = decrypt(incident[field_name])

        json_fields = (
            "observed_evidence",
            "ai_hypotheses",
            "mitre_mappings",
            "recommended_actions",
            "limitations",
            "iocs",
        )

        for field_name in json_fields:
            incident[field_name] = json.loads(incident[field_name])

        incident["is_demo_mode"] = bool(incident["is_demo_mode"])

        return incident

    def get_all_incidents(self) -> list[dict[str, Any]]:
        """Return all saved incidents, newest first."""

        try:
            with self._connection() as connection:
                rows = connection.execute(
                    "SELECT * FROM incidents ORDER BY created_at DESC"
                ).fetchall()

        except sqlite3.Error as error:
            print(f"[DatabaseManager] Could not retrieve incidents: {error}")
            return []

        # One damaged record must not hide all the others.
        incidents = []
        for row in rows:
            try:
                incidents.append(self._deserialize_incident(row))
            except (TypeError, ValueError) as error:
                print(f"[DatabaseManager] Skipped unreadable incident {row['incident_id']}: {error}")
        return incidents

    def get_incident_by_id(
        self, incident_id: str
    ) -> dict[str, Any] | None:
        """Retrieve a single incident by its ID."""

        try:
            with self._connection() as connection:
                row = connection.execute(
                    "SELECT * FROM incidents WHERE incident_id = ?",
                    (incident_id,),
                ).fetchone()

            return self._deserialize_incident(row) if row else None

        except (sqlite3.Error, json.JSONDecodeError, TypeError, ValueError) as error:
            print(f"[DatabaseManager] Could not retrieve incident: {error}")
            return None

    def delete_incident(self, incident_id: str) -> bool:
        """Delete one incident by ID."""

        try:
            with self._connection() as connection:
                cursor = connection.execute(
                    "DELETE FROM incidents WHERE incident_id = ?",
                    (incident_id,),
                )

            return cursor.rowcount > 0

        except sqlite3.Error as error:
            print(f"[DatabaseManager] Could not delete incident: {error}")
            return False

    # ------------------------------------------------------------------
    # Audit log (added 22 Dec 2026): who did what, and when. Rows are only added, never changed or deleted by the app.
    AUDIT_ACTIONS = ("sign_in", "sign_in_failed", "sign_out", "flow_triage", "batch_triage", "llm_run_approved", "incident_analysis",
                     "incident_saved", "incident_deleted", "permission_denied", "sign_in_locked", "session_expired", "analyst_decision",
                     "machine_list_saved")

    def _initialize_audit(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                username TEXT NOT NULL,
                role TEXT NOT NULL,
                action TEXT NOT NULL,
                target TEXT NOT NULL,
                detail TEXT NOT NULL
            )
            """
        )

    def log_event(self, user: dict | None, action: str, target: str = "", detail: str = "") -> bool:
        """Add one row. ``detail`` is short text for a person; never put secrets, prompts or logs in it."""
        if action not in self.AUDIT_ACTIONS:
            raise ValueError(f"Unknown audit action {action!r}")
        user = user or {}
        try:
            with self._connection() as connection:
                self._initialize_audit(connection)
                connection.execute(
                    "INSERT INTO audit_log (created_at, username, role, action, target, detail) VALUES (?, ?, ?, ?, ?, ?)",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"), str(user.get("username", "unknown"))[:64],
                     str(user.get("role", "unknown"))[:16], action, str(target)[:200], str(detail)[:500]),
                )
            return True
        except sqlite3.Error as error:
            print(f"[DatabaseManager] Could not write the audit log: {error}")
            return False

    # ------------------------------------------------------------------
    # Decisions of the analyst on network alerts (added 27 Dec 2026). Like the audit log, rows are only added. The reason is encrypted.
    FLOW_DECISION_FIELDS = ("input_sha256", "flow_id", "tm_category", "tm_probability", "tm_severity", "tm_decision", "analyst_says", "action", "reason")

    def _initialize_flow_decisions(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS flow_decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                username TEXT NOT NULL,
                input_sha256 TEXT NOT NULL,
                flow_id TEXT NOT NULL,
                tm_category TEXT NOT NULL,
                tm_probability REAL NOT NULL,
                tm_severity TEXT NOT NULL,
                tm_decision TEXT NOT NULL,
                analyst_says TEXT NOT NULL,
                action TEXT NOT NULL,
                reason TEXT NOT NULL
            )
            """
        )

    def save_flow_decision(self, user: dict | None, decision: dict[str, Any]) -> bool:
        """Add what the analyst decided about one network alert, next to what TriageMind had said."""
        if set(decision) != set(self.FLOW_DECISION_FIELDS):
            raise ValueError(f"A decision needs exactly these fields: {', '.join(self.FLOW_DECISION_FIELDS)}")
        values = {**decision, "reason": encrypt(str(decision["reason"])[:1000]), "flow_id": str(decision["flow_id"])[:64]}
        try:
            with self._connection() as connection:
                self._initialize_flow_decisions(connection)
                connection.execute(
                    f"INSERT INTO flow_decisions (created_at, username, {', '.join(self.FLOW_DECISION_FIELDS)}) VALUES ({', '.join('?' * 11)})",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"), str((user or {}).get("username", "unknown"))[:64],
                     *(values[f] for f in self.FLOW_DECISION_FIELDS)))
            return True
        except (sqlite3.Error, TypeError, ValueError, OSError) as error:
            print(f"[DatabaseManager] Could not save the decision: {error}")
            return False

    def get_flow_decisions(self, input_sha256: str | None = None, limit: int = 1000) -> list[dict[str, Any]]:
        """The newest decisions first, for one flow or for all."""
        where, values = ("WHERE input_sha256 = ? ", (input_sha256,)) if input_sha256 else ("", ())
        try:
            with self._connection() as connection:
                self._initialize_flow_decisions(connection)
                rows = [dict(r) for r in connection.execute(f"SELECT * FROM flow_decisions {where}ORDER BY decision_id DESC LIMIT ?", (*values, int(limit)))]
        except sqlite3.Error as error:
            print(f"[DatabaseManager] Could not read the decisions: {error}")
            return []
        for row in rows:
            try:
                row["reason"] = decrypt(row["reason"])
            except ValueError:
                row["reason"] = "(cannot be read with this key)"
        return rows

    # ------------------------------------------------------------------
    # The organisation's list of machines (added 28 Dec 2026). The whole list is encrypted, because it says where the valuable machines are.
    # Every saved list is a new row; the newest one counts, and an empty one takes the list back.
    def _initialize_machines(self, connection: sqlite3.Connection) -> None:
        connection.execute("CREATE TABLE IF NOT EXISTS machine_lists (list_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, username TEXT NOT NULL, machines TEXT NOT NULL)")

    def save_machines(self, user: dict | None, machines: list[dict[str, Any]]) -> bool:
        try:
            with self._connection() as connection:
                self._initialize_machines(connection)
                connection.execute("INSERT INTO machine_lists (created_at, username, machines) VALUES (?, ?, ?)",
                                   (datetime.now(timezone.utc).isoformat(timespec="seconds"), str((user or {}).get("username", "unknown"))[:64], encrypt(json.dumps(machines))))
            return True
        except (sqlite3.Error, TypeError, ValueError, OSError) as error:
            print(f"[DatabaseManager] Could not save the list of machines: {error}")
            return False

    def get_machines(self) -> list[dict[str, Any]]:
        """The newest saved list, or an empty one."""
        try:
            with self._connection() as connection:
                if not connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'machine_lists'").fetchone():
                    return []  # reading never changes the database
                row = connection.execute("SELECT machines FROM machine_lists ORDER BY list_id DESC LIMIT 1").fetchone()
            return json.loads(decrypt(row["machines"])) if row else []
        except (sqlite3.Error, ValueError) as error:
            print(f"[DatabaseManager] Could not read the list of machines: {error}")
            return []

    def recent_failures(self, username: str, minutes: int) -> int:
        """Failed sign-ins for this name in the last ``minutes`` minutes (for the lockout in app/views/access.py)."""
        since = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(timespec="seconds")
        try:
            with self._connection() as connection:
                self._initialize_audit(connection)
                return int(connection.execute("SELECT COUNT(*) FROM audit_log WHERE action = 'sign_in_failed' AND username = ? "
                                              "AND created_at >= ?", (str(username)[:64], since)).fetchone()[0])
        except sqlite3.Error as error:
            print(f"[DatabaseManager] Could not read the audit log: {error}")
            return 0

    def get_audit_log(self, limit: int = 200) -> list[dict[str, Any]]:
        """The newest ``limit`` rows, newest first."""
        try:
            with self._connection() as connection:
                self._initialize_audit(connection)
                rows = connection.execute("SELECT * FROM audit_log ORDER BY event_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error as error:
            print(f"[DatabaseManager] Could not read the audit log: {error}")
            return []
