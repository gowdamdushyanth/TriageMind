"""Sign-in, roles and the audit log in the app (22 Dec 2026; on by default since 23 Dec 2026). Rules: src/security/access.py.

Sign-in is on unless the app was started with TRIAGEMIND_SIGN_IN=off. Until a user exists the page shows only how to create the
first administrator on this computer. Every important action is written to the audit log.
"""

from __future__ import annotations

import time

import streamlit as st

from src.database.db_manager import DatabaseManager
from src.security.access import (IDLE_MINUTES, LOCAL_USER, LOCKOUT_MINUTES, MAX_FAILURES, allowed, authenticate, load_users,
                                 sign_in_required)

PERMISSION_TEXT = {"triage": "run triage", "use_llm": "send data to Gemini", "save_incident": "save incidents",
                   "delete_incident": "delete incidents", "read_audit_log": "read the audit log"}


def users() -> dict:
    try:
        return load_users()
    except ValueError as error:  # a damaged users file must not open the app to everyone
        st.error(f"Sign-in cannot start: {error}")
        st.stop()


def current_user() -> dict:
    if not sign_in_required():
        return LOCAL_USER
    return st.session_state.get("tm_user") or {}


def audit(action: str, target: str = "", detail: str = "") -> None:
    try:
        DatabaseManager().log_event(current_user() or {"username": "not signed in", "role": "none"}, action, target, detail)
    except Exception:  # the log must never stop the analyst's work
        pass


def require(permission: str) -> bool:
    """True if the signed-in user may do this; otherwise a message, an audit row, and False."""
    user = current_user()
    if allowed(user, permission):
        return True
    st.warning(f"Your role ({user.get('role', 'none')}) may not {PERMISSION_TEXT.get(permission, permission)}. Ask an administrator.")
    audit("permission_denied", permission)
    return False


def _end_session(action: str, message: str) -> None:
    audit(action, st.session_state["tm_user"]["username"])
    st.session_state.pop("tm_user", None)
    st.info(message)


def sign_in_gate() -> None:
    """Stop the page until someone signs in. Does nothing when the app was started with TRIAGEMIND_SIGN_IN=off."""
    if not sign_in_required():
        return
    known = users()
    if not known:
        st.markdown("### Sign-in is on, but there is no user yet")
        st.markdown("Create the first administrator **on this computer**, in a terminal in the project folder:")
        st.code("python scripts/manage_users.py add <user name> admin", language="bash")
        st.markdown("Then reload this page. For a single-user demo on this computer only, the app can instead be started "
                    "with `TRIAGEMIND_SIGN_IN=off`.")
        st.stop()
    user = st.session_state.get("tm_user")
    if user:
        if known.get(user["username"], {}).get("role") != user["role"]:
            _end_session("sign_out", "Your account was changed or removed, so you were signed out.")
        elif time.time() - st.session_state.get("tm_seen", 0) > IDLE_MINUTES * 60:
            _end_session("session_expired", f"You were signed out after {IDLE_MINUTES} minutes without use.")
        else:
            st.session_state["tm_seen"] = time.time()
            return
    st.markdown("### Sign in to TriageMind")
    with st.form("sign_in"):
        name = st.text_input("User name")
        password = st.text_input("Password", type="password")
        sent = st.form_submit_button("Sign in", type="primary")
    if sent:
        database, label = DatabaseManager(), str(name).strip()[:64] or "(empty)"
        if database.recent_failures(label, LOCKOUT_MINUTES) >= MAX_FAILURES:
            database.log_event({"username": label, "role": "none"}, "sign_in_locked")
            st.error(f"Too many wrong passwords for this name. Try again in {LOCKOUT_MINUTES} minutes.")
            st.stop()
        signed_in = authenticate(name, password, known)
        if signed_in:
            st.session_state["tm_user"], st.session_state["tm_seen"] = signed_in, time.time()
            audit("sign_in", signed_in["username"])
            st.rerun()
        database.log_event({"username": label, "role": "none"}, "sign_in_failed")
        st.error("The user name or the password is wrong.")
    st.stop()


def sidebar_badge() -> None:
    user = current_user()
    if user.get("sign_in") == "on":
        st.caption(f"Signed in as **{user['username']}** ({user['role']})")
        if st.button("Sign out", key="tm_sign_out", icon=":material/logout:"):
            audit("sign_out", user["username"])
            st.session_state.pop("tm_user", None)
            st.rerun()
    else:
        st.caption("Sign-in was switched off (TRIAGEMIND_SIGN_IN=off), so the person at this computer has every permission.")
