"""Sign-in, roles and the audit log in the app (22 Dec 2026). See src/security/access.py for the rules.

With no users file, sign-in is off and the person at the computer is the "local user" with every permission, as before.
Every important action is written to the audit log either way.
"""

from __future__ import annotations

import streamlit as st

from src.database.db_manager import DatabaseManager
from src.security.access import LOCAL_USER, allowed, authenticate, load_users

PERMISSION_TEXT = {"triage": "run triage", "use_llm": "send data to Gemini", "save_incident": "save incidents",
                   "delete_incident": "delete incidents", "read_audit_log": "read the audit log"}


def users() -> dict:
    try:
        return load_users()
    except ValueError as error:  # a damaged users file must not open the app to everyone
        st.error(f"Sign-in cannot start: {error}")
        st.stop()


def current_user() -> dict:
    return st.session_state.get("tm_user") or (LOCAL_USER if not users() else {})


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


def sign_in_gate() -> None:
    """Show the sign-in form and stop the page until someone signs in. Does nothing while sign-in is off."""
    known = users()
    if not known or st.session_state.get("tm_user"):
        return
    st.markdown("### Sign in to TriageMind")
    with st.form("sign_in"):
        name = st.text_input("User name")
        password = st.text_input("Password", type="password")
        sent = st.form_submit_button("Sign in", type="primary")
    if sent:
        user = authenticate(name, password, known)
        if user:
            st.session_state["tm_user"] = user
            audit("sign_in", user["username"])
            st.rerun()
        DatabaseManager().log_event({"username": str(name)[:64] or "(empty)", "role": "none"}, "sign_in_failed")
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
        st.caption("Sign-in is off (no users file), so this computer's user has every permission.")
