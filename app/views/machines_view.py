"""The organisation's list of machines on the triage page: upload it once, and every alert gets its priority by itself (guide's point 18)."""

from typing import Any, Mapping

import pandas as pd
import streamlit as st

from src.database.db_manager import DatabaseManager
from src.risk.machines import EXAMPLE, MachineList, as_table, has_place, read_machines
from src.risk.priority import LEVELS
from src.risk.priority_v2 import HARM, organisational_priority
from src.triage.network_classifier import validate_upload_size

from . import ui
from .access import audit, current_user, require

MOST_BYTES = 1024 * 1024


def machine_list() -> MachineList | None:
    """The saved list, or None."""
    machines = DatabaseManager().get_machines()
    return MachineList(machines) if machines else None


def _save(machines: list[dict]) -> bool:
    saved = DatabaseManager().save_machines(current_user(), machines)
    if saved:
        audit("machine_list_saved", f"{len(machines)} machines")
    return saved


def render_machines(frame: pd.DataFrame) -> None:
    """Upload, look at, change and remove the list."""
    known = machine_list()
    title = f"Your machines: {len(known.machines)} in the list" if known else "Your machines: tell TriageMind once what matters to your organisation"
    with st.expander(title, icon=":material/dns:"):
        st.write("An alert on the exam server matters more than one on a printer, but a network record cannot say which machine is important. Write your machines down once. "
                 "TriageMind then finds the machine of each alert and works out the priority for your organisation. The flow severity stays the same.")
        if known:
            st.dataframe(pd.DataFrame([{"machine": m["machine"], "address": ", ".join(m["networks"]), "used for": m["used_for"], "importance": m["importance"], "because of": m["because_of"]}
                                       for m in known.machines]), hide_index=True, width="stretch")
            if not has_place(frame.columns):
                st.info('This file has no address of a machine, so the list cannot be used here. It needs a column such as "dst_ip", "src_ip" or "machine". The official UNSW-NB15 files have none.')
        st.caption("Columns: machine, address (IP address or network, several separated by a semicolon), used_for, and three questions: if_data_known (outsiders see its data), if_data_changed, if_stopped. "
                   f"Answer each with: {', '.join(HARM)}. The worst answer counts. Or leave the three empty and write an importance: {', '.join(LEVELS)}. "
                   "The person who is responsible for a machine should answer (NIST IR 8286D). The list is saved encrypted on this computer.")
        left, middle, right = st.columns(3)
        left.download_button("Example list (CSV)", data=ui.csv_bytes(EXAMPLE), file_name="machines_example.csv", mime="text/csv", icon=":material/download:", key="machines_example")
        if known:
            middle.download_button("Your list (CSV)", data=ui.csv_bytes(as_table(known.machines)), file_name="machines.csv", mime="text/csv", icon=":material/download:", key="machines_download")
            if right.button("Remove the list", key="machines_remove", icon=":material/delete:") and require("triage"):
                if _save([]):
                    st.rerun()
                st.error("The list could not be removed.")
        file = st.file_uploader("Your list of machines", type="csv", key="machines_file")
        if file is None:
            return
        try:
            validate_upload_size(int(file.size), MOST_BYTES)
            file.seek(0)
            machines = read_machines(pd.read_csv(file, dtype=str, keep_default_na=False))
        except Exception as error:  # a mistake in the file is shown with its row
            st.error(f"This list was not used: {ui.literal(error)}")
            return
        st.success(f"{len(machines)} machines read. Nothing is saved yet.")
        if st.button("Save this list", key="machines_save", type="primary") and require("triage"):
            if _save(machines):
                st.rerun()
            st.error("The list could not be saved.")


def render_found(machine: Mapping[str, Any], flow: str) -> str | None:
    """Say which machine the alert is about. Returns its importance, or None if the analyst wants to choose."""
    use = f", used for {ui.literal(machine['used_for'])}" if machine["used_for"] else ""
    st.markdown(f"This alert is about **{ui.literal(machine['machine'])}**{use}. Its importance in your list: **{machine['importance']}**.")
    st.caption(f"Found by {machine['found_by']}. " + ("" if machine["because_of"] == "given in the list" else f"The importance comes from its {machine['because_of']}, the worst of the three answers."))
    return None if st.checkbox("This is wrong for this alert, let me choose", key=f"other_machine_{flow}") else machine["importance"]


def with_priorities(result: pd.DataFrame, alerts: pd.DataFrame, table: dict | None = None) -> pd.DataFrame:
    """The results with machine, importance and priority, the most urgent first. Unchanged if there is no list or no address."""
    known = machine_list()
    if known is None or not has_place(alerts.columns) or "severity" not in result:
        return result
    machines = [known.find(row) for row in alerts.to_dict("records")]
    out = result.copy()
    out.insert(1, "machine", [m["machine"] if m else "not in the list" for m in machines])
    out.insert(2, "importance", [m["importance"] if m else "" for m in machines])
    out.insert(3, "priority", [organisational_priority(s, m["importance"] if m else None, table)["priority"] if s in LEVELS else "" for s, m in zip(out["severity"], machines)])
    order = pd.DataFrame({"p": out["priority"].map(lambda v: LEVELS.index(v) if v in LEVELS else -1),
                          "s": out["severity"].map(lambda v: LEVELS.index(v) if v in LEVELS else -1), "c": pd.to_numeric(out["probability"], errors="coerce").fillna(0)})
    return out.loc[order.sort_values(["p", "s", "c"], ascending=False, kind="stable").index]
