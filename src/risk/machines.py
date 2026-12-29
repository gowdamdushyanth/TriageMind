"""The organisation's list of its machines and how much the business loses if one is harmed (28 Dec 2026; guide's point 18).

No public data set says which machine an alert is about or what it is worth. NIST IR 8286D ("Using Business Impact Analysis to Inform Risk Prioritization and Response")
therefore lets the owner of a system record this once, in a central register. Here the register is a small table:

  machine            a name, such as "exam server" (required)
  address            one or more IP addresses or networks (10.0.4.0/24), separated by ";" (optional; needed to find the machine by itself)
  used_for           what it does (optional)
  if_data_known      what if its data became known to outsiders?         )  "none or limited", "serious", "severe" or "catastrophic"; the worst of the three
  if_data_changed    what if its data were changed without notice?       )  gives the importance, as in FIPS 199 and FIPS 200
  if_stopped         what if it stopped working?                         )
  importance         Low, Medium, High or Critical (only if the three questions are left empty)

An alert is matched by its destination address, its source address, or a column "machine". If both ends are listed, the more important machine counts, because it is the one that
can be lost. The most exact network wins. The flow severity never changes: only the priority beside it does (src/risk/priority_v2.py).
"""

from __future__ import annotations

import ipaddress
from typing import Any, Iterable, Mapping

import pandas as pd

from src.risk.priority import IMPORTANCE
from src.risk.priority_v2 import HARM, importance_from_harm

COLUMNS = ("machine", "address", "used_for", "if_data_known", "if_data_changed", "if_stopped", "importance")
HARMS = {"if_data_known": "confidentiality", "if_data_changed": "integrity", "if_stopped": "availability"}
TO, FROM = ("dst_ip", "dstip", "dst_addr", "dstaddr", "destination_ip", "destination ip", "id.resp_h"), ("src_ip", "srcip", "src_addr", "srcaddr", "source_ip", "source ip", "id.orig_h")
NAME = ("machine", "host", "hostname")
MOST_MACHINES, LONGEST = 5_000, 200
EXAMPLE = pd.DataFrame([("exam server", "10.0.4.20", "marks and question papers", "severe", "catastrophic", "serious", ""),
                        ("lab computers", "10.0.8.0/24", "programming classes", "none or limited", "none or limited", "serious", ""),
                        ("office printer", "10.0.9.7", "printing", "", "", "", "Low")], columns=COLUMNS)


def _text(value: Any) -> str:
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value).strip()


def read_machines(rows: pd.DataFrame | Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The checked list. A mistake is reported with its row, and nothing is guessed."""
    table = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    table = table.rename(columns={c: str(c).strip().lower().replace(" ", "_") for c in table.columns})
    if "machine" not in table.columns:
        raise ValueError('The list needs a column "machine".')
    found, names, places = [], set(), {}
    for number, row in enumerate(table.to_dict("records"), start=1):
        given = {c: _text(row.get(c)) for c in COLUMNS}
        if not any(given.values()):
            continue
        name = given["machine"]
        if not name:
            raise ValueError(f"Row {number}: the name of the machine is missing.")
        if any(len(v) > LONGEST for v in given.values()):
            raise ValueError(f"Row {number} ({name[:40]}): a text is longer than {LONGEST} characters.")
        if name.casefold() in names:
            raise ValueError(f"Row {number}: {name!r} is in the list twice.")
        names.add(name.casefold())
        networks = []
        for part in filter(None, (p.strip() for p in given["address"].split(";"))):
            try:
                network = ipaddress.ip_network(part, strict=False)
            except ValueError:
                raise ValueError(f"Row {number} ({name}): {part!r} is not an IP address or network.") from None
            if network in places:
                raise ValueError(f"Row {number} ({name}): {part} already belongs to {places[network]!r}.")
            places[network] = name
            networks.append(str(network))
        harms, because = {q: given[c].lower() for c, q in HARMS.items()}, "given in the list"
        level = given["importance"].capitalize()
        if any(harms.values()):
            wrong = [c for c, q in HARMS.items() if harms[q] not in HARM]
            if wrong:
                raise ValueError(f'Row {number} ({name}): "{wrong[0]}" must be one of: {", ".join(HARM)}.')
            worst = importance_from_harm(**harms)
            if level and level != worst["importance"]:
                raise ValueError(f"Row {number} ({name}): the three answers give {worst['importance']}, but the importance says {level}. Please leave one of them empty.")
            level, because = worst["importance"], worst["because_of"]
        elif level not in IMPORTANCE:
            raise ValueError(f"Row {number} ({name}): answer the three questions, or give an importance ({', '.join(IMPORTANCE)}).")
        found.append({"machine": name, "networks": networks, "used_for": given["used_for"], **{c: given[c].lower() for c in HARMS}, "importance": level, "because_of": because})
        if len(found) > MOST_MACHINES:
            raise ValueError(f"The list has more than {MOST_MACHINES:,} machines.")
    if not found:
        raise ValueError("The list is empty.")
    return found


def as_table(machines: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """The list in the form it is uploaded in, so it can be downloaded, changed and uploaded again. The importance is left out where the three answers give it."""
    return pd.DataFrame([{**{c: m.get(c, "") for c in COLUMNS}, "address": "; ".join(n.removesuffix("/32").removesuffix("/128") for n in m["networks"]),
                          "importance": "" if m["if_stopped"] else m["importance"]} for m in machines], columns=COLUMNS)


class MachineList:
    """Finds the machine of an alert."""

    def __init__(self, machines: Iterable[Mapping[str, Any]]):
        self.machines = list(machines)
        self._names = {m["machine"].casefold(): m for m in self.machines}
        self._networks = sorted(((ipaddress.ip_network(n), m) for m in self.machines for n in m["networks"]), key=lambda pair: -pair[0].prefixlen)

    def at(self, address: Any) -> dict[str, Any] | None:
        try:
            place = ipaddress.ip_address(_text(address))
        except ValueError:
            return None
        return next((m for network, m in self._networks if place.version == network.version and place in network), None)

    def find(self, alert: Mapping[str, Any]) -> dict[str, Any] | None:
        """The listed machine of this alert with ``found_by``, or None. Only names and addresses are compared; nothing is guessed."""
        columns = {str(c).strip().lower(): v for c, v in dict(alert).items()}
        hits = [(self._names.get(_text(columns[c]).casefold()), f'the column "{c}"') for c in NAME if c in columns]
        hits += [(self.at(columns[c]), end) for group, end in ((TO, "the address the connection went to"), (FROM, "the address the connection came from")) for c in group if c in columns]
        hits = [(m, how) for m, how in hits if m]
        if not hits:
            return None
        machine, how = max(hits, key=lambda hit: IMPORTANCE.index(hit[0]["importance"]))
        return {**machine, "found_by": how}


def has_place(columns: Iterable[str]) -> bool:
    """Whether a file of alerts says anything about the machines."""
    return bool({str(c).strip().lower() for c in columns} & {*TO, *FROM, *NAME})
