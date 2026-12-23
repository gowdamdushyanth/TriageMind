"""How do the signs of success in a flow record relate to the reviewers' severity levels? (23 Dec 2026)

Asked by the project guide (point 18): use attack success indicators in severity wherever feasible. A flow record cannot show
that an attack worked; src/risk/priority.py success_signs() lists four signs of it: a completed session (state FIN), a service
that carries data or a login (http, ftp, ftp-data, smtp, pop3, ssh), at least 10,000 bytes sent back by the server, and an FTP
login. The Critical rule of pipeline v6 already uses them. This measures, on all 530 alerts with a complete human label, how
often an alert was rated High or Critical with and without each sign, and with 0 to 4 signs.

Read with care: the reviewers' guide names completed sessions and returned data as signs of impact, so a link is expected and
this is not an independent test. The third round (80 alerts) was chosen to hold more likely Critical alerts, so the shares
are not those of all traffic. Nothing in the app changes.

Measures per sign and per number of signs: alerts, share High or Critical and share Critical (Wilson 95% intervals); Kendall's
tau-b between the number of signs and the four-level label, with a bootstrap 95% interval (2,000 draws, seed 20261223); and,
among the alerts that the level model (held-out level, as in scripts/select_critical_rule_v6.py) calls High, the share rated
Critical with and without "completed session on such a service with data returned or an FTP login".

Usage: python scripts/evaluate_success_signs_v1.py   -> results/success_signs_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import prepare_severity_review_pack_v2 as pack  # noqa: E402
import select_critical_rule_v6 as rule  # noqa: E402
from severity_fresh150_v1 import wilson  # noqa: E402
from src.risk.priority import success_signs  # noqa: E402

OUT, SEED, DRAWS = ROOT / "results/success_signs_v1", 20261223, 2000
LEVELS = ("Low", "Medium", "High", "Critical")


def shares(frame: pd.DataFrame) -> dict:
    n, high, critical = len(frame), int(frame["label"].isin(("High", "Critical")).sum()), int((frame["label"] == "Critical").sum())
    return {"alerts": n, "high_or_critical": [high, wilson(high, n) if n else None], "critical": [critical, wilson(critical, n) if n else None],
            "labels": {level: int((frame["label"] == level).sum()) for level in LEVELS}}


def main() -> dict:
    alerts = rule.table()
    flows = pd.read_csv(pack.TEST, low_memory=False).set_index("id").loc[alerts["flow"].astype(int)]
    signs = [success_signs(row) for row in flows.to_dict(orient="records")]
    for name in ("completed_session", "important_service", "data_returned", "ftp_login"):
        alerts[name] = [next(s["met"] for s in row if s["sign"] == name) for row in signs]
    alerts["signs"] = alerts[["completed_session", "important_service", "data_returned", "ftp_login"]].sum(axis=1)
    order = alerts["label"].map(LEVELS.index).to_numpy()
    count = alerts["signs"].to_numpy()
    tau = float(kendalltau(count, order).statistic)
    rng, draws = np.random.default_rng(SEED), []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(order), len(order))
        draws.append(kendalltau(count[pick], order[pick]).statistic)
    strong = alerts["completed_session"] & alerts["important_service"] & (alerts["data_returned"] | alerts["ftp_login"])
    high = alerts[alerts["level"] == "High"]
    summary = {
        "experiment": "success_signs_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
        "alerts": len(alerts), "rounds": alerts["round"].value_counts().to_dict(),
        "per_sign": {name: {"met": shares(alerts[alerts[name]]), "not_met": shares(alerts[~alerts[name]])}
                     for name in ("completed_session", "important_service", "data_returned", "ftp_login")},
        "per_number_of_signs": {int(k): shares(g) for k, g in alerts.groupby("signs")},
        "kendall_tau_b_signs_vs_label": {"tau": tau, "ci95": [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]},
        "model_level_high": {"with_strong_signs": shares(high[strong[high.index]]), "without": shares(high[~strong[high.index]])},
        "note": "Not an independent test: the reviewers' guide names these signs. The third round was enriched for likely Critical alerts.",
    }
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("per_number_of_signs", "kendall_tau_b_signs_vs_label", "model_level_high")}, indent=1, default=float))
    return summary


if __name__ == "__main__":
    main()
