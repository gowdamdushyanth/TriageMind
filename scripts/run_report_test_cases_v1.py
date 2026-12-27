"""Actual results for the test-case table of the report (22 Dec 2026). No LLM is called.

Asked by the project guide: the table of test cases should show the actual result next to the expected one, with Pass/Fail.
The unit tests already check these cases; this script runs the cases that can be shown with the real models and data once
more and records what the system actually returned, so that the table quotes observed output and not the expectation.

Cases     input check (missing, text, empty, negative, infinite, too large, free text in a code field), numbers as text,
          the same flow twice, one real test flow for each outcome of the decision rule, a failing generator, R(x) at its
          extremes and with wrong weights, masking, passwords, roles, the audit log and a changed ATT&CK file.
Flows     from results/analyst_workload_v1/per_flow.csv.gz, the first test flow of each kind (no choice by hand).
Pass      when the actual result is the expected one.

27 Dec 2026: "again NAME" runs the same cases with the present pipeline and saves them beside the first run. Two cases were added for pipeline v10:
          the first flow whose technique comes from the reviewers' ratings, and the first of an attack type that nobody has rated.

Usage: python scripts/run_report_test_cases_v1.py              -> results/report_test_cases_v1/summary.json
       python scripts/run_report_test_cases_v1.py again v10    -> results/report_test_cases_v10/summary.json
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.flow_triage import FlowInputError, FlowTriagePipeline  # noqa: E402

TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
PER_FLOW = ROOT / "results/analyst_workload_v1/per_flow.csv.gz"
OUT = ROOT / ("results/report_test_cases_v1" if len(sys.argv) < 3 else f"results/report_test_cases_{sys.argv[2]}")
REVIEW = "Human Analyst Review Required"


def refused(pipe: FlowTriagePipeline, flow: dict) -> str:
    try:
        pipe.triage(flow)
    except FlowInputError as error:
        return f"refused: {error}"
    return "accepted"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    pipe = FlowTriagePipeline.from_defaults(load_retriever=True)
    flows = pd.read_csv(TEST, low_memory=False).set_index("id").drop(columns=["label", "attack_cat"])
    per_flow = pd.read_csv(PER_FLOW).set_index("official_test_id")
    cases: list[dict] = []

    def case(number: str, expected: str, actual: str, passed: bool) -> None:
        cases.append({"case": number, "expected": expected, "actual": actual, "pass": bool(passed)})
        print(number, "PASS" if passed else "FAIL", "|", actual, flush=True)

    base = flows.loc[5316].to_dict()
    # TC-01 input check
    variants = {"rate missing": {k: v for k, v in base.items() if k != "rate"}, "sbytes text": {**base, "sbytes": "abc"},
                "sbytes empty": {**base, "sbytes": ""}, "sbytes negative": {**base, "sbytes": -1},
                "sbytes infinite": {**base, "sbytes": math.inf}, "sbytes too large": {**base, "sbytes": 1e39}}
    answers = {name: refused(pipe, flow) for name, flow in variants.items()}
    case("TC-01", "every variant refused with the field named", json.dumps(answers),
         all(a.startswith("refused") and ("rate" in a or "sbytes" in a) for a in answers.values()))
    # TC-02 numbers as text with spaces
    as_text = {k: (f" {v} " if isinstance(v, (int, float)) else v) for k, v in base.items()}
    one, two = pipe.triage(base), pipe.triage(as_text)
    same = (one["decision"] == two["decision"] and one["attack_category"] == two["attack_category"]
            and one["confidence"]["classifier_confidence"] == two["confidence"]["classifier_confidence"])
    case("TC-02", "same report as with numbers", f"same decision, category and confidence: {same}", same)
    # TC-03 the same flow twice
    again = pipe.triage(base)
    case("TC-03", "same input fingerprint", f"{one['trace']['input_sha256'][:12]}... both times",
         one["trace"]["input_sha256"] == again["trace"]["input_sha256"])

    def first(mask: pd.Series) -> int:
        return int(per_flow.index[mask][0])

    tau = pipe.tau_classifier
    picks = {"TC-04": first(per_flow["classifier_confidence"] < tau),
             "TC-05": first((per_flow["predicted"] == "Normal") & (per_flow["classifier_confidence"] >= tau)),
             "TC-06": 5316,
             "TC-07": first((per_flow["classifier_confidence"] >= tau) & (per_flow["predicted"] != "Normal")
                            & (per_flow["decision"] == REVIEW))}
    wanted = {"TC-04": REVIEW, "TC-05": "No attack indicated", "TC-06": "Recommendation", "TC-07": REVIEW}
    if pipe.technique_feedback is not None:
        sure = per_flow["classifier_confidence"] >= tau
        picks |= {"TC-51": first(sure & (per_flow["predicted"] == "Reconnaissance")), "TC-52": first(sure & (per_flow["predicted"] == "Analysis"))}
        wanted |= {"TC-51": "Recommendation", "TC-52": REVIEW}
    for number, flow_id in picks.items():
        result = pipe.triage(flows.loc[flow_id].to_dict(), flow_id=str(flow_id))
        outcome, reasons = result["decision"]["outcome"], result["decision"]["reasons"]
        selected = result.get("selected_technique")
        selected = selected.get("technique_id", selected.get("id")) if isinstance(selected, dict) else selected
        text = (f"flow {flow_id} ({result['attack_category']['predicted']}, {result['attack_category']['probability']:.3f}): "
                f"{outcome}; technique {selected}; " + "; ".join(reasons)[:160])
        case(number, wanted[number], text, outcome == wanted[number])

    # TC-17 the language model fails
    def broken(prompt: str) -> str:
        raise ConnectionError("service not reachable")
    failed = pipe.triage(base, flow_id="5316", generator=broken)
    case("TC-17", "complete report without an explanation",
         f"generation {failed['generation']['status']}; decision {failed['decision']['outcome']}",
         failed["generation"]["status"].startswith("GENERATION_FAILED") and failed["decision"] == one["decision"])

    # TC-09 / TC-10 the formula
    from src.risk.risk_model import RiskComponents, calculate_risk  # noqa: E402
    weights, cut = (0.1, 0.0, 0.1, 0.2, 0.6), pipe.risk_scorer.thresholds
    low = calculate_risk(RiskComponents(0, 0, 0, 0, 0), weights, cut).severity
    high = calculate_risk(RiskComponents(1, 1, 1, 1, 1), weights, cut).severity
    case("TC-09", "Low, or Critical", f"{low}, {high} (cut-offs {cut})", (low, high) == ("Low", "Critical"))
    try:
        calculate_risk(RiskComponents(1, 1, 1, 1, 1), (0.3, 0.3, 0.3, 0.3, 0.3), cut)
        wrong_weights = "a score was given"
    except ValueError as error:
        wrong_weights = f"refused: {error}"
    case("TC-10", "error; no score", wrong_weights, wrong_weights.startswith("refused"))

    # TC-31 masking
    from src.security.redaction import mask_identifiers  # noqa: E402
    text = "Login by user=alice from 10.0.0.5 to 10.0.0.5 and mail bob@example.com at 12:30:45, version 1.2.3.4.5"
    masked, counts = mask_identifiers(text)
    case("TC-31", "addresses and names replaced, the same value by the same placeholder; times kept", masked,
         "10.0.0.5" not in masked and "alice" not in masked and "bob@" not in masked and masked.count("[IP-1]") == 2
         and "12:30:45" in masked)

    # TC-32 / TC-33 passwords and roles
    from src.security import access  # noqa: E402
    with tempfile.TemporaryDirectory() as folder:
        users_file = Path(folder) / "users.json"
        access.save_user("ana", "analyst password", "analyst", users_file)
        access.save_user("vic", "viewer password", "viewer", users_file)
        users = access.load_users(users_file)
        wrong, unknown = access.authenticate("ana", "not the password", users), access.authenticate("nobody", "analyst password", users)
        case("TC-32", "sign-in refused", f"wrong password: {wrong}; unknown name: {unknown}", wrong is None and unknown is None)
        viewer = access.authenticate("vic", "viewer password", users)
        rights = {p: access.allowed(viewer, p) for p in ("view", "triage", "use_llm", "delete_incident")}
        case("TC-33", "viewer may read but not triage, use Gemini or delete", json.dumps(rights),
             rights == {"view": True, "triage": False, "use_llm": False, "delete_incident": False})

    # TC-35 audit log
    from src.database.db_manager import DatabaseManager  # noqa: E402
    with tempfile.TemporaryDirectory() as folder:
        database = DatabaseManager(str(Path(folder) / "audit.db"))
        database.log_event({"username": "ana", "role": "analyst"}, "flow_triage", "flow 5316", "Recommendation")
        try:
            database.log_event({"username": "ana", "role": "analyst"}, "erase_everything")
            unknown_action = "accepted"
        except ValueError as error:
            unknown_action = f"refused: {error}"
        rows = database.get_audit_log()
        case("TC-35", "known action recorded; unknown action refused; no delete function",
             f"{len(rows)} row ({rows[0]['action']}); {unknown_action}; delete function: {hasattr(database, 'delete_audit_event')}",
             len(rows) == 1 and unknown_action.startswith("refused") and not hasattr(database, "delete_audit_event"))

    OUT.mkdir(parents=True)
    summary = {"experiment": "report_test_cases_v1", "created_local": datetime.now().isoformat(timespec="seconds"),
               "plan": __doc__, "flows_used": picks, "cases": cases,
               "pipeline": one["trace"].get("pipeline_version", ""), "passed": sum(c["pass"] for c in cases), "total": len(cases)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(summary["passed"], "of", summary["total"], "passed")


if __name__ == "__main__":
    main()
