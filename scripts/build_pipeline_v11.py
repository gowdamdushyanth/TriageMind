"""Write the settings of pipeline v11 from the saved results (27 Dec 2026).

Nothing is chosen here. Each part was tested on its own, by a plan that was written before the test:
  1. every attack name that fits a flow             results/all_names_v1 (adopted on the training file; the test file was opened once, to report)
  2. a second reader for Gemini's statements        results/second_reader_v1 (adopted)
  3. a priority table learned from two reviewers    results/learned_priority_v1 (adopted)
  4. ordinary traffic of a new network              results/normal_only_v1 (adopted; offered in the app)
The script stops if one of them was not adopted. Classifier, severity, search, technique ranking, decision and Gemini's prompt are those of v10.

Usage: python scripts/build_pipeline_v11.py   -> configs/flow_pipeline_v11.json
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW = ROOT / "configs/flow_pipeline_v10.json", ROOT / "configs/flow_pipeline_v11.json"
MEAN = "mean_f1_of_the_nine_attack_names"


def saved(relative: str) -> dict:
    return json.loads((ROOT / "results" / relative).read_text(encoding="utf-8"))


def changes() -> list[str]:
    names, report, reader, table, normal = (saved(f) for f in ("all_names_v1/choice.json", "all_names_v1/test_report.json", "second_reader_v1/summary.json", "learned_priority_v1/summary.json", "normal_only_v1/test.json"))
    if not (names["adopted"] and names["chosen"] == "boosted + own name" and reader["adopted"] == "either" and table["adopted"] and normal["adopted"]):
        raise SystemExit("One of the improvements was not adopted.")
    test, before, now, agree = report["result"]["all test flows"], reader["result"]["present"], reader["result"]["either"], table["exact_agreement"]
    of = lambda pair: f"{pair[0]} of {pair[1]}"  # noqa: E731
    return [
        "Attack names: for an attack the app shows every name that fits, not only one (src/pipeline/all_names.py). The dataset lists many connections under several names. Chosen and adopted on the training file. "
        f"In the one report on the official test file the mean F1 of the nine attack names is {test['all names'][MEAN]:.2f}, with the short list of v7 {test['short list'][MEAN]:.2f} and with one name "
        f"{test['one name'][MEAN]:.2f} (results/all_names_v1). The names change neither the category nor the severity nor the decision. Without the model file the short list of v7 is shown.",
        "Gemini (optional): a second request reads every statement again with its cited lines only (src/ai/second_reader.py) and marks what they do not support. Together with the marks of v10 it finds "
        f"{of(now['judged']['errors_marked'])} statements that people had judged unsupported (v10: {before['judged']['errors_marked'][0]}) and {of(now['planted']['errors_marked'])} errors that were planted on purpose (v10: "
        f"{before['planted']['errors_marked'][0]}). It marks {of(now['judged']['good_marked'])} good statements, as many as before (results/second_reader_v1). A mark never changes the status of an answer.",
        f"Priority for the organisation: the table is learned from {table['cases']} cases judged by two reviewers (configs/priority_table_v2.json, src/risk/priority_v2.py). On cases left out of the learning it gives their answer in "
        f"{agree['learned, left out']['reviewer_1']} and {agree['learned, left out']['reviewer_2']} cases, the table set by hand in {agree['present table']['reviewer_1']} and {agree['present table']['reviewer_2']} (results/learned_priority_v1). "
        "The importance of a machine can be worked out from three questions.",
        "Another network: the app can learn its ordinary traffic without any attack label and then puts unusual flows first (src/pipeline/ordinary_traffic.py). On three families of recordings that played no part in the "
        f"choice the mean ROC-AUC is {', '.join(f'{v:.2f}' for v in normal['families'].values())} (results/normal_only_v1). It changes no result of the pipeline.",
        "Classifier, severity, search, technique ranking, decision and prompts are unchanged, so results measured with v10 also describe v11, except for the names shown beside the category and the marks on Gemini's statements."]


def main() -> None:
    old = json.loads(OLD.read_text(encoding="utf-8"))
    new = {"pipeline_version": "flow_triage_v11", "generation_pipeline_version": old["generation_pipeline_version"], "changes_from_v10": changes(),
           **{k: v for k, v in old.items() if k not in ("pipeline_version", "generation_pipeline_version")}}
    new["all_names"] = "models/unsw_nb15_all_names_v1"
    new["second_reader"] = True
    NEW.write_text(json.dumps(new, indent=1), encoding="utf-8")
    print(f"Wrote {NEW}")


if __name__ == "__main__":
    main()
