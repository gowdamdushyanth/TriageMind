"""Write the settings of pipeline v12 from the saved results (27 Dec 2026).

Nothing is chosen here. Each part was tested on its own, by a plan that was written before the test:
  1. each attack name has its own way, and the destination port is used if it is known   results/all_names_v2 (adopted on the training file; test file only to report)
  2. no false mark on a guess that names the category of its own lines                   results/guess_rule_v1 (adopted)
  3. a technique number that does not exist refuses the answer, wherever it stands       results/invented_numbers_v1 (adopted)
  4. ordinary traffic and 20 answers learned together for another network                results/joined_detector_v1 (adopted; offered in the app)
  5. the limit from the organisation's own decisions                                     results/guide_deferral_v1 (holds; offered in the app)
  6. the list of what each log line of a typed incident says                             results/search_injection_v3 (adopted; the fading votes were not)
The script stops if one of these was not adopted. Classifier, severity, search for network alerts, technique ranking and Gemini's prompts are those of v11.

Usage: python scripts/build_pipeline_v12.py   -> configs/flow_pipeline_v12.json
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW = ROOT / "configs/flow_pipeline_v11.json", ROOT / "configs/flow_pipeline_v12.json"
MEAN = "mean_f1_of_the_nine_attack_names"


def saved(relative: str) -> dict:
    return json.loads((ROOT / "results" / relative).read_text(encoding="utf-8"))


def changes() -> list[str]:
    choice, report, rule, numbers, joined, own, lines = (saved(f) for f in (
        "all_names_v2/choice.json", "all_names_v2/test_report.json", "guess_rule_v1/summary.json", "invented_numbers_v1/summary.json", "joined_detector_v1/summary.json", "guide_deferral_v1/summary.json",
        "search_injection_v3/summary.json"))
    if not (all(choice["adopted"].values()) and rule["adopted"] and numbers["adopted"] and joined["adopted"] and own["reading"]["own limit"] == "holds" and 3 in lines["adopted"]["list per line"] and not lines["adopted"]["new way"]):
        raise SystemExit("One of the improvements was not adopted.")
    f1 = lambda way, name: f"{report['result'][way]['per_name'][name]['f1']:.2f}"  # noqa: E731
    mean = lambda way: f"{report['result'][way][MEAN]:.2f}"  # noqa: E731
    second, clean, hidden = rule["second_study_with_second_reading"], joined["summary"]["clean"], joined["summary"]["5% attacks inside"]
    false = [k for k in numbers["planted"] if k != "real, not a candidate"]
    refused = {v: sum(numbers["outcome"][v][k]["refused"] for k in false) for v in ("v11", "with the change")}
    limit, recall = own["ways"]["5% allowed"]["own limit"], lines["recall"]
    worst = min(recall[case]["now"] for case in recall if case not in ("clean", "attacked"))
    return [
        "Attack names: each name has its own way (only the classifier's answer, the boosted model, or both), chosen on the training file, so that no name is recognised worse than with one name. If the destination port "
        f"of a flow is known, a model that learned with it is used. In the one report on the official test file the mean F1 of the nine names is {mean('without port')}, with the port {mean('with port')} (v11: {mean('v11')}); "
        f"Worms {f1('without port', 'Worms')} (v11: {f1('v11', 'Worms')}), Shellcode {f1('without port', 'Shellcode')} and with the port {f1('with port', 'Shellcode')} (v11: {f1('v11', 'Shellcode')}) (results/all_names_v2). "
        "The names change neither the category nor the severity nor the decision.",
        "Gemini (optional): a guess that names the attack category of its own cited lines, and that the second reader accepts, keeps no mark of the word check and the entailment model. "
        f"On {second['good'] + second['unsupported']} judged statements {second['good_marked'][1]} of {second['good']} good ones are marked instead of {second['good_marked'][0]}, and all {second['unsupported_marked'][1]} unsupported ones stay "
        "marked (results/guess_rule_v1).",
        "Gemini (optional): an answer that names a technique number that ATT&CK does not have is refused, wherever the number stands and however it is written (src/ai/number_check.py). "
        f"Of {sum(numbers['planted'][k] for k in false):,} planted numbers {refused['with the change']:,} are refused (v11: {refused['v11']:,}), and none of {sum(u['answers'] for u in numbers['unchanged_answers_refused'].values())} real answers "
        "is refused by mistake (results/invented_numbers_v1).",
        f"Another network: the app can learn from a recording of its ordinary traffic and 20 answers together (src/pipeline/joined_detector.py). On {len(joined['captures'])} recordings that were never used before the mean ROC-AUC is "
        f"{clean['joined']['mean']:.2f}, {clean['joined']['lowest_capture'][1]:.2f} on the hardest one, and {hidden['joined']['mean']:.2f} with 5% of attacks hidden in the recording (ordinary traffic alone: {clean['ordinary']['mean']:.2f}, "
        f"{clean['ordinary']['lowest_capture'][1]:.2f}, {hidden['ordinary']['mean']:.2f}) (results/joined_detector_v1). It changes no result of the pipeline.",
        "Limit for recommendations: once 100 decisions of the organisation's own analysts are saved, the app works out from them how sure it must be there (src/pipeline/own_limit.py). It can only send more alerts to a person. "
        f"On real incidents of {own['test']['organisations']} other organisations {limit['share_with_a_recommendation']:.0%} of the later incidents got a recommendation and {limit['wrong_among_them']:.1%} of these were wrong; without a limit "
        f"{own['if_every_incident_got_a_recommendation']['wrong']:.0%} (results/guide_deferral_v1).",
        "Typed incidents: the app also lists what every log line points to on its own. A planted line can add an entry there but never remove one. The five best techniques are found as in v11: with 10 to 30 planted lines a right "
        f"technique is among them in {recall['attacked']['now']:.3f} of the cases, in the worst of four attacks in {worst:.3f}, and without planted lines in {recall['clean']['now']:.3f}. Votes that fade gave no gain "
        "and are not used (results/search_injection_v3).",
        "Priority for the organisation: beside the learned table the app offers the one of NIST SP 800-30 and an own table (results/priority_outside_check_v1).",
        "Classifier, severity, search and technique ranking for network alerts, and Gemini's prompts are unchanged, so results measured with v11 also describe v12, except for the names shown beside the category and the marks on "
        "Gemini's statements."]


def main() -> None:
    old = json.loads(OLD.read_text(encoding="utf-8"))
    new = {"pipeline_version": "flow_triage_v12", "generation_pipeline_version": old["generation_pipeline_version"], "changes_from_v11": changes(),
           **{k: v for k, v in old.items() if k not in ("pipeline_version", "generation_pipeline_version")}}
    new |= {"all_names": "models/unsw_nb15_all_names_v2", "clear_category_guesses": True, "refuse_unknown_numbers": True}
    NEW.write_text(json.dumps(new, indent=1), encoding="utf-8")
    print(f"Wrote {NEW}")


if __name__ == "__main__":
    main()
