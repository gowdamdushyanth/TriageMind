"""Write the settings of pipeline v10 from the saved results (27 Dec 2026).

Nothing is chosen here. Three improvements were each tested on their own, by a plan that was written before the test:
  1. the technique ranking uses what people accepted for earlier alerts   results/feedback_ranking_v2 (adopted), effect.json for the whole test file
  2. the checker of Gemini's claims reads the evidence as sentences       results/fact_checkers_v1 (adopted)
  3. alerts that look the same are checked in groups                      results/alert_groups_v2 (offered in the app)
The script stops if one of them was not adopted. Classifier, severity, search, Gemini's prompt and its list of techniques are those of v9.

Usage: python scripts/build_pipeline_v10.py   -> configs/flow_pipeline_v10.json
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW, FEEDBACK = ROOT / "configs/flow_pipeline_v9.json", ROOT / "configs/flow_pipeline_v10.json", "configs/technique_feedback_v1.json"
RULE = "otherwise -> Recommendation with the top verified technique and its ATT&CK mitigations"
NEW_RULES = [
    "the techniques are ranked by the search and by what people accepted for earlier alerts of the same predicted category; the first of this ranking is the only one that may be recommended",
    "chance that people accept it, computed from their ratings, >= 0.70 -> Recommendation with its ATT&CK mitigations",
    "it is also the first of the search, and mapping confidence C(x) >= tau_map (flow estimator) -> Recommendation with its ATT&CK mitigations",
    "otherwise, also if no candidate is verified -> Human Analyst Review Required"]


def saved(relative: str) -> dict:
    return json.loads((ROOT / "results" / relative).read_text(encoding="utf-8"))


def changes() -> list[str]:
    ranking, effect, checker, groups = saved("feedback_ranking_v2/summary.json"), saved("feedback_ranking_v2/effect.json"), saved("fact_checkers_v1/summary.json"), saved("alert_groups_v2/summary.json")
    if not (ranking["adoption"]["adopted"] and checker["adoption"]["adopted"] and groups["offered_in_the_app"] and checker["chosen"] == "base_plain"):
        raise SystemExit("One of the improvements was not adopted.")
    first, before, after = ranking["first_technique_accepted"], ranking["today"], ranking["with_the_ratings"]
    right = lambda p: round(p["accepted"] * p["accepted_top1_precision"])  # noqa: E731
    old, new, queue = checker["present_check"], checker["chosen_check"], groups["grouped_queue"]
    return [
        f"ATT&CK technique: the ranking also uses what people accepted for earlier alerts of the same type ({FEEDBACK}, src/retrieval/feedback_ranking.py). Checked by leaving out one "
        f"alert at a time on the {ranking['alerts']} rated alerts, the first technique is accepted for {first['new_right']}, with the search alone for {first['search_right']}. "
        f"{after['accepted']} alerts get a recommendation and {right(after)} of these are right; before, {right(before)} of {before['accepted']}. The rule was written after a first version was seen on the same "
        f"alerts, so new alerts would be a harder test (results/feedback_ranking_v2). On the official test file {effect['with_the_ratings']['recommendation']:.1%} of the flows get a recommendation instead of "
        f"{effect['today']['recommendation']:.1%}, and {effect['with_the_ratings']['review']:.1%} go to an analyst instead of {effect['today']['review']:.1%}. Gemini still gets the first five of the search, because its answers were judged with these.",
        f"Gemini (optional): the model that marks weak claims reads the cited lines as sentences (src/ai/plain_evidence.py), with its own cut-off. On 200 judged claims it wrongly marks "
        f"{new['supported_marked'][0]} of {new['supported_marked'][1]} good claims instead of {old['supported_marked'][0]}, and still finds {new['unsupported_marked'][0]} of the {new['unsupported_marked'][1]} bad ones "
        "(results/fact_checkers_v1). A mark never changes the status of an answer.",
        f"Many flows at once: alerts that look the same can be checked as a group (src/pipeline/alert_groups.py). In the queue of the official test file {queue['opened_share']:.0%} of the {queue['alerts']:,} alerts had to be "
        f"opened, and no attack was closed by mistake if the analyst's answers are right (results/alert_groups_v2). No alert is closed without a look.",
        "Classifier, severity, search and prompts are unchanged, so results measured with v9 also describe v10, except for the recommended technique, the share of alerts sent to an analyst and the marks on Gemini's claims."]


def main() -> None:
    old = json.loads(OLD.read_text(encoding="utf-8"))
    if old["decision_rule"][-1] != RULE:
        raise SystemExit("The decision rule of v9 is not the expected one.")
    checker = saved("fact_checkers_v1/summary.json")
    skip = ("pipeline_version", "generation_pipeline_version", "accepted_techniques")  # the list of accepted techniques is now part of the ranking
    new = {"pipeline_version": "flow_triage_v10", "generation_pipeline_version": old["generation_pipeline_version"], "changes_from_v9": changes(), **{k: v for k, v in old.items() if k not in skip}}
    new["technique_feedback"] = FEEDBACK
    new["entailment_check"] = {**old["entailment_check"], "cutoff": checker["cutoff"], "evidence": "plain sentences"}
    new["decision_rule"] = [*old["decision_rule"][:2], *NEW_RULES]
    NEW.write_text(json.dumps(new, indent=1), encoding="utf-8")
    print(f"Wrote {NEW}")


if __name__ == "__main__":
    main()
