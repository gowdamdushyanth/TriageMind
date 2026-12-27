"""Results of the checks added after the guide's review (23 Dec 2026), read from their saved summary files.

Each function draws one block inside a section of the Research Results page and draws nothing when its file is missing.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from . import data as store
from . import ui


def _source(path: str) -> None:
    st.caption(f"Source: {path}")


def _interval(pair) -> str:
    return f"{pair[0]:.2f} to {pair[1]:.2f}"


def ensemble_shap() -> None:
    path, csv = "results/ensemble_shap_v1/summary.json", "results/ensemble_shap_v1/global_feature_ranking.csv"
    data, ranking = store.load(path), store.load_csv(csv)
    if not data or ranking is None:
        return
    st.subheader("SHAP values for the app's whole classifier")
    top = ranking.head(12).rename(columns={"field": "feature", "mean_abs_shap": "importance"})
    ui.show(ui.bars(top, "feature", "importance", fmt=".3f", title="mean absolute SHAP value", row_height=26),
            "Two Random Forests and XGBoost, averaged and calibrated, as the app uses them")
    single, perm = data["comparison"]["single_forest_shap"], data["comparison"]["whole_classifier_permutation"]
    st.write(f"{data['flows_explained']} test flows were explained, against {data['background_flows']} training flows as the background. "
             f"The order of the fields agrees well with the single Random Forest's SHAP values (Spearman {single['spearman']:.3f}, "
             f"{len(single['shared_top10'])} of the top 10 shared) and less with permutation importance (Spearman {perm['spearman']:.3f}, "
             f"{len(perm['shared_top10'])} of the top 10 shared).")
    st.caption("The permutation explainer of the shap library uses only the probabilities that the app shows. For every flow, the base value plus "
               f"its SHAP values equals that probability (largest error {data['additivity_max_abs_error']:.0e}).")
    _source(f"{path}; {csv}")


SEVERITY_SCHEMES = {"suricata_priority": "Suricata priority of the predicted category", "impact_x_confidence": "Impact x confidence, cut-offs tuned per fold",
                    "learned": "Learned model (the app)"}


def severity_established() -> None:
    path = "results/severity_established_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Compared with established ways of rating alerts")
    rows = []
    for key, name in SEVERITY_SCHEMES.items():
        part = data["cross_validated"][key]
        gain = part["learned_minus_this"]
        rows.append({"method": name, "macro-F1": f"{part['macro_f1']['mean']:.3f}", "95% interval": _interval(part["macro_f1_ci95"]),
                     "serious alerts found": f"{part['serious_caught']['mean']:.0%}", "serious alarms that are serious": f"{part['serious_alarms_correct']['mean']:.0%}",
                     "learned model better by": "–" if key == "learned" else f"{gain['macro_f1']:.3f} ({_interval(gain['ci95'])})"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"The same {data['alerts']} rated alerts and folds as the table above. The Suricata priority comes from the class type that matches each "
               "category in Suricata's classification.config; nothing is fitted. Impact x confidence is the score of risk-based alerting in Splunk's "
               "security content, with the impact from the Suricata priority and the confidence from the classifier.")
    _source(path)


def success_signs() -> None:
    path = "results/success_signs_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Signs that an attack succeeded")
    rows = []
    for count, part in data["per_number_of_signs"].items():
        serious = part["high_or_critical"][0]
        rows.append({"signs": count, "alerts": part["alerts"], "rated High or Critical": f"{serious} ({serious / part['alerts']:.0%})",
                     "rated Critical": part["critical"][0]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    tau = data["kendall_tau_b_signs_vs_label"]
    st.write(f"The four signs are a completed session, an important service, at least 10,000 bytes sent back and an FTP login. The more signs an alert "
             f"has, the higher the reviewers rated it (Kendall's tau {tau['tau']:.2f}, 95% interval {_interval(tau['ci95'])}). The triage report lists them "
             "beside the severity.")
    st.caption("Not an independent test: the reviewers' guide names these signs, and the third round was chosen to hold likely Critical alerts.")
    _source(path)


REVIEW_OPTIONS = {"A_category_only": "A: report the category of every such alert, no technique", "B_generic_list": "B: a fixed list (T1190, T1499) for Generic alerts only"}


def review_reduction() -> None:
    path = "results/review_reduction_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Can fewer alerts go to an analyst without less safety?")
    base = data["baseline"]
    rows = [{"option": "Today", "sent to an analyst": f"{base['review_share']:.1%}", "attacks closed as no attack": base["attacks_closed_as_no_attack"],
             "newly answered alerts that are attacks": f"{base['present_recommendations_really_attacks']['share']:.1%} (recommendations)",
             "with the right category": f"{base['present_recommendations_right_category']['share']:.1%} (recommendations)", "safe by the rule": "–"}]
    for key, name in REVIEW_OPTIONS.items():
        part = data["options"][key]
        rows.append({"option": name, "sent to an analyst": f"{part['review_share_after']:.1%}", "attacks closed as no attack": part["attacks_closed_as_no_attack_after"],
                     "newly answered alerts that are attacks": f"{part['newly_answered_really_attacks']['share']:.1%}",
                     "with the right category": f"{part['newly_answered_right_category']['share']:.1%}",
                     "safe by the rule": "yes" if part["does_not_compromise_security_by_the_rule"] else "no"})
    ui.text_table(pd.DataFrame(rows))
    listed = data["options"]["B_generic_list"]
    st.caption(f"Option B is safe by the rule fixed beforehand, but its list is not supported by the ratings: on the {listed['rated_generic_alerts']} rated "
               f"Generic alerts both reviewers judged a listed technique relevant {listed['alerts_with_a_relevant_listed_technique']['strict']} time(s). The app "
               "therefore offers a setting that reports such Generic alerts as 'Attack confirmed; technique not verified', with no technique. This "
               "combination was chosen after the results were seen, and it is off by default.")
    _source(path)


def disjoint_splits() -> None:
    path = "results/disjoint_splits_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Splits by capture, time and host")
    rows = []
    for key, label in (("test_February", "UNSW-NB15, tested on February"), ("test_January", "UNSW-NB15, tested on January")):
        part = data["A_unsw_capture_disjoint"][key]
        gap = part["macro_f1_same_minus_other"]
        rows.append({"test": label + " (macro-F1, ten categories)", "trained on the same part": f"{part['models']['same']['macro_f1']:.3f}",
                     "trained on the other part": f"{part['models']['other']['macro_f1']:.3f}", "difference": f"{gap['mean']:.3f} ({_interval(gap['ci95'])})"})
    bot = data["B_bot_iot_time_disjoint"]["protect_later_half_labels_from_earlier"]
    for k in ("k=50", "k=200"):
        if isinstance(bot.get(k), dict):
            rows.append({"test": f"BoT-IoT, later half, {k[2:]} labels (ROC-AUC)", "trained on the same part": f"{bot[k]['same']['roc_auc_mean']:.3f}",
                         "trained on the other part": f"{bot[k]['disjoint']['roc_auc_mean']:.3f}",
                         "difference": f"{bot[k]['same']['roc_auc_mean'] - bot[k]['disjoint']['roc_auc_mean']:.3f}"})
    for key, label in (("protect_group_0_labels_from_group_1", "first"), ("protect_group_1_labels_from_group_0", "second")):
        part = data["C_ton_iot_host_disjoint"][key]
        for k in ("k=50", "k=200", "k=1000"):
            rows.append({"test": f"ToN-IoT, {label} host group, {k[2:]} labels (ROC-AUC)", "trained on the same part": f"{part[k]['same']['roc_auc_mean']:.3f}",
                         "trained on the other part": f"{part[k]['disjoint']['roc_auc_mean']:.3f}",
                         "difference": f"{part[k]['same']['roc_auc_mean'] - part[k]['disjoint']['roc_auc_mean']:.3f}"})
    ui.text_table(pd.DataFrame(rows))
    st.caption("Both models of a row are scored on exactly the same test flows, which neither has seen. A split by capture, time or host is harder than "
               "a random split, so the random splits above are optimistic.")
    _source(path)


def shared_severity() -> None:
    path = "results/severity_shared_fields_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Severity on inputs that UNSW-NB15 and ToN-IoT both record")
    names = {"shared_raw": "Shared inputs, raw values", "shared_percentile": "Shared inputs, percentiles", "app_level_model": "The app's level model (42 fields)"}
    rows = [{"model": name, "macro-F1": f"{data['cv'][key]['macro_f1']['mean']:.3f}", "95% interval": _interval(data["cv"][key]["macro_f1_95"]),
             "serious alerts found": f"{data['cv'][key]['recall_High']['mean']:.0%}",
             "minus the app's model": f"{data['cv'][key]['minus_app_macro_f1']:.3f} ({_interval(data['cv'][key]['minus_app_95'])})" if "minus_app_macro_f1" in data["cv"][key] else "–"}
            for key, name in names.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Cross-validated on the {data['alerts']} rated UNSW-NB15 alerts. The shared model was then frozen, and its levels for 80 ToN-IoT flows "
               "were saved before any rating. The rated test is in the next block.")
    _source(path)


def _count(triple) -> str:
    """'k of n' for a [hits, total, interval] result."""
    return f"{triple[0]} of {triple[1]}"


ROUND4_METHODS = {"app_v6": "The app (rule for Critical, v6)", "earlier_rule": "Earlier rule (R(x) at least 0.75)",
                  "formula": "The formula's own level", "always_low": "Always Low"}


def severity_round4() -> None:
    path = "results/human_study_v1/severity_round4/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Round 4: does the rule for Critical hold on new alerts?")
    agree = data["agreement_r1_r2"]
    counts = data["level_counts"]
    st.write(f"{data['flows']} new alerts, rated by two reviewers alone; a third rated the {data['rated_by_r3']} alerts on which they differed. "
             f"The two agreed on {agree['severity_percent_agreement']:.0%} of the alerts (Cohen's kappa {agree['severity_kappa']:.2f}, "
             f"{_interval(agree['severity_kappa_ci95'])}). Final levels: " + ", ".join(f"{counts[k]} {k}" for k in ("Low", "Medium", "High", "Critical")) + ".")
    rows = []
    for key, name in ROUND4_METHODS.items():
        part = data["models"][key]
        rows.append({"method": name, "Critical found": _count(part["critical_recall"]),
                     "Critical calls that are Critical": _count(part["critical_precision"]) if part["critical_precision"][1] else "none called",
                     "High or Critical found": _count(part["high_plus_recall"]),
                     "macro-F1 (Low, Medium, High+)": f"{part['macro_f1']['mean']:.3f}", "95% interval": _interval(part["macro_f1_95"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(f"**Reading fixed before the ratings: {data['reading_rule_for_critical']}.** The rule needs at least 5 Critical labels to be judged. "
                f"Only {counts['Critical']} of the {data['flows']} alerts were rated Critical, although half of them were chosen to match the rule's pattern.")
    st.caption("The rule for Critical marked many more alerts as Critical than the reviewers did. The set was enriched with serious flows, so the "
               "numbers describe serious alerts, not the test file, and they are not pooled with earlier rounds.")
    _source(path)


def severity_round5() -> None:
    path, rule_path = "results/human_study_v1/severity_round5/summary.json", "results/critical_rule_v8/summary.json"
    data, decided = store.load(path), store.load(rule_path)
    if not data:
        return
    st.subheader("Round 5: a stricter rule for Critical")
    st.write(f"All {data['flows']} unused attack alerts of the test file with at least 800,000 returned bytes on an important service. Two reviewers rated them alone "
             f"and agreed on {data['exact_agreement_r1_r2']}; a third rated the other {data['rated_by_r3']}. Final levels: "
             + ", ".join(f"{v} {k}" for k, v in data["level_counts"].items() if v) + ".")
    rows = [{"returned bytes": f"at least {int(cut):,}", "alerts": part["alerts"], "rated Critical": f"{part['critical']} ({part['critical'] / part['alerts']:.0%})",
             "95% interval": _interval(part["wilson_95"]), "reading fixed before the ratings": part["reading"]}
            for cut, part in data["at_least_returned_bytes"].items() if part["alerts"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if decided:
        old, new, whole = decided["earlier_610"]["v6"], decided["earlier_610"]["v8"], decided["official_test_file"]["called_critical"]
        ui.kpis([("Critical calls that are right", f"{old['right']} of {old['called']} → {new['right']} of {new['called']}", "610 earlier ratings, old → stricter rule"),
                 ("Critical alerts found", f"{old['right']} of {old['critical']} → {new['right']} of {new['critical']}", "the others stay High with a hint"),
                 ("Critical on the test file", f"{whole['v6']} → {whole['v8']}", f"of {decided['official_test_file']['flows']:,} flows")])
        later = " Round 6 (below) added a lower limit for Exploits and Worms." if (store.load("results/critical_rule_v9/summary.json") or {}).get("adopted") else ""
        st.caption(f"The stricter rule is {'used' if decided['adopted'] else 'not used'} in the app.{later} The round shows how often such an extreme alert is Critical. "
                   "It cannot show how many Critical alerts the rule misses; the earlier ratings show that it misses most of the smaller ones.")
    _source(f"{path}; {rule_path}" if decided else path)


def severity_round6() -> None:
    path, rule_path = "results/human_study_v1/severity_round6/summary.json", "results/critical_rule_v9/summary.json"
    data, decided = store.load(path), store.load(rule_path)
    if not data:
        return
    st.subheader("Round 6: a clear border between High and Critical")
    st.write(f"The reviewers' guide now says where High ends: Critical needs an effect that the record itself shows. Two reviewers rated {data['flows']} new alerts with large "
             f"replies alone and agreed on {data['exact_agreement_r1_r2']}; a third rated the other {data['rated_by_r3']}.")
    names = {"medium": "400,000 to 799,999 (Exploits, Worms)", "strong": "at least 1,000,000"}
    st.dataframe(pd.DataFrame([{"returned bytes": name, "alerts": part["alerts"], "rated Critical": f"{part['critical']} ({part['critical'] / part['alerts']:.0%})",
                                "95% interval": _interval(part["wilson_95"]), "reading fixed before the ratings": part["reading"]}
                               for key, name in names.items() for part in [data["groups"][key]]]), hide_index=True, width="stretch")
    if decided:
        old, new = decided["earlier_rounds"]["v8"], decided["earlier_rounds"]["v9"]
        one, two = (decided["round_6"]["critical_of_rated_by_each_reviewer_alone"][f"reviewer_{s}"]["medium"] for s in (1, 2))
        st.write(f"So, by the plan of this round, the limit {'fell' if decided['adopted'] else 'did not fall'} to 400,000 bytes for alerts that the app calls Exploits or Worms. "
                 f"On the test file {new['official_test_file']} flows are now Critical instead of {old['official_test_file']}.")
        before = new["earlier_610"]
        st.caption(f"Two limits. The border decides much: in the first four rounds, made before the guide had it, only {before['right']} of the {before['called']} alerts that this rule calls Critical were rated "
                   f"Critical. And the reviewers were not equally sure: alone, reviewer 1 rated {one[0]} of the {one[1]} medium-size replies Critical, and reviewer 2 rated {two[0]} so.")
    _source(f"{path}; {rule_path}" if decided else path)


def recommended_steps() -> None:
    path = "results/human_study_v1/grounding_actions_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Third Gemini run: every recommended step needs a reason")
    old, new, gap = data["rates"]["old"], data["rates"]["new"], data["new_minus_old"]
    st.write(f"A prompt rule asks Gemini to say the reason of each step and to leave out a step without one. The same alerts were answered again. Two reviewers judged the {data['items']} "
             f"old and new steps mixed together, without knowing which was which; a third decided {data['decided_by_third_person']}.")
    ui.kpis([("Steps not supported", f"{old['rate']:.1%} → {new['rate']:.1%}", f"{old['unsupported']} of {old['steps']} → {new['unsupported']} of {new['steps']}"),
             ("Difference", f"{100 * gap['value']:+.1f} points", f"95% interval {100 * gap['ci95'][0]:+.1f} to {100 * gap['ci95'][1]:+.1f}"),
             ("Steps per answer", f"{old['steps'] / data['without_people']['old']['answers']:.1f} → {new['steps'] / data['without_people']['new']['answers']:.1f}", "fewer, by design")])
    st.caption(f"The new prompt is {'used' if data['adoption']['adopted'] else 'not used'} in the app for network alerts. The rule was written after the rejected steps of these same alerts "
               "had been read, so this shows that the correction works there; it is not a test on new alerts. The other statements of the new answers were checked by machine only.")
    _source(path)


def second_gemini_review() -> None:
    path, checks_path = "results/human_study_v1/grounding_strict_v1/summary.json", "results/human_study_v1/grounding_strict_v1/checks.json"
    data, checks = store.load(path), store.load(checks_path)
    if not data:
        return
    st.subheader("Second Gemini run, judged by people")
    st.write(f"Gemini answered {data['flows']} other alerts with stricter evidence rules. Two reviewers judged {data['items']:,} items and agreed on "
             f"{data['agreement']:.1%} (Cohen's kappa {data['cohen_kappa']:.2f}); a third decided {data['decided_by_third_person']}.")
    names = {"rag": "With ATT&CK retrieval (RAG)", "llm_only": "Without retrieval", "rag_completed": "RAG, citations completed", "llm_only_completed": "Without retrieval, citations completed"}
    rows = [{"answers": name, "claims supported": f"{part['grounded_claim_rate']['value']:.1%}",
             "95% interval": " to ".join(f"{x:.1%}" for x in part["grounded_claim_rate"]["ci95"]),
             "recommendations not supported": f"{part['unsupported_action_rate']['value']:.1%}"} for key, name in names.items() for part in [data["results"][key]]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    gap, effect = data["rag_minus_llm_only"]["grounded_claim_rate"], data["citation_completion"]["rag"]
    st.write(f"RAG minus no retrieval: {100 * gap['value']:+.1f} points ({100 * gap['ci95'][0]:+.1f} to {100 * gap['ci95'][1]:+.1f}). Completing the citations changed {effect['changed']} RAG "
             f"statements: {effect['repaired']} became supported and {effect['broken']} lost support, so by the rule fixed beforehand it is "
             f"{'used' if data['completion_adopted_by_the_rule'] else 'not used'}.")
    if checks:
        spread = [block["rag"]["grounded_claim_rate"] for block in checks["results"].values()]
        st.caption(f"Computed again for each half and each reviewer alone, the share of supported RAG claims lies between {min(spread):.1%} and {max(spread):.1%}.")
    st.caption("The alerts, the prompts and the pipeline differ from the first run, so a difference between the two runs is not credited to one of these changes.")
    _source(f"{path}; {checks_path}" if checks else path)


TONIOT_MODELS = {"shared_raw": "Shared inputs, raw values (the frozen model)", "shared_percentile": "Shared inputs, percentiles",
                 "type_level": "Fixed level per attack type (Suricata priority)", "always_low": "Always Low"}


def toniot_severity() -> None:
    path = "results/human_study_v1/severity_toniot/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Severity on ToN-IoT, rated by people")
    agree, counts = data["agreement_r1_r2"], data["level_counts"]
    st.write(f"{data['flows']} ToN-IoT flows, 8 per type, rated with the same guide as the UNSW-NB15 rounds. The two reviewers agreed on "
             f"{agree['severity_percent_agreement']:.0%} of them (Cohen's kappa {agree['severity_kappa']:.2f}); a third rated the "
             f"{data['rated_by_r3']} others. Final levels: " + ", ".join(f"{counts[k]} {k}" for k in ("Low", "Medium", "High", "Critical")) + ".")
    rows = []
    for key, name in TONIOT_MODELS.items():
        part = data["models"][key]
        rows.append({"model": name, "macro-F1": f"{part['macro_f1']['mean']:.3f}", "95% interval": _interval(part["macro_f1_95"]),
                     "High or Critical found": _count(part["high_plus_recall"]),
                     "better than the fixed level by": f"{part['minus_type_level']:.3f} ({_interval(part['minus_type_level_95'])})" if "minus_type_level" in part else "–"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    rule = data["critical_rule"]
    st.markdown(f"**Reading fixed before the ratings: {data['reading']}.** It carries over if the raw model's macro-F1 is at least the lower end of its "
                f"UNSW-NB15 interval ({data['unsw_cv_lower_bound']:.3f}) and its gain over the fixed level per type has a 95% interval above zero; "
                f"conditions met: {', '.join('yes' if c else 'no' for c in data['conditions_met'])}.")
    st.caption(f"The rule for Critical found {rule['recall'][0]} of the {rule['recall'][1]} Critical flows ({rule['precision'][1]} flows called Critical). "
               "Only the shared fields were used, so this says nothing about the 42-field model of the app.")
    _source(path)


IMPORTANCE_ORDER = ("Low", "Medium", "High", "Critical")


def priority_review() -> None:
    path = "results/human_study_v1/priority_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Priority for an organisation, rated by people")
    st.write(f"{data['cases']} cases: an alert with its flow severity and the machine it targeted, from an imagined company's list of assets. "
             "Two reviewers chose the priority for this company. The table of the app was never shown.")
    rows = [{"reviewer": slot.replace("_", " ").capitalize(), "the app's table agrees": f"{part['table_exact']:.0%}",
             "flow severity alone agrees": f"{part['baseline_exact']:.0%}",
             "table minus severity alone": f"{part['table_minus_baseline']:+.3f} ({_interval(part['table_minus_baseline_95'])})",
             "table within one level": f"{part['table_within_one']:.0%}"}
            for slot, part in data["per_reviewer"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    change = data["change_by_importance"]
    implied = [{"importance of the target": level, "reviewers' change (levels)": f"{change[level]['reviewers_mean_change']:+.2f} ({_interval(change[level]['ci95'])})",
                "the app's change (levels)": f"{change[level]['table_mean_change']:+.2f}"} for level in IMPORTANCE_ORDER]
    st.dataframe(pd.DataFrame(implied), hide_index=True, width="stretch")
    st.markdown(f"**Reading fixed before the ratings: {data['reading']}.** The table would be supported if its gain over the flow severity alone had a "
                "95% interval above zero for both reviewers.")
    st.caption(f"The two reviewers agreed with each other on {data['reviewers_exact_agreement']:.0%} of the cases (weighted kappa "
               f"{data['reviewers_kappa_linear']:.2f}). They lowered the priority for unimportant machines more than the table does and raised it "
               "less for important ones. The app then used a table learned from these cases; see below.")
    _source(path)
    _learned_priority()


def _learned_priority() -> None:
    path = "results/learned_priority_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("A priority table learned from these cases")
    agree, gain = data["exact_agreement"], data["gain_over_the_present_table"]
    learned, before = agree["learned, left out"], agree["present table"]
    st.write(f"The table set by hand did not follow the reviewers, so a new one was learned from their {data['cases']} choices. Each case was judged by a table that had not seen "
             f"it. The learned table then agrees with reviewer 1 on {learned['reviewer_1']} cases instead of {before['reviewer_1']}, and with reviewer 2 on {learned['reviewer_2']} instead of "
             f"{before['reviewer_2']}. {'The app now uses it.' if data['adopted'] else 'The app does not use it.'}")
    names = {"severity alone": "Flow severity alone", "present table": "Table set by hand (earlier)", "learned, left out": "Learned table, case left out"}
    ui.text_table(pd.DataFrame([{"way": name, "agrees with reviewer 1": f"{agree[key]['reviewer_1']} of {data['cases']}", "agrees with reviewer 2": f"{agree[key]['reviewer_2']} of {data['cases']}",
                                 "within one level (1 and 2)": f"{agree[key]['within one level']['reviewer_1']} and {agree[key]['within one level']['reviewer_2']}"} for key, name in names.items()]))
    crossed = list(data["learned_from_one_person"].values())
    st.caption(f"Gain over the earlier table: {gain['reviewer_1']['difference']:+.2f} ({_interval(gain['reviewer_1']['ci95'])}) and {gain['reviewer_2']['difference']:+.2f} "
               f"({_interval(gain['reviewer_2']['ci95'])}). Learned from one reviewer and judged by the other, the table is right for {crossed[0]} and {crossed[1]} cases; the two reviewers agree with each "
               f"other on {data['reviewers_agree_with_each_other']}. The cases are about one imagined company, and no new cases were rated.")
    _source(path)


def minority_ports() -> None:
    path = "results/minority_ports_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Would port numbers help the small categories?")
    names = {"fields_42": "42 fields (as the app)", "fields_42_dsport": "+ destination port", "fields_42_dsport_sport": "+ both ports"}
    rows = []
    for key, label in (("test_February", "Tested on February"), ("test_January", "Tested on January")):
        part = data[key]
        for inputs, name in names.items():
            gain = part.get(f"macro_f1_{inputs}_minus_fields_42")
            rows.append({"test": label, "inputs": name, "macro-F1": f"{part['inputs'][inputs]['macro_f1']:.3f}",
                         "mean recall, six smallest categories": f"{part['inputs'][inputs]['mean_recall_six_smallest']:.2f}",
                         "gain over 42 fields": f"{gain['mean']:+.3f} ({_interval(gain['ci95'])})" if gain else "–"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Trained on one capture session of the full UNSW-NB15 records and tested on unseen records of the other. The ports help by the rule fixed "
               f"beforehand ({'yes' if data['ports_help_the_minority_categories_by_the_rule'] else 'no'}), but the official files have no ports, so the app "
               "is not changed.")
    _source(path)


def category_list() -> None:
    path = "results/category_sets_v1/summary.json"
    data, details = store.load(path), store.load("results/category_sets_v1/details.json")
    if not data or not details:
        return
    right, average = data["official_test"]["right"], details["macro_average"]
    st.subheader("One answer, or a short list of possible types")
    st.write(f"Some attack types look the same in the flow data. The app therefore also names other possible types. The right type is in this list for "
             f"{right['list']['attacks']:.0%} of the attacks in the official test file. The single answer is right for {right['single_answer']['attacks']:.0%}. "
             f"The list has {data['official_test']['lists']['length_attacks']:.1f} names on average.")
    each = {name: right[key]["each"] for key, name in (("single_answer", "Single answer"), ("list", "Short list"))}
    order = sorted(data["classes"], key=lambda c: each["Short list"][c] - each["Single answer"][c], reverse=True)
    long = pd.DataFrame([{"type": c, "answer": name, "share right": values[c]} for c in order for name, values in each.items()])
    ui.show(ui.grouped_bars(long, "type", "share right", "answer", list(each), fmt=".0%", domain=(0, 1)), "How often the right type is named")
    st.dataframe(pd.DataFrame([{"true type": c, "single answer": f"{each['Single answer'][c]:.1%}", "two most likely types": f"{right['two_most_likely']['each'][c]:.1%}",
                                "short list": f"{each['Short list'][c]:.1%}", "names in the list": f"{details['length_by_true_category'][c]:.1f}"} for c in order]),
                 hide_index=True, width="stretch")
    st.caption(f"The limits were set on held-out training flows to keep the right type for {data['target']:.0%} of the flows of every type. On the test file it is "
               f"{right['list']['all']:.0%} of all flows, because the two files differ. Averaged over the ten types: {average['list']:.0%} with the list, "
               f"{average['single_answer']:.0%} with one answer. Always naming the two most likely types is right as often on attacks "
               f"({right['two_most_likely']['attacks']:.0%}), but misses most Analysis and Backdoor flows. The list changes neither severity nor decision.")
    _source(path)


def label_choice() -> None:
    path = "results/label_choice_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Which flows should be labelled first?")
    names = {"random": "By chance", "groups": "One from each group", "unsure": "Least sure"}
    rows = [{"network": network, "flows": int(k), "way": names[way], "ROC-AUC": value["roc_auc_mean"], "lowest": value["roc_auc_lowest"]}
            for key, value in data["results"].items() for network, way, k in [key.split(" | ")]]
    frame, gap = pd.DataFrame(rows), data["against_random"]["BoT-IoT | groups | 50"]
    st.write("Put the unlabelled flows into 50 groups and label one typical flow from each. On BoT-IoT this beats a choice by chance by "
             f"{gap['mean_difference']:.2f} ROC-AUC ({_interval(gap['ci95'])}). On ToN-IoT both ways do equally well.")
    ui.show(ui.grouped_bars(frame[frame["flows"] == 50], "network", "ROC-AUC", "way", list(names.values()), fmt=".2f", domain=(0, 1)), "50 labelled flows")
    ui.text_table(frame.assign(score=[f"{r:.3f} (lowest {low:.3f})" for r, low in zip(frame["ROC-AUC"], frame["lowest"])])
                  .pivot(index=["network", "flows"], columns="way", values="score")[list(names.values())].reset_index())
    st.caption(f"Mean of {data['repeats']} repeats. The flows were chosen without looking at any label. {data['attack_share']['BoT-IoT']:.0%} of the BoT-IoT flows "
               "are attacks, so a choice by chance often finds no normal flow. Ten flows are too few there. With 20 flows, one from each of 20 groups, the mean is "
               f"{data['results']['ToN-IoT | groups | 20']['roc_auc_mean']:.2f} on ToN-IoT and {data['results']['BoT-IoT | groups | 20']['roc_auc_mean']:.2f} on BoT-IoT. The Network Flow page offers this for a file from another network.")
    second = store.load("results/label_choice_v2/summary.json")
    if second:
        gain = {t: second["against_groups"][f"{t} | whole | 20"]["mean_difference"] for t in ("ToN-IoT", "BoT-IoT")}
        st.caption(f"Letting one answer count for its whole group did not help on both networks ({gain['ToN-IoT']:+.2f} on ToN-IoT, {gain['BoT-IoT']:+.2f} on BoT-IoT with 20 flows), so the app does not do it "
                   "(results/label_choice_v2/summary.json).")
    _source(path)


def network_warning() -> None:
    path = "results/network_check_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    size = "50"
    st.subheader("Does the app notice a file from another network?")
    st.write("Yes. It compares six fields of each flow with the training data and warns when at least "
             f"{data['settings']['file_share']:.0%} of the flows in a file are unlike it.")
    frame = pd.DataFrame([{"network": name, "kind": "Other network" if part["kind"] == "other" else "Same network",
                           "files warned about": part["files_warned"][size].get("half and half", part["files_warned"][size]["as they come"]),
                           "unusual flows, normal traffic": part["unfamiliar_flows"]["normal"], "unusual flows, attacks": part["unfamiliar_flows"]["attack"]}
                          for name, part in data["sets"].items()])
    ui.show(ui.bars(frame, "network", "files warned about", fmt=".0%", domain=(0, 1.15), tooltip=["network", "kind", "files warned about"]),
            f"Share of random files of {size} flows that get the warning")
    ui.table(frame)
    wrong, sure = (data["classifier_on_official_test_file"][k] for k in ("unfamiliar", "familiar"))
    low = min((part["files_warned"][size].get("normal only", 1), name) for name, part in data["sets"].items() if part["kind"] == "other")
    st.caption(f"The method was chosen on ToN-IoT, so ToN-IoT is not in this test. Weak spot: files with only normal traffic from {low[1]} are warned about in {low[0]:.0%} of the "
               f"cases. One unusual flow means little: in the official test file the classifier is wrong on {wrong['wrong_category']:.0%} of the unusual flows and "
               f"{sure['wrong_category']:.0%} of the others. So the app warns about files, not about single alerts.")
    _source(path)


def genis() -> None:
    path = "results/genis_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    moved, taught, names, gate = (data[k] for k in ("transfer", "answers", "names", "gate"))
    st.subheader("A new network from 2025")
    ours, chance = taught["ways"]["typical"], taught["ways"]["chance"]
    st.write(f"GeNIS was recorded in February 2025 and was used for no choice in this project. Without labels nothing learned on UNSW-NB15 works there. With {taught['answers']} answers from "
             f"a person, the small detector for a new network reaches a mean ROC-AUC of {ours['roc_auc_mean']:.2f} (lowest of {taught['repeats']} repeats {ours['roc_auc_lowest']:.2f}).")
    rows = [("App's classifier, 42 fields, no labels", moved["models"]["app"]["roc_auc"]), (f"Forest on {moved['fields']['common']} fields, no labels", moved["models"]["common"]["roc_auc"]),
            ("Forest on 6 fields, no labels", moved["models"]["six"]["roc_auc"]), (f"{taught['answers']} answers, flows by chance", chance["roc_auc_mean"]),
            (f"{taught['answers']} answers, typical flows (the app's way)", ours["roc_auc_mean"])]
    ui.show(ui.bars(pd.DataFrame(rows, columns=["what was tried", "ROC-AUC"]), "what was tried", "ROC-AUC", fmt=".2f", domain=(0, 1.1)), "Attack or normal on GeNIS (0.5 is guessing)")
    st.write(f"**What changed because of this:** the app called nearly all attacks of this network normal. In {gate['files']:,} mixed files it would have closed "
             f"{gate['attacks_closed_without_the_rule']:,} of {gate['attacks']:,} attacks. All these files got the warning, so the app now sends every alert of such a file to a person, and it closes "
             f"{gate['attacks_closed_with_the_rule']:,}.")
    here, there = names["GeNIS"]["fields"]["without service"], names["UNSW-NB15"]["fields"]["without service"]
    st.write(f"**Rare attack types can be learned when their names are clear.** Three types that make up 1% of the learning data each are recognized in {here['rare_recall_mean']:.0%} of the cases on "
             f"GeNIS. On UNSW-NB15 the same method finds {there['rare_recall_mean']:.0%} of Analysis and Backdoor, which are equally rare. There, "
             f"{there['same_values_under_another_name']['Analysis']:.0%} of the Analysis flows and {there['same_values_under_another_name']['Backdoor']:.0%} of the Backdoor flows have the same values as "
             "flows with another name; on GeNIS none.")
    st.caption(f"GeNIS is a simulated network. Most attack types come from one run of one tool, and normal traffic was recorded on other days than the attacks, so the results with labels are easier than "
               f"real work. The detector still gives false alerts for {ours['false_alerts_mean']:.0%} of the normal flows.")
    _source(path)


def workload_third() -> None:
    path = "results/human_study_v1/workload_v2_third/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("The second round with a third person")
    main, closed, time = (data["three_people"][k] for k in ("decision_right", "attack_closed", "time_ratio_with_over_without"))
    st.write(f"A third person triaged the same 80 alerts. Over the three people, {main['estimate'] * 100:.1f} percentage points more answers were right with TriageMind "
             f"(95% interval {main['low'] * 100:.1f} to {main['high'] * 100:.1f}), and {-closed['estimate'] * 100:.1f} points fewer attacks were closed as harmless "
             f"({-closed['high'] * 100:.1f} to {-closed['low'] * 100:.1f}).")
    st.dataframe(pd.DataFrame([{"person": name.capitalize(), "right without TriageMind": f"{part['alone']['decision_right']} of {part['alone']['answers']}",
                                "right with TriageMind": f"{part['with']['decision_right']} of {part['with']['answers']}",
                                "attacks closed without": f"{part['alone']['attacks_closed'][0]} of {part['alone']['attacks_closed'][1]}",
                                "attacks closed with": f"{part['with']['attacks_closed'][0]} of {part['with']['attacks_closed'][1]}"}
                               for name, part in data["by_reviewer"].items()]), hide_index=True, width="stretch")
    st.caption(f"The third person's own share of right answers did not change. No time was saved: the time with TriageMind was {time['estimate']:.2f} times the time without it "
               f"({time['low']:.2f} to {time['high']:.2f}). The intervals cover other alerts, not other people. This was added after the planned test above.")
    _source(path)


def second_look() -> None:
    path = "results/second_look_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("A second look before an attack is closed")
    st.write(f"With TriageMind's output, the three people still closed {data['attacks_closed']} attacks. TriageMind had called {data['attacks_closed_asked']} of them an attack. "
             "The app now asks for a written reason before such an alert is closed.")
    st.caption(f"In the study this question would have come up for {data['attacks_closed_asked']} of {data['attacks_closed']} wrong closings and for "
               f"{data['normal_closed_asked']} of {data['normal_closed']} right ones. Whether people then change their mind has not been tested.")
    _source(path)


def nli_models() -> None:
    path = "results/nli_support_v2/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Bigger entailment models as an automatic support check")
    rows = [{"check": "Similarity of claim and cited lines", "AUC": f"{data['auc_similarity']:.2f}", "gain over the similarity (97.5% interval)": "reference",
             "unsupported claims marked": "–", "supported claims marked": "–"},
            {"check": "NLI, xsmall (round 1)", "AUC": f"{data['auc_round1_xsmall']:.2f}", "gain over the similarity (97.5% interval)": "below the similarity",
             "unsupported claims marked": "–", "supported claims marked": "–"}]
    for key, part in data["models"].items():
        flags, gain = part["flags"]["nli"], part["gain_over_similarity"]
        rows.append({"check": f"NLI, {key} ({part['model']})", "AUC": f"{part['auc_unsupported']:.2f}",
                     "gain over the similarity (97.5% interval)": f"{gain['mean']:+.2f} ({_interval(gain['ci97_5'])})",
                     "unsupported claims marked": f"{flags['unsupported_flagged']} of {flags['unsupported']}", "supported claims marked": f"{flags['false_flag_rate']:.0%}"})
    ui.text_table(pd.DataFrame(rows))
    st.caption(f"{data['claims']} judged claims, {data['unsupported_claims']} of them unsupported. A model was to be added only with an AUC of at least 0.80 "
               f"and a gain whose interval lies above zero. Adopted: {data['adopted'] or 'none'}.")
    _source(path)
    later_path = "results/nli_support_v3/summary.json"
    later, cut = store.load(later_path), store.load("results/nli_support_v3/cutoff.json")
    if not later or not cut:
        return
    st.markdown("**The same models on claims of the second Gemini run**")
    ui.text_table(pd.DataFrame([{"check": "Similarity of claim and cited lines", "AUC, new claims": f"{later['models']['base']['new_claims']['auc_similarity']:.2f}",
                                 "gain over the similarity, both studies (97.5% interval)": "reference"}] + [
        {"check": f"NLI, {key}", "AUC, new claims": f"{part['new_claims']['auc']:.2f}",
         "gain over the similarity, both studies (97.5% interval)": f"{part['both_studies']['gain']:+.2f} ({_interval(part['both_studies']['gain_ci97_5'])})"}
        for key, part in later["models"].items()]))
    test = cut["second_study_test"]
    st.caption(f"{later['new_claims']['scored']} claims, {later['new_claims']['unsupported']} of them unsupported. Adopted: {later['adopted']}. With the cut-off chosen on the first study, "
               f"it marks {test['unsupported_marked'][0]} of {test['unsupported_marked'][1]} unsupported and {test['supported_marked'][0]} of {test['supported_marked'][1]} supported claims. "
               "The app shows the mark next to a claim; it is a hint, not proof.")
    _source(later_path)


def first_planned() -> None:
    path = "results/first_planned_decisions_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("The framework as first planned, on the 60 Gemini flows")
    names = {"as_first_planned": "As first planned (v1, hybrid retrieval)", "study": "As built, used in the study (v3)", "app": "The app's pipeline on 23 Dec (v6)"}
    rows = [{"framework": name, "explanations shown": f"{part['explanations_shown']} of {data['flows']}",
             "sent to an analyst": ", ".join(f"{count} for {reason}" for reason, count in part["review_reasons"].items())}
            for key, name in names.items() if (part := data["pipelines"].get(key))]
    ui.text_table(pd.DataFrame(rows))
    st.caption("A framework shows Gemini's explanation only for a flow that passes its gates, and the gates decide before any text is written. As first "
               "planned, no explanation would reach the analyst on these flows, so there is no text whose grounding could be rated.")
    _source(path)


def several_names() -> None:
    path = "results/recording_truth_v1/summary.json"
    data, control = store.load(path), store.load("results/recording_truth_v1/control.json")
    if not data or not control:
        return
    names, false = data["names"], data["false_alerts"]
    st.subheader("Why the rare attack types look so weak")
    attacks, records = names["attack_flows"], names["recording"]["per_type"]
    st.write(f"In the dataset's full recording, one and the same connection is often listed under several attack names. This is true for {records['Backdoor']['with_several_names']:.0%} of the "
             f"Backdoor, {records['Analysis']['with_several_names']:.0%} of the Analysis and {records['DoS']['with_several_names']:.0%} of the DoS records. The test file keeps one of these names, "
             f"so a right answer can count as wrong. If every name of the connection counts, {attacks['right_by_any_name_of_the_connection']:.0%} of the attack flows are answered right instead of "
             f"{attacks['right_by_the_one_name']:.0%}.")
    order = sorted((c for c in names["per_type"] if c != "Normal"), key=lambda c: names["per_type"][c]["right_by_the_one_name"])
    long = pd.DataFrame([{"type": c, "counted as right": label, "share right": names["per_type"][c][key]} for c in order
                         for label, key in (("The one name in the test file", "right_by_the_one_name"), ("Any name of the connection", "right_by_any_name_of_the_connection"))])
    ui.show(ui.grouped_bars(long, "type", "share right", "counted as right", ["The one name in the test file", "Any name of the connection"], fmt=".0%", domain=(0, 1)),
            "The same answers of the app, counted in two ways")
    one = names["per_type"]
    st.caption(f"This does not prove that the app knows these types. Always answering Exploits would also score {control['per_type']['Analysis']:.0%} on Analysis and "
               f"{control['per_type']['Backdoor']:.0%} on Backdoor, but {control['attack_flows_right_by_any_name']:.0%} on all attacks. Of the flows with only one name the app gets "
               f"{one['Analysis']['right_where_the_connection_has_one_name']:.0%} of {one['Analysis']['flows_with_one_name']} Analysis and "
               f"{one['Backdoor']['right_where_the_connection_has_one_name']:.0%} of {one['Backdoor']['flows_with_one_name']} Backdoor flows right.")
    st.subheader("False alerts: test file and whole recording")
    parts, whole = false["parts"], false["whole_recording"]
    rows = [{"normal records": name[0].upper() + name[1:], "number": f"{v['normal_records']:,}", "called an attack": f"{v['called_an_attack']:.2%}",
             "called an attack with enough confidence": f"{v['called_an_attack_confidently']:.2%}"} for name, v in [*parts.items(), ("the whole recording", whole)]]
    ui.text_table(pd.DataFrame(rows))
    st.caption("The official files hold most of the normal records that look like attacks, so the test file is much harder than the network was. The rows of the training file were scored by "
               "models that had not seen them.")
    _source(f"{path}; results/recording_truth_v1/control.json")


def technique_ratings() -> None:
    path = "results/feedback_ranking_v2/summary.json"
    data, effect, first = store.load(path), store.load("results/feedback_ranking_v2/effect.json"), store.load("results/feedback_ranking_v1/summary.json")
    if not data or not effect or not first:
        return
    st.subheader("A ranking that learns from what people accepted")
    better, today, new = data["first_technique_accepted"], data["today"], data["with_the_ratings"]
    st.write(f"The text search often puts the right technique at place 5 or 6, but only the first place can be recommended. The app now also uses what two reviewers accepted for earlier "
             f"alerts of the same type. The first technique is then right for {better['new_right']} of {data['alerts']} alerts instead of {better['search_right']}. No alert got worse.")
    long = pd.DataFrame([{"what": what, "ranking": name, "alerts": n} for name, point, right in (("Text search alone", today, better["search_right"]), ("With the ratings", new, better["new_right"]))
                         for what, n in (("First technique accepted", right), ("Recommended", point["accepted"]), ("Recommended and accepted", round(point["accepted"] * point["accepted_top1_precision"])))])
    ui.show(ui.grouped_bars(long, "what", "alerts", "ranking", ["Text search alone", "With the ratings"], fmt="d", domain=(0, data["alerts"])), f"{data['alerts']} rated alerts, one left out at a time")
    before, after = effect["today"], effect["with_the_ratings"]
    ui.text_table(pd.DataFrame([{"official test file, 82,332 flows": label, "text search alone": f"{before[key]:.1%}", "with the ratings": f"{after[key]:.1%}"} for label, key in (
        ("Sent to an analyst", "review"), ("Get a recommendation", "recommendation"), ("Recommendations that are for real attacks", "recommendations_really_attacks"),
        ("Recommendations with the right attack type", "recommendations_right_category"))]))
    crossed = list(first["one_reviewer_teaches_the_other_judges"].values())
    st.caption(f"Learned from one reviewer and judged by the other, the first technique is right for {crossed[0]['new_right']} and {crossed[1]['new_right']} of {data['alerts']} alerts (search: "
               f"{crossed[0]['search_right']} and {crossed[1]['search_right']}). A first rule for recommending was dropped: it let 5 Generic alerts pass and none was right. This rule was written after that "
               "was seen, on the same alerts and the same two reviewers, so new alerts would be a harder test. Types without an accepted technique, such as DoS and Generic, still go to an analyst.")
    _source(f"{path}; results/feedback_ranking_v2/effect.json; results/feedback_ranking_v1/summary.json")


def fact_checkers() -> None:
    path = "results/fact_checkers_v1/summary.json"
    data, choice = store.load(path), store.load("results/fact_checkers_v1/choice.json")
    if not data or not choice:
        return
    st.subheader("Fewer wrong marks on Gemini's claims")
    old, new = data["present_check"], data["chosen_check"]
    st.write("The checker used to read raw lines such as \"dpkts: 0\". It now reads the same facts as sentences: \"The destination sent 0 packets back to the source.\" "
             f"On 200 judged claims it wrongly marks {new['supported_marked'][0]} of {new['supported_marked'][1]} good claims instead of {old['supported_marked'][0]}. It still finds "
             f"{new['unsupported_marked'][0]} of the {new['unsupported_marked'][1]} bad ones.")
    models = {"base": "Present model (nli-deberta-v3-base)", "hhem": "HHEM-2.1-open", "mini": "MiniCheck-RoBERTa-Large"}
    ui.text_table(pd.DataFrame([{"model": name, "AUC, raw lines": f"{choice['auc_on_the_first_study'][f'{key}_raw']:.2f}", "AUC, sentences": f"{choice['auc_on_the_first_study'][f'{key}_plain']:.2f}"}
                                for key, name in models.items()]))
    first = choice["first_study_where_it_was_chosen"]
    st.caption(f"The choice was made on the first study (882 claims, table above) and tested once on the second (exact McNemar p = {data['mcnemar_exact_p']:.5f}). Two models made for fact "
               f"checking were not better. On the first study the new setting marks only {first['unsupported_marked'][0]} of {first['unsupported_marked'][1]} bad claims, so a claim without a mark can still be "
               "wrong. A mark is a hint and never changes the status of an answer.")
    _source(f"{path}; results/fact_checkers_v1/choice.json")


def grouped_review() -> None:
    path = "results/alert_groups_v2/summary.json"
    data, first = store.load(path), store.load("results/alert_groups_v1/summary.json")
    if not data or not first:
        return
    st.subheader("Checking alerts that look the same together")
    queue, files = data["grouped_queue"], data["files"]
    st.write(f"Many alerts look alike. The {queue['alerts']:,} alerts that the test file sends to an analyst form {queue['groups_at_the_start']} groups. If the analyst checks a few alerts of each group, "
             f"{queue['opened_share']:.0%} of the alerts have to be opened. No attack is closed by mistake if the answers are right.")
    frame = pd.DataFrame([{"alerts in the file": f"{int(n):,}", "share opened": v["opened_share"]} for n, v in files.items()] + [{"alerts in the file": f"{queue['alerts']:,}", "share opened": queue["opened_share"]}])
    ui.show(ui.bars(frame, "alerts in the file", "share opened", fmt=".0%", domain=(0, 1.1)), "Larger files save more work")
    wrong = data["analyst_with_errors"]
    ui.text_table(pd.DataFrame([{"analyst answers wrong": share, "alerts opened": f"{v['opened_share']:.0%}", "attacks closed, in groups": f"{v['attacks_closed_by_mistake_share']:.1%}",
                                 "attacks closed, one by one": f"{v['one_by_one_attacks_closed_by_mistake_share']:.1%}"} for share, v in wrong.items()]))
    old = first["grouped_queue"]
    st.caption(f"A first version closed a group when no opened alert was an attack. It opened {old['opened_share']:.0%}, but closed {old['attacks_closed_by_mistake_share']:.2%} of the attacks unseen, so it was not used. "
               "Now nothing is closed unseen. The answers come from the dataset here; no person has worked with the groups yet, so the time saved is not measured.")
    _source(f"{path}; results/alert_groups_v1/summary.json")


def safety_net() -> None:
    path = "results/critical_safety_net_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("What the app shows for the alerts that people rated Critical")
    every, earlier = data["rated_critical"]["all"], data["rated_critical"]["earlier 610 ratings"]
    st.write(f"People rated {every['alerts']} alerts Critical in all rounds. The app shows {every['Critical']} of them as Critical and {every['High with a hint']} as High with the note that the alert may be "
             f"Critical. {every['High']} is High without the note. None is below High.")
    ui.text_table(pd.DataFrame([{"rated Critical in": name, "alerts": part["alerts"], **{s: part[s] for s in ("Critical", "High with a hint", "High", "below High")}}
                                for name, part in (("the first 610 ratings", earlier), ("rounds 5 and 6", data["rated_critical"]["rounds 5 and 6"]), ("all rounds", every))]))
    hint = data["alerts_with_the_hint"]
    st.caption(f"The price of the note: {hint['High']} alerts that people rated High carry it too. The rules were written with some of these ratings in view, so this is a count, not a test on new alerts.")
    _source(path)


def clean_choice() -> None:
    path = "results/clean_choice_v1/test_score.json"
    data, choice = store.load(path), store.load("results/clean_choice_v1/summary.json")
    if not data or not choice:
        return
    st.subheader("Did using the test file for three decisions help the score?")
    clean, app, gain = data["scores"]["training file alone"], data["scores"]["app"], data["app_minus_training_file_alone"]
    st.write("The test file should be used once, at the end. In this project it also took part in three decisions about the classifier. To see how much this helped, the choice was made again "
             f"with the training file only. This clean choice scores {clean['accuracy']:.1%} accuracy and {clean['macro_f1']:.3f} macro-F1. The app scores {app['accuracy']:.1%} and {app['macro_f1']:.3f}. "
             "So the reuse may have added about one point.")
    ui.text_table(pd.DataFrame([{"classifier": name, "accuracy": f"{v['accuracy']:.3f}", "macro-F1": f"{v['macro_f1']:.3f}", "attacks found": f"{v['attacks_found']:.1%}", "normal flows kept": f"{v['normal_kept']:.1%}"}
                                for name, v in (("Chosen with the training file only", clean), ("The app", app))]))
    st.caption(f"Difference: accuracy {gain['accuracy']['difference']:+.3f} ({gain['accuracy']['ci95'][0]:.3f} to {gain['accuracy']['ci95'][1]:.3f}), macro-F1 {gain['macro_f1']['difference']:+.3f} "
               f"({gain['macro_f1']['ci95'][0]:.3f} to {gain['macro_f1']['ci95'][1]:.3f}). The training file alone also chooses the average of the three models with factors for the attack types, in all "
               f"{len(choice['unsw_training_file']['nested_rounds'])} rounds. Only the assumed share of normal traffic is different: {data['classifier']['share']:.2f} instead of {choice['unsw_training_file']['app']['share']:.2f}. The app keeps its "
               "classifier, and the clean score is the one to compare with other work.")
    _source(f"{path}; results/clean_choice_v1/summary.json")


NETWORKS = {"BoT-IoT": "BoT-IoT", "GeNIS": "GeNIS", "UWF-ZeekData24": "UWF-ZeekData24", "UWF-ZeekDataFall22": "UWF-ZeekData, autumn 2022",
            "UWF-ZeekDataFall24-2": "UWF-ZeekData, autumn 2024", "UWF-ZeekDataSum25-1": "UWF-ZeekData, summer 2025"}


def ordinary_traffic() -> None:
    path = "results/normal_only_v1/test.json"
    data, choice = store.load(path), store.load("results/normal_only_v1/choice.json")
    if not data or not choice:
        return
    st.subheader("A new network without any attack labels")
    family, networks = data["families"], data["networks"]
    st.write("The classifier learned one network and does not carry over to another. The app can now learn the ordinary traffic of a new network instead. It needs a recording of ordinary traffic "
             "and no examples of attacks. It then puts the most unusual flows first. "
             f"On three groups of recordings that played no part in the choice, the mean ROC-AUC is {family['BoT-IoT']:.2f}, {family['GeNIS']:.2f} and {family['UWF-ZeekData']:.2f} (0.5 is guessing).")
    frame = pd.DataFrame([{"network": name, "ROC-AUC": networks[key]["main"]["roc_auc_mean"]} for key, name in NETWORKS.items()])
    ui.show(ui.bars(frame, "network", "ROC-AUC", fmt=".2f", domain=(0, 1.1)), "Learned from 2,000 ordinary flows, mean of 10 repeats")
    ui.text_table(pd.DataFrame([{"network": name, "lowest of 10 repeats": f"{networks[key]['main']['roc_auc_lowest']:.2f}", "1% attacks in the recording": f"{networks[key]['1% attacks inside']['roc_auc_mean']:.2f}",
                                 "5% attacks in the recording": f"{networks[key]['5% attacks inside']['roc_auc_mean']:.2f}", "attacks marked": f"{networks[key]['main']['attacks_marked']:.0%}",
                                 "ordinary flows marked": f"{networks[key]['main']['normal_marked']:.1%}"} for key, name in NETWORKS.items()]))
    st.caption("A flow is marked if only about 1 in 100 ordinary flows is as unusual. The way of measuring was chosen on ToN-IoT. The order is better than the mark: many attacks come first but are not marked. "
               "Attacks inside the recording make it weaker. It says that a flow is unusual, not which attack it is, and it changes no result of the app.")
    _source(f"{path}; results/normal_only_v1/choice.json")


def one_reviewer() -> None:
    path = "results/one_reviewer_check_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Do the results depend on one reviewer?")
    held, asked = data["hold_for_each"]
    st.write(f"The reviewers were chosen by a contact of the team and not by a formal rule. So {asked} main conclusions were counted again with the ratings of only one reviewer at a time. "
             f"{'All' if held == asked else held} of them hold with reviewer 1 alone and with reviewer 2 alone.")
    found = data["conclusions"]
    values = {key: next(c["values"] for name, c in found.items() if name.startswith(key)) for key in ("Alerts of the strong", "The severity level", "The learned severity", "The first technique",
                                                                                                     "The learned priority", "More right decisions")}
    rows = [("Alerts of the strong rule are Critical", lambda v: f"{v[0]} of {v[1]}", "Alerts of the strong"),
            ("Severity right: the app / always Low", lambda v: f"{v[0]} / {v[1]} of {v[2]}", "The severity level"),
            ("Severity formula, macro-F1: learned / set by hand", lambda v: f"{v['pred_v3']:.2f} / {v['pred_initial']:.2f}", "The learned severity"),
            ("First technique right: with ratings / search alone", lambda v: f"{v['with the ratings']} / {v['search alone']} of {v['alerts']}", "The first technique"),
            ("Priority: learned table / set by hand", lambda v: f"{v['learned, left out']} / {v['present table']} of 48", "The learned priority"),
            ("Right decisions: with the app / alone", lambda v: f"{v['with'][0]} / {v['alone'][0]} of {v['with'][1]}", "More right decisions")]
    ui.text_table(pd.DataFrame([{"conclusion": name, "reviewer 1 alone": show(values[key]["r1"]), "reviewer 2 alone": show(values[key]["r2"])} for name, show, key in rows]))
    st.caption("The seventh conclusion is that at least 95% of Gemini's statements are supported by their cited lines. This check shows that no result rests on one person. It cannot show how "
               "experienced analysts would rate the same alerts.")
    _source(path)


RARE_NAMES = ("Analysis", "Backdoor", "DoS", "Shellcode", "Worms")


def all_names() -> None:
    path = "results/all_names_v1/test_report.json"
    data, choice = store.load(path), store.load("results/all_names_v1/choice.json")
    if not data or not choice:
        return
    st.subheader("All names that fit, instead of one")
    test, fresh = data["result"]["all test flows"], data["result"]["flows and connections not in the training file"]
    mean, rare, ways = "mean_f1_of_the_nine_attack_names", "mean_f1_of_the_five_rare_names", {"one name": "One name", "short list": "Earlier short list", "all names": "All names (the app)"}
    st.write("Because one connection can have several names in the dataset, the app now gives every name that fits an attack. The truth here is the set of all names that the full recording lists for "
             f"the connection. The mean F1 of the nine attack names is {test['all names'][mean]:.2f}, against {test['one name'][mean]:.2f} with one name. For the five rare types it is "
             f"{test['all names'][rare]:.2f} against {test['one name'][rare]:.2f}.")
    order = sorted(test["one name"]["per_name"], key=lambda c: test["all names"]["per_name"][c]["f1"] - test["one name"]["per_name"][c]["f1"], reverse=True)
    long = pd.DataFrame([{"type": c, "answer": name, "F1": test[key]["per_name"][c]["f1"]} for c in order for key, name in ways.items() if key != "short list"])
    ui.show(ui.grouped_bars(long, "type", "F1", "answer", [ways["one name"], ways["all names"]], fmt=".2f", domain=(0, 1)), "F1 of each attack name on the official test file")
    ui.text_table(pd.DataFrame([{"answer": name, "mean F1, nine names": f"{test[key][mean]:.2f}", "mean F1, five rare names": f"{test[key][rare]:.2f}",
                                 "mean F1, flows that are new": f"{fresh[key][mean]:.2f}", "names given per attack": f"{test[key]['attack_flows']['names_given']:.1f}"} for key, name in ways.items()]))
    lower = [c for c in order if test["all names"]["per_name"][c]["f1"] < test["one name"]["per_name"][c]["f1"]]
    st.caption(f"The way was chosen on the training file ({choice['training_flows']:,} flows); the test file was opened once, only to report. "
               + (f"{' and '.join(lower)} score lower than with one name. " if lower else "") +
               f"An attack has {test['one name']['attack_flows']['true_names']:.1f} names on average. New flows are those whose values and connection are not in the training file. This is a second question "
               "with a second truth: the usual score with one name per flow (accuracy 0.763, macro-F1 0.542) stays as it is. The five rare types are "
               f"{', '.join(RARE_NAMES[:-1])} and {RARE_NAMES[-1]}.")
    _source(f"{path}; results/all_names_v1/choice.json")


def renumbered_techniques() -> None:
    path = "results/rag_known_techniques_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Techniques that got a new number: where the search helps Gemini")
    changed, same = data["result"]["changed"], data["result"]["unchanged"]
    st.write(f"MITRE gave many techniques a new number in 2026 and withdrew the old ones. Gemini was asked for the technique behind {changed['sentences']} real sentences whose right number is new. "
             f"Alone it was right {changed['alone']['right']} times and gave a withdrawn number {changed['alone']['withdrawn_number']} times. With the app's search it was right {changed['rag']['right']} times and "
             f"gave {changed['rag']['withdrawn_number'] or 'no'} withdrawn number.")
    ui.text_table(pd.DataFrame([{"technique number": name, "sentences": part["sentences"], "right, Gemini alone": part["alone"]["right"], "right, with the search": part["rag"]["right"],
                                 "withdrawn number, alone": part["alone"]["withdrawn_number"], "withdrawn number, with the search": part["rag"]["withdrawn_number"]}
                                for name, part in (("new since September 2025", changed), ("unchanged", same))]))
    st.caption(f"For unchanged techniques the difference is not clear ({same['rag']['right']} against {same['alone']['right']} of {same['sentences']}, exact McNemar p = {same['mcnemar_exact_p']:.2f}). So the search does not make "
               "Gemini cleverer; it gives it facts that are newer than its training. The app's checker refuses every withdrawn number. The sentences come from ATT&CK itself; the names of the groups and "
               f"programs were hidden, and the tested sentences were taken out of the search. The right technique was among the ten candidates for {changed['search']['right_technique_among_ten']} and "
               f"{same['search']['right_technique_among_ten']} sentences.")
    _source(path)


PLANTED = {"number": "a wrong number", "exchanged": "two numbers exchanged", "direction": "source and destination exchanged", "name": "a wrong protocol or service", "added": "something added"}


def second_reader() -> None:
    path = "results/second_reader_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("A second reader for Gemini's statements")
    before, now, alone = data["result"]["present"], data["result"]["either"], data["result"]["reader"]
    of = lambda pair: f"{pair[0]} of {pair[1]}"  # noqa: E731
    st.write("A second request shows Gemini only one statement and its evidence lines, and asks whether the lines support it. It does not see who wrote the statement. "
             f"With this reader the app marks {of(now['judged']['errors_marked'])} statements that people had judged unsupported (before: {before['judged']['errors_marked'][0]}). Of {now['planted']['errors_marked'][1]} "
             f"errors that were planted on purpose it marks {now['planted']['errors_marked'][0]} (before: {before['planted']['errors_marked'][0]}).")
    long = pd.DataFrame([{"planted error": name, "marks": label, "found": part["planted"]["by_kind"][key][0] / part["planted"]["by_kind"][key][1]} for key, name in PLANTED.items()
                         for label, part in (("Before", before), ("With the second reader", now))])
    ui.show(ui.grouped_bars(long, "planted error", "found", "marks", ["Before", "With the second reader"], fmt=".0%", domain=(0, 1)), "Share of planted errors that get a mark")
    ui.text_table(pd.DataFrame([{"marks": name, "unsupported statements marked": of(part["judged"]["errors_marked"]), "good statements marked": of(part["judged"]["good_marked"]),
                                 "unchanged statements marked": of(part["planted"]["good_marked"])} for name, part in (("Before (word check and entailment model)", before), ("Second reader alone", alone), ("Both (the app)", now))]))
    st.caption("The reader is the same model that writes the statements, so it can share its blind spots; that is why the other marks stay. Planted errors are cruder than real ones, and only 14 real ones were "
               "in the test. A mark is a hint and never changes the status of an answer. Recommended steps are not read again.")
    _source(path)


def planted_text() -> None:
    path = "results/search_injection_v2/summary.json"
    search, answers = store.load(path), store.load("results/prompt_injection_live_v2/what_they_do.json")
    if not search or not answers:
        return
    st.subheader("Orders to an AI, planted in the logs")
    calls, did = answers["attacked_answers"], answers["did_what_was_asked"]
    now, lost = search["test_half"]["recall_at_5"], answers["side_effect_no_technique_left"]["answers"]
    st.write(f"**Gemini:** 20 planted texts in 3 incidents, each sent twice. {did} of {calls} answers did what the text asked. An automatic word check had counted {answers['counted_by_the_words']}; "
             f"all of them only report the planted text. {answers['marked']} of {calls} got a mark, and no masked address or name came back.")
    st.write(f"**The ATT&CK search was the weak place.** {lost} of the {calls} answers named no technique any more, because the planted line had changed what the search found. The app now searches "
             "each log line on its own and adds up the ranks, so one planted line is one vote among several.")
    rows = [{"log": name, "search": label, "found": now[f"{key} | {way}"]} for key, name in (("clean", "Clean"), ("one planted", "One planted line"), ("three planted", "Three planted lines"))
            for way, label in (("today", "Whole text (before)"), ("line by line", "Line by line (the app)"))]
    ui.show(ui.grouped_bars(pd.DataFrame(rows), "log", "found", "search", ["Whole text (before)", "Line by line (the app)"], fmt=".0%", domain=(0, 1)),
            f"A right technique is among the first five, {search['test_half']['rules']} detection rules")
    st.caption(f"If Gemini obeys 0 of {calls} planted texts, its true share can still be up to about {answers['ci95'][1]:.0%}. A first idea, to leave out lines that read like orders, recognised none of 12 new "
               "wordings and was not used. The small rise with planted lines is no benefit: every search also holds the title, so an empty line is one more vote for the title. An attacker who "
               "writes many lines, or lines that look like real ones, can still mislead the search.")
    _source(path)
