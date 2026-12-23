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
    st.caption(f"Cross-validated on the {data['alerts']} rated UNSW-NB15 alerts. The shared model is frozen, and a rating form of 80 ToN-IoT flows is "
               "prepared; its levels were saved before any rating. The form has not been rated yet.")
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


def first_planned() -> None:
    path = "results/first_planned_decisions_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("The framework as first planned, on the 60 Gemini flows")
    names = {"as_first_planned": "As first planned (v1, hybrid retrieval)", "study": "As built, used in the study (v3)", "app": "The app today (v6)"}
    rows = [{"framework": name, "explanations shown": f"{part['explanations_shown']} of {data['flows']}",
             "sent to an analyst": ", ".join(f"{count} for {reason}" for reason, count in part["review_reasons"].items())}
            for key, name in names.items() if (part := data["pipelines"].get(key))]
    ui.text_table(pd.DataFrame(rows))
    st.caption("A framework shows Gemini's explanation only for a flow that passes its gates, and the gates decide before any text is written. As first "
               "planned, no explanation would reach the analyst on these flows, so there is no text whose grounding could be rated.")
    _source(path)
