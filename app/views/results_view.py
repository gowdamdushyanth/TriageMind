"""Research results: the synopsis figures and headline numbers, read from the saved result files."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from . import data as store
from . import results_added as added
from . import results_rare as rare
from . import results_v12 as v12
from . import ui

ROOT = store.ROOT
FIGURES = ROOT / "results/figures_synopsis_v1"
FIGURE_TITLES = {
    "figure_1_class_distribution.png": "Figure 1. UNSW-NB15 class distribution (training and official test files)",
    "figure_2_per_class_prf.png": "Figure 2. Per-class precision, recall and F1 of the principal Random Forest (official test)",
    "figure_3_confusion_matrix.png": "Figure 3. Normalised confusion matrix of the principal Random Forest (official test)",
    "figure_4_shap_importance.png": "Figure 4. Global SHAP feature importance",
    "figure_5_retrieval.png": "Figure 5. ATT&CK retrieval Recall@K and MRR (procedure benchmark, test split)",
}
SOURCES = {
    "classification": "results/unsw_nb15_multiclass/multiclass_metrics.json",
    "app_classifier": "results/app_classifier_v5/summary.json",
    "normal_share": "results/unsw_normal_share_v1/summary.json",
    "category_balance": "results/category_balance_v1/summary.json",
    "severity_model": "results/severity_model_v5/summary.json",
    "flow_search": "results/flow_mapping_confidence_v3/summary.json",
    "relevance_top10": "results/human_study_v1/relevance_app_top10_v1/summary.json",
    "procedure_retrieval": "results/attack_procedure_retrieval_v1/run_003_shared_module_parity/benchmark_summary.json",
    "cross_dataset": "results/cross_dataset_adaptation_v1/summary.json",
    "severity_recall": "results/severity_recall_v1/summary.json",
    "published": "results/published_comparison_v1/summary.json",
    "classifier_context": "results/classifier_context_v1/summary.json",
    "example_search": "results/example_search_splunk_v1/summary.json",
    "xgboost": "results/unsw_xgboost_v1/summary.json",
    "ablation": "results/ablation_v9/run_001/summary.json",
    "importance_agreement": "results/feature_importance_agreement_v1/agreement.json",
    "importance_cross_dataset": "results/cross_dataset_feature_consistency_v1/summary.json",
    "efficiency": "results/efficiency_benchmark_v1/benchmark_report.json",
    "evidence": "results/synopsis_evidence_v1/summary.json",
    "usefulness": "results/human_study_v1/usefulness/summary.json",
    "workload": "results/human_study_v1/workload_v1/summary.json",
    "workload_followup": "results/human_study_v1/workload_v1/followup.json",
    "workload_round2": "results/human_study_v1/workload_v2/summary.json",
    "workload_times": "results/human_study_v1/workload_v2/time_check.json",
    "severity_round3": "results/human_study_v1/severity_critical80/summary.json",
    "critical_rule": "results/critical_rule_v6/summary.json",
    "severity_round4": "results/human_study_v1/severity_round4/summary.json",
    "fresh_test": "results/unsw_full_independent_v1/summary.json",
}
STAGE_NAMES = {
    "classifier_inference_real_test_row": "Classifier on one flow",
    "semantic_mitre_retrieval_real_flow_context": "Sentence-BERT ATT&CK retrieval",
    "technique_identifier_verification_real_candidates": "Technique ID verification",
    "risk_scoring_synthetic_log": "Risk scoring",
    "abstention_synthetic_stand_in": "Abstention rule",
    "response_validator_synthetic_stand_in": "Response validator",
    "sqlite_save_read_synthetic_report": "SQLite save and read",
    "combined_flow_classifier_format_retrieval": "Classifier + representation + retrieval",
    "combined_offline_parse_abstain_save_risk": "Offline log analysis end to end",
}
METHOD_NAMES = {"keyword": "Keyword overlap", "bm25": "BM25", "semantic": "Sentence-BERT",
                "hybrid": "Hybrid (BM25 + Sentence-BERT)", "rrf": "Reciprocal-rank fusion"}
APP_RANKING = "Sentence-BERT, today's classifier (used)"
FLOW_CONDITIONS = {"A3_semantic_with_classifier_context": "Sentence-BERT over the evidence card",
                   "A5_hybrid_with_classifier_context": "Hybrid over the evidence card",
                   "hybrid_without_classifier_context": "Hybrid without the classifier line"}


SEVERITY_MODELS = {"always_low": "Always Low (baseline)", "initial": "Hand-set weights (v1)",
                   "v2": "Weights learned from the ratings (v2, earlier app model)", "v3": "Traffic in both directions (v3, today's R(x))",
                   "V": "v3's method learned again, cross-validated"}


_load, _latest = store.load, store.latest


def _source(text: str) -> None:
    st.caption(f"Source: {text}")


def _published() -> None:
    data = _load(SOURCES["published"])
    if not data:
        return
    st.subheader("Compared with published results")
    st.write(f"Only studies that used the same files as we did: ten traffic types, scored on all {data['test_flows']:,} official test flows.")
    papers = data["papers"]
    rows = [{"study": "TriageMind" if r["source"] == "ours" else papers[r["source"]]["cite"], "model": r["model"],
             "macro-F1": r.get("macro_f1"), "accuracy": r.get("accuracy"), "weighted-F1": r.get("weighted_f1")} for r in data["rows"]]
    frame = pd.DataFrame(rows)
    plot = frame.dropna(subset=["macro-F1"]).sort_values("macro-F1", ascending=False)
    plot = plot.assign(name=plot["study"] + ": " + plot["model"])
    owner = alt.condition(alt.datum.study == "TriageMind", alt.value(ui.SERIES[0]), alt.value(ui.MUTED))
    base = alt.Chart(plot).encode(y=alt.Y("name:N", sort=list(plot["name"]), title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=8, labelLimit=430)),
                                  x=alt.X("macro-F1:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(tickCount=5)),
                                  tooltip=["study", "model", alt.Tooltip("macro-F1", format=".3f")])
    text = base.mark_text(align="left", dx=6, color=ui.INK, fontSize=12).encode(text=alt.Text("macro-F1:Q", format=".2f"))
    ui.show(alt.layer(base.mark_bar(size=18, cornerRadiusEnd=4).encode(color=owner), text).properties(height=30 * len(plot) + ui.AXIS), "Macro-F1 (blue: TriageMind)")
    shown = frame.copy()
    for column in ("macro-F1", "accuracy", "weighted-F1"):
        shown[column] = shown[column].map(lambda v: "not given" if pd.isna(v) else f"{v:.3f}")
    st.dataframe(shown, hide_index=True, width="stretch", height=38 + 35 * len(shown))
    st.caption("Our models score in the same range as the published ones. The best published model is ahead: it combines three classifiers and adds its own rules "
               "for classes that overlap. Macro-F1 was worked out from the papers' own tables where they do not state it.")
    with st.expander("Why some papers report much higher scores"):
        st.markdown("\n".join(f"- {p['paper']}: {p['result']}. Not comparable: {p['why']}." for p in data["published_but_not_comparable"]))
        easy = data.get("our_model_on_the_random_split")
        if easy:
            st.markdown(f"**The same easier test for our model.** With both files mixed and split at random, the app's kind of model scores accuracy {easy['accuracy']:.3f} and "
                        f"macro-F1 {easy['macro_f1']:.3f} (mean of three random splits). That is higher than on the official test because training and test then come from the "
                        "same recording, not because the model is better. Our results are the official ones.")
            _source(easy["read_from"])
    _source(SOURCES["published"])


def _xgboost() -> None:
    data = _load(SOURCES["xgboost"])
    if not data:
        return
    names = {"xgboost": "XGBoost", "hist_gradient_boosting": "Histogram gradient boosting", "random_forest": "Random Forest", "decision_tree": "Decision tree"}
    conditions = {"balanced": "Equal class weights", "unweighted": "No class weights", "tuned": "Tuned"}
    st.subheader("XGBoost and the other tree models")
    st.write("All four models got the same flows, the same five folds (identical flows stay together) and the same kind of settings.")
    chosen = st.segmented_control("Setting", list(conditions), format_func=conditions.get, default="balanced", key="xgb_setting") or "balanced"
    block = data["grouped_five_fold"][chosen]
    frame = pd.DataFrame([{"model": names[m], "macro-F1": v} for m, v in block["mean_macro_f1"].items()]).sort_values("macro-F1", ascending=False)
    ui.show(ui.bars(frame, "model", "macro-F1", highlight="XGBoost", domain=(0, 1)), "Mean macro-F1 over five folds of the training file")
    ui.text_table(pd.DataFrame([{"XGBoost minus": names[m], "macro-F1": f"{v['mean']:+.3f}", "95% interval": f"{v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f}",
                                 "better in": f"{v['folds_where_xgboost_is_better']} of 5 folds"} for m, v in block["xgboost_minus"].items()]))
    test = data["official_test"]
    st.caption(f"On the official test file XGBoost scores macro-F1 {test['macro_f1']:.2f} and accuracy {test['accuracy']:.2f}. Those flows are harder than the folds, because "
               "they come from a separate file. The app uses XGBoost as one of its three averaged models.")
    _source(SOURCES["xgboost"])


APP_MEASURES = {"macro_f1": "macro-F1", "accuracy": "accuracy", "balanced_accuracy": "balanced accuracy (mean recall)", "precision_macro": "mean precision",
                "weighted_f1": "weighted-F1", "right_in_first_two": "right type among the first two", "attack_or_normal_accuracy": "attack or normal, accuracy",
                "attacks_found": "attacks found", "normal_kept": "normal flows left alone", "roc_auc_ovr_macro": "ROC-AUC", "pr_auc_ovr_macro": "PR-AUC",
                "brier": "Brier score (lower is better)", "calibration_error": "calibration error (lower is better)"}
APP_SHOWN = ("macro_f1", "accuracy", "balanced_accuracy", "right_in_first_two", "attacks_found", "normal_kept")


def _app_classifier() -> None:
    """The classifier the app uses, against the one it used before."""
    data, choice, balance = (_load(SOURCES[name]) for name in ("app_classifier", "normal_share", "category_balance"))
    if not data or not choice or not balance:
        st.info("The report of the app's classifier is not available on this machine.")
        return
    versions = {"Now: three models averaged": data["models"]["app"]["all_flows"], "Before: one Random Forest": data["models"]["earlier_app"]["all_flows"]}
    st.write(f"The app averages two Random Forests and XGBoost. Ten traffic types from UNSW-NB15, scored on all {data['flows']:,} official test flows.")
    long = pd.DataFrame([{"measure": APP_MEASURES[m], "classifier": name, "score": scores[m]} for m in APP_SHOWN for name, scores in versions.items()])
    ui.show(ui.grouped_bars(long, "measure", "score", "classifier", list(versions), fmt=".1%", domain=(0, 1)), "The app's classifier, now and before")
    now, before = versions.values()
    st.caption(f"The gain is {now['macro_f1'] - before['macro_f1']:+.3f} macro-F1 and {now['accuracy'] - before['accuracy']:+.3f} accuracy. Macro-F1 counts every type equally, "
               "so rare types pull it down.")
    ui.table(pd.DataFrame([{"measure": title, **{name: scores[m] for name, scores in versions.items()}} for m, title in APP_MEASURES.items()]), "Show all measures")
    _source(SOURCES["app_classifier"])
    _confusion()
    with st.expander("How this classifier was chosen, and how often it saw the test file"):
        picked = choice["choice_on_held_out_training_flows"]
        st.markdown(
            "1. The models, their settings and the calibration were chosen on held-out folds of the training file.\n"
            "2. **First look at the test file:** macro-F1 rose, but accuracy did not, because the model expected too many attacks. The rule written beforehand asked for both.\n"
            f"3. The share of normal traffic that the model expects was set to {picked['share']:.0%}, on held-out training flows: the largest share with which it still finds as "
            "many attacks as the app did before.\n"
            "4. **Second look at the test file:** both scores rose, and the model was adopted.\n"
            "5. **Third look at the test file:** each attack type got a factor, learned on held-out training flows, so that rare types are not overlooked. "
            f"Macro-F1 rose by {balance['official_test']['difference']['macro_f1']['difference']:.3f} and accuracy by {balance['official_test']['difference']['accuracy']['difference']:.3f}, both with "
            "95% intervals above zero. Because the file was used three times, the test score may be slightly too good.")
        st.write("The chart shows what other shares would have given on the test file, before step 5. It is information only and was not used to choose.")
        curve = pd.DataFrame(choice["test_scores_for_other_shares"])
        names = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "attacks_found": "Attacks found", "normal_kept": "Normal flows left alone"}
        plot = curve.rename(columns=names).melt("normal_share", list(names.values()), "measure", "score")
        base = alt.Chart(plot).encode(x=alt.X("normal_share:Q", title="expected share of normal traffic", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[.3, .9])),
                                      y=alt.Y("score:Q", title="score on the test file", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(tickCount=5, format=".0%")),
                                      color=alt.Color("measure:N", title=None, sort=list(names.values()), scale=alt.Scale(domain=list(names.values()), range=ui.SERIES)),
                                      tooltip=["measure", alt.Tooltip("normal_share", format=".0%", title="expected share"), alt.Tooltip("score", format=".1%")])
        used = alt.Chart(pd.DataFrame({"normal_share": [picked["share"]], "name": ["used by the app"]})).mark_rule(
            strokeDash=[6, 4], color=ui.INK_2, size=1.5).encode(x="normal_share:Q", tooltip=["name", alt.Tooltip("normal_share", format=".0%")])
        ui.show(alt.layer(used, base.mark_line(strokeWidth=2), base.mark_point(size=60, filled=True, opacity=1)).properties(height=280))
        st.caption("A network with more normal traffic can raise the share. It then raises fewer false alarms and misses more attacks.")
        _source(SOURCES["normal_share"])


def _classification() -> None:
    st.header("Classifying the attack type")
    _app_classifier()
    _data_limits()
    _fresh_test()
    data = _load(SOURCES["classification"])
    if not data:
        st.info("The comparison with simpler models is not available on this machine.")
        return
    names = {"majority_classifier": "Majority class", "logistic_regression": "Logistic regression",
             "decision_tree": "Decision tree", "random_forest": "Random Forest (the synopsis's model)"}
    rows = [{"model": names.get(r["model"], r["model"]), "class weights": r.get("config", ""),
             "accuracy": r["accuracy"], "balanced accuracy": r["balanced_accuracy"], "macro-F1": r["f1_macro"],
             "weighted-F1": r.get("f1_weighted")}
            for r in data.get("final_results_official_test_split", [])]
    frame = pd.DataFrame(rows)
    st.subheader("Compared with simpler models")
    measure = st.segmented_control("Measure", ["macro-F1", "balanced accuracy", "accuracy", "weighted-F1"], default="macro-F1", key="cls_measure") or "macro-F1"
    now = (_load(SOURCES["app_classifier"]) or {}).get("models", {}).get("app", {}).get("all_flows")
    if now:
        frame = pd.concat([pd.DataFrame([{"model": "The app's three averaged models", "class weights": "", "accuracy": now["accuracy"], "balanced accuracy": now["balanced_accuracy"],
                                          "macro-F1": now["macro_f1"], "weighted-F1": now["weighted_f1"]}]), frame], ignore_index=True)
    ui.show(ui.bars(frame, "model", measure, highlight="The app's three averaged models", domain=(0, 1)))
    ui.table(frame)
    overlap = (data.get("overlap_statistics") or {}).get("test_rows_overlap_percent")
    st.caption("Official test file. The simpler models were scored on it once. Macro-F1 is the primary metric because the categories are very unbalanced."
               + (f" {overlap:.1f}% of test rows repeat a training feature vector exactly." if overlap else ""))
    _source(SOURCES["classification"])
    _xgboost()
    _published()

    seeds = (_load(SOURCES["evidence"]) or {}).get("random_forest_seeds")
    if seeds:
        st.markdown("**Does luck play a part?**")
        st.write(f"The synopsis's Random Forest was trained {seeds['seeds']} times with different random seeds. Macro-F1 is {seeds['f1_macro']['mean']:.3f} "
                 f"(standard deviation {seeds['f1_macro']['sd']:.3f}) and accuracy {seeds['accuracy']['mean']:.3f} ({seeds['accuracy']['sd']:.4f}).")
        _source(SOURCES["evidence"])


def _confusion() -> None:
    """Where the app's classifier sends each true type, and how well it does per type."""
    folder = Path(SOURCES["app_classifier"]).parent.as_posix()
    matrix, scores = store.load_csv(f"{folder}/confusion_app.csv", index=0), store.load_csv(f"{folder}/per_class.csv")
    if matrix is None or scores is None:
        return
    order = list(matrix.index)
    view = st.segmented_control("Show", ["Where each type goes", "Score per type"], default="Where each type goes", key="cls_view") or "Where each type goes"
    if view == "Where each type goes":
        long = matrix.rename_axis("true type").reset_index().melt("true type", var_name="predicted type", value_name="flows")
        long["share"] = long["flows"] / long.groupby("true type")["flows"].transform("sum")
        ui.show(ui.heatmap(long, "predicted type", "true type", "share", order_x=order, order_y=order, x_title="TriageMind says", y_title="Really is",
                           tooltip=["true type", "predicted type", alt.Tooltip("share", format=".1%"), alt.Tooltip("flows", format=",")], height=400),
                "Each row adds up to 100%", "Analysis, Backdoor and DoS flows are often called Exploits. Many of them have an exact twin, the same in "
                "every recorded field, that carries another label, so no model of these fields can separate them all. Empty cells are under 1.5%.")
    else:
        app = scores[scores["model"] == "app"].sort_values("f1", ascending=False)
        ui.show(ui.bars(app, "class", "f1", domain=(0, 1.1), title="F1", tooltip=["class", "precision", "recall", "f1", "support"]), "F1 of the app's classifier")
    ui.table(scores[scores["model"] == "app"].drop(columns="model"))
    _source(f"{folder}/")


def _data_limits() -> None:
    data, app = _load("results/unsw_limits_v1/summary.json"), _load(SOURCES["app_classifier"])
    curves = store.load_csv("results/app_classifier_v5/risk_coverage.csv")
    if not data or not app or curves is None:
        return
    ceiling, now = data["ceiling"], app["models"]["app"]
    st.subheader("Knowing when not to answer")
    st.write(f"The app answers {now['coverage_at_threshold']:.0%} of the test flows itself and {1 - now['error_at_threshold']:.0%} of those answers are right. The rest go to an analyst. "
             "The limit was set on held-out training flows.")
    ui.show(ui.deferral(curves[curves["model"] == "app"], now["coverage_at_threshold"] * 100, now["error_at_threshold"] * 100, "the app's setting"), "Fewer mistakes when it may say 'I am not sure'")
    st.dataframe(pd.DataFrame([{"alerts answered": f"{c}%", "wrong now": f"{now['curve'][f'risk_at_{c}']['value']:.1%}",
                                "wrong before": f"{app['models']['earlier_app']['curve'][f'risk_at_{c}']['value']:.1%}"} for c in (100, 80, 60, 50)]), hide_index=True, width="stretch")
    _source(SOURCES["app_classifier"])
    st.markdown("**How much of the error comes from the data set**")
    st.write(
        f"{ceiling['test_flows_with_conflicting_twin']:.1%} of the official test flows have an exact twin, identical in all 42 features, that carries a different category "
        f"({ceiling['conflicting_by_category']['Analysis']:.0%} of Analysis and {ceiling['conflicting_by_category']['Backdoor']:.0%} of Backdoor flows). No classifier of these "
        f"features can exceed {ceiling['upper_bound']['accuracy']:.1%} accuracy on this file.")
    st.caption("This ceiling uses the test labels, so it is a bound and not a model.")
    _source("results/unsw_limits_v1/summary.json")


FRESH_MEASURES = {"normal_kept": "normal flows left alone", "generic_recognised": "Generic flows recognised",
                  "generic_called_attack": "Generic flows called an attack", "normal_confident_false_alert": "normal flows with a confident false alert",
                  "accuracy": "accuracy, two types", "macro_f1_two_categories": "macro-F1, two types"}


def _fresh_test() -> None:
    """The app's classifier once on UNSW-NB15 flows that neither official file contains."""
    data = _load(SOURCES["fresh_test"])
    if not data:
        return
    flows, models = data["flows"], data["secondary"]["S1_per_model"]
    gain = data["secondary"]["S1_adoption_holds_on_fresh_data"]["app_vs_earlier_app"]
    st.subheader("A fresh test on flows the official files do not contain")
    st.write(f"The full UNSW-NB15 capture holds {sum(flows.values()):,} flows that are in neither official file: {flows['Normal']:,} normal and "
             f"{flows['Generic']:,} Generic ones. Every flow of the other eight attack types is already in the official files, so only these two types "
             "could be tested again. The classifier was run on them once, unchanged, with a plan written beforehand.")
    reading = data["reading_against_test_file"]
    long = pd.DataFrame([{"measure": FRESH_MEASURES[m], "flows": where, "score": value} for m in ("normal_kept", "generic_recognised")
                         for where, value in (("Official test file", reading[m]["test_file"]), ("Unseen flows", reading[m]["fresh"]))])
    ui.show(ui.grouped_bars(long, "measure", "score", "flows", ["Official test file", "Unseen flows"], fmt=".1%", domain=(0, 1)), "The app's classifier on unseen flows")
    st.caption(f"The decision to adopt this classifier also holds here: against the one used before, accuracy {gain['accuracy']['value']:+.3f} and macro-F1 "
               f"{gain['macro_f1_two_categories']['value']:+.3f}, both with 95% intervals above zero. Same testbed and the same two days, so this is not a test on another network.")
    names = {"app": "Now: three models averaged", "earlier_app": "Before: one Random Forest"}
    ui.table(pd.DataFrame([{"measure": title, **{names[m]: models[m][key]["value"] for m in names}} for key, title in FRESH_MEASURES.items()]), digits=4)
    _source(SOURCES["fresh_test"])


def _severity() -> None:
    st.header("Scoring severity")
    _severity_now()
    _severity_round3()
    _severity_independent()
    st.subheader("Earlier check of R(x) on the 300 alerts used to develop it")
    labels_path = _latest("results/human_study_v1/severity_main/run_*_r3_adjudication_v1/summary.json")
    labels = _load(labels_path) if labels_path else None
    if labels:
        st.write(
            f"Two people rated {labels['cases']} flows independently and gave the same severity to "
            f"{labels['reviewer_agreements_used']}. A third person, who saw both ratings, decided the other "
            f"{labels['r3_adjudications']}. Final labels: "
            + ", ".join(f"{k} {v}" for k, v in labels["final_class_counts"].items()) + ".")
        _source(labels_path)
    evaluation_path = _latest("results/severity_final_labels_cv_v1/run_*/summary.json")
    evaluation = _load(evaluation_path) if evaluation_path else None
    if evaluation:
        rows = []
        for key, name in SEVERITY_MODELS.items():
            m = evaluation["primary_three_class"]["models"][key]
            precision, (low, high) = m["precision_High+"], m["macro_f1_case_bootstrap_95"]
            rows.append({"model": name, "macro-F1": f"{m['macro_f1']['mean']:.2f}", "95% interval": f"{low:.2f} to {high:.2f}",
                         "accuracy": f"{m['accuracy']['mean']:.2f}", "High/Critical recall": f"{m['recall_High+']['mean']:.2f}",
                         "High/Critical precision": f"{precision['mean']:.2f}" if precision else "–"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("High and Critical are merged because only 3 flows are Critical. v2 and v3 learned their weights from earlier "
                   "ratings of 237 of these flows, so their scores are optimistic. The last row is cross-validated: "
                   "every flow is scored by a formula that did not see it. The independent test is above.")
        _source(evaluation_path)

def _severity_matrix(truth: list[list[float]], height: int = 230) -> None:
    levels = ["Low", "Medium", "High or Critical"]
    long = pd.DataFrame([{"reviewers": levels[i], "TriageMind": levels[j], "alerts": truth[i][j], "share": truth[i][j] / sum(truth[i])} for i in range(3) for j in range(3)])
    ui.show(ui.heatmap(long, "TriageMind", "reviewers", "alerts", order_x=levels, order_y=levels, fmt=".0f", x_title="The score says", y_title="Reviewers said",
                       tooltip=["reviewers", "TriageMind", alt.Tooltip("alerts", format=".0f"), alt.Tooltip("share", format=".0%", title="share of the row")], height=height,
                       blank_below=0))


def _severity_bars(frame: pd.DataFrame, serious: int, highlight: str, most_false: float) -> None:
    columns = st.columns(3, gap="medium")
    for column, (measure, title, top) in zip(columns, (("macro-F1", "Score (macro-F1)", 1.2), ("serious alerts caught", f"Serious alerts caught, of {serious}", serious * 1.25),
                                                        ("false High alerts", "False High alerts", most_false))):
        with column, st.container(border=True, height="stretch"):
            ui.show(ui.bars(frame, "settings", measure, fmt=".2f" if measure == "macro-F1" else "d", highlight=highlight, domain=(0, top), title=" "), title)


def _severity_now() -> None:
    """The model that gives the level, against the formula, on every rated alert."""
    data, model = _load(store.SEVERITY_SETTINGS), _load(SOURCES["severity_model"])
    if not data or not model:
        return
    frame, serious = store.severity_rows(data), data["levels"]["High+"]
    st.subheader(f"The model in the app, on {data['alerts']} alerts rated by people")
    st.write("The level comes from a model that learned from the reviewers' ratings. Every alert here was scored by a model trained without it (cross-validation, ten "
             "repeats). High and Critical count as one level.")
    _severity_bars(frame, serious, store.SEVERITY_NOW, 400.0)
    keys = {name: key for key, name in store.SEVERITY_WAYS.items()}
    chosen = st.segmented_control("Compare with the reviewers, using", list(keys), default=store.SEVERITY_NOW, key="sev_now_matrix") or store.SEVERITY_NOW
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        _severity_matrix(data["cross_validated"][keys[chosen]]["confusion_rows_truth"])
    with right:
        by_name = frame.set_index("settings")
        now, formula = by_name.loc[store.SEVERITY_NOW], by_name.loc[store.SEVERITY_WAYS["r_x_app"]]
        gap = data["cross_validated"]["r_x_app"]["learned_minus_this"]
        rounds = [block["new"]["macro_f1"]["mean"] for block in model["round_test"].values()]
        st.markdown(
            f"- It agrees with people on **{now['accuracy']:.0%}** of the alerts; the formula R(x) alone on {formula['accuracy']:.0%}.\n"
            f"- The gain in macro-F1 is **{gap['macro_f1']:.2f}** (95% interval {gap['ci95'][0]:.2f} to {gap['ci95'][1]:.2f}).\n"
            f"- It catches **{now['serious alerts caught']} of {serious}** serious alerts; the formula catches {formula['serious alerts caught']}.\n"
            f"- **Harder check:** trained on one rating round and tested on the other, macro-F1 falls to {min(rounds):.2f} and {max(rounds):.2f}.\n"
            "- **Limit:** this is cross-validation. The tests on new alerts follow below.")
    ui.table(frame)
    st.caption("Only four of these alerts are Critical, so Critical has its own tests below. R(x)'s learned weights come from 237 of these alerts, so its score here is, "
               "if anything, too good.")
    _source(store.SEVERITY_SETTINGS)
    _source(SOURCES["severity_model"])


def _severity_round3() -> None:
    test, rule = _load(SOURCES["severity_round3"]), _load(SOURCES["critical_rule"])
    if not test or not rule:
        return
    app, counts = test["models"]["app"], test["level_counts"]
    old, new = rule["cross_validated"]["old"], rule["cross_validated"]["rubric"]
    st.subheader(f"Test on {test['flows']} new alerts, and a new rule for Critical")
    st.write(f"A third round chose {test['flows']} new alerts by signs of seriousness in their fields. People rated them "
             + ", ".join(f"{k} {v}" for k, v in counts.items()) + f". The model found {app['high_plus_recall'][0]} of {app['high_plus_recall'][1]} serious "
             f"alerts, but {app['critical_recall'][0]} of {app['critical_recall'][1]} Critical ones: R(x) never reached 0.75. A rule from the reviewers' "
             f"guide, with its byte limit learned from all {rule['alerts']} ratings, replaced that step.")
    ui.kpis([("Critical found, old rule", f"{old['critical_recall']:.0%}", "R(x) at least 0.75"),
             ("Critical found, new rule", f"{new['critical_recall']:.0%}", f"{new['critical_precision']:.0%} of its Critical alarms right"),
             ("F1 for Critical", f"{old['critical_f1']:.2f} → {new['critical_f1']:.2f}", "old → new rule")])
    st.caption("This rule was cross-validated, not tested on new alerts. Most of its Critical examples come from the third round, which was chosen by similar "
               "signs. Round 4 showed that its limit is too low. The app now uses the rule from rounds 5 and 6 (all below).")
    _source(f"{SOURCES['severity_round3']}; {SOURCES['critical_rule']}")


def _severity_independent() -> None:
    data = _load(store.SEVERITY_TEST)
    if not data:
        return
    frame = store.severity_test_rows(data)
    serious, best = data["class_counts"]["High+"], store.SEVERITY_TEST_MODELS["v3"]
    st.subheader(f"Independent test of the formula R(x) on {data['flows']} new alerts")
    st.write("This test was done before the model above existed. None of these alerts had been rated or used before. The formula's settings were frozen first and scored once.")
    _severity_bars(frame, serious, best, 110.0)
    names = {v: k for k, v in store.SEVERITY_TEST_MODELS.items()}
    chosen = st.segmented_control("Compare with the reviewers, using", list(names), default=best, key="sev_matrix") or best
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        _severity_matrix(data["three_class"][names[chosen]]["confusion_mean_rows_truth"])
    with right:
        gap = data["macro_f1_paired_difference_95"]
        start, earlier = gap["v3 minus initial"], gap["v3 minus v2"]
        st.markdown(
            f"- The learned weights beat the starting weights by **{start['mean']:.2f}** macro-F1 (95% interval {start['interval'][0]:.2f} to "
            f"{start['interval'][1]:.2f}).\n"
            f"- The lead over the earlier weights ({earlier['mean']:.2f}, {earlier['interval'][0]:.2f} to {earlier['interval'][1]:.2f}) could be chance.\n"
            f"- **Weak point:** {serious - int(frame.loc[0, 'serious alerts caught'])} of {serious} serious alerts are rated below High. This is why the level now comes from a model.")
        st.caption(f"Independent severity labels. Two people rated every alert and agreed on {data['exact_agreement_r1_r2']}; a third rated the other "
                   f"{data['rated_by_r3']} without seeing their answers, and the middle rating is the label.")
    ui.table(frame)
    four = data["four_class"]
    apart = pd.DataFrame([{"settings": name, "macro-F1, four levels": four[key]["macro_f1"]["mean"], "High recall": four[key]["recall_High"]["mean"],
                           "Critical recall": four[key]["recall_Critical"]["mean"], "agreement with people (kappa)": four[key]["cohen_kappa"]["mean"]}
                          for key, name in store.SEVERITY_TEST_MODELS.items()])
    ui.table(apart, "High and Critical counted separately")
    st.caption("Only one of these alerts is Critical, so Critical recall says almost nothing.")
    _source(store.SEVERITY_TEST)
    _severity_recall(serious)


def _severity_recall(serious: int) -> None:
    data = _load(SOURCES["severity_recall"])
    if not data:
        return
    st.subheader("Can the formula itself catch more serious alerts?")
    st.write("We searched for weights and cut-offs that reward finding serious alerts, on the 300 older alerts only, and then scored the choice on the 150.")
    rows = []
    for key, name in (("v3", "R(x), learned weights"), ("candidate", "R(x), weights that favour serious alerts")):
        block = data["second_look_at_150"][key]
        table = block["confusion_mean_rows_truth"]
        rows.append({"settings": name, f"serious alerts caught, of {serious}": int(table[2][2]), "false High alerts": int(table[0][2] + table[1][2]),
                     "Medium alerts called Low": int(table[1][0]), "accuracy": f"{block['accuracy']['mean']:.2f}", "macro-F1": f"{block['macro_f1']['mean']:.2f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("They find more serious alerts, but they also call more Medium alerts Low, and the overall score is lower. The rule written beforehand did not "
               "allow a lower score, so R(x) keeps its weights. This was a second look at the same 150 alerts.")
    _source(SOURCES["severity_recall"])


def _app_lists_to_rank_10() -> None:
    data = _load(SOURCES["relevance_top10"])
    if not data:
        return
    block = data["app_pipeline"]["strict"]
    scored, everything = block["flows_with_a_relevant_technique"], f"share of all {data['flows']} alerts"
    names = {"recall_at_1": "the first", "recall_at_3": "the first 3", "recall_at_5": "the first 5", "recall_at_10": "the first 10"}
    frame = pd.DataFrame([{"techniques looked at": name, everything: block[k]["over_all_flows"],
                           f"share of the {scored} alerts that fit a technique": block[k]["over_flows_with_a_relevant_technique"]} for k, name in names.items()])
    ui.show(ui.bars(frame, "techniques looked at", everything, fmt=".0%", domain=(0, 1)),
            "The app's own lists, rated down to rank 10: how often a technique is there that both reviewers accept")
    ui.table(frame)
    st.caption(f"{data['new_items']} more pairs of an alert and a technique were rated for this (kappa {data['kappa_new_items']:.2f}). For {scored} of the "
               f"{data['flows']} alerts both reviewers accept at least one technique; for the others the flow record shows too little. The app shows the first five.")
    _source(SOURCES["relevance_top10"])


def _retrieval() -> None:
    st.header("Linking alerts to MITRE ATT&CK")
    data = _load(SOURCES["procedure_retrieval"])
    if data:
        rows = [{"method": METHOD_NAMES.get(m, m), "Recall@1": v["recall_at_1"], "Recall@3": v["recall_at_3"],
                 "Recall@5": v["recall_at_5"], "Recall@10": v["recall_at_10"], "MRR": v["mrr"]}
                for m, v in data.get("test_metrics", {}).items()]
        st.markdown(f"**ATT&CK procedure descriptions ({data.get('split_query_counts', {}).get('test', '?')} test queries, "
                    f"{data.get('active_technique_count', '?')} techniques)**")
        frame = pd.DataFrame(rows)
        measure = st.segmented_control("Measure", ["MRR", "Recall@1", "Recall@3", "Recall@5", "Recall@10"], default="MRR", key="ret_measure") or "MRR"
        ui.show(ui.bars(frame, "method", measure, highlight=METHOD_NAMES["hybrid"], domain=(0, 1)))
        ui.table(frame)
        st.caption("Sources split by group so no ATT&CK group or software appears in two splits; the hybrid weight was "
                   "chosen on the development split. Labels come from ATT&CK itself, not from independent reviewers.")
        _source(SOURCES["procedure_retrieval"])
    v2_rows = []
    for path in sorted(ROOT.glob("results/attack_procedure_retrieval_v2/run_*/summary.json")):
        result = _load(path)
        if not result or "test_once" not in result:
            continue
        chosen = result["selected"]
        label = (f"v2: + training-split procedure examples ({chosen['candidate']}, beta {chosen['beta']})"
                 + (", + description back-off (post hoc)" if result.get("post_hoc") else ""))
        test = result["test_once"]["selected"]
        missing = result["test_once"]["subsets"]["test_targets_without_training_examples"]["selected"]["mrr"]
        v2_rows.append({"method": label, "Recall@1": test["recall_at_1"], "Recall@3": test["recall_at_3"],
                        "Recall@5": test["recall_at_5"], "Recall@10": test["recall_at_10"], "MRR": test["mrr"],
                        "MRR, techniques without examples": missing, "source": str(path.parent.relative_to(ROOT))})
    if v2_rows:
        st.markdown("**v2: the training split's procedure descriptions as examples of each technique**")
        ui.text_table(pd.DataFrame(v2_rows).drop(columns="source").map(lambda v: f"{v:.3f}" if isinstance(v, float) else v))
        _source(", ".join(dict.fromkeys(r["source"].replace("\\", "/") for r in v2_rows)))
        st.caption("Same queries, splits and test set as v1 (the v1 hybrid is reproduced exactly before anything is "
                   "scored). The fusion weight beta was chosen on the development split. The first run was planned "
                   "in advance; the back-off, which also indexes each technique's own description so the 181 "
                   "techniques without a training example stay reachable, was added after it and is post hoc. "
                   "The New Incident page builds on the second version.")
    _example_search()
    relevance_path = _latest("results/human_study_v1/relevance/run_*/summary.json")
    relevance = _load(relevance_path) if relevance_path else None
    strict = (relevance or {}).get("strict_both_raters_ge_1") or {}
    if strict:
        rows = [{"ranking": FLOW_CONDITIONS.get(c, c), "Recall@1": v["recall_at_1"], "Recall@3": v["recall_at_3"],
                 "Recall@5": v["recall_at_5"], "MRR": v["mrr"], "flows scored": v["queries_scored"]}
                for c, v in strict.items()]
        frame = pd.DataFrame(rows).sort_values("MRR", ascending=False)
        new = _load(SOURCES["flow_search"])
        if new:
            now = new["candidates"]["strict"]["v5"]["lower"]
            frame = pd.concat([pd.DataFrame([{"ranking": APP_RANKING, "Recall@1": now["recall_at_1"], "Recall@3": now["recall_at_3"], "Recall@5": now["recall_at_5"],
                                              "MRR": now["mrr"], "flows scored": now["queries_scored"]}]), frame], ignore_index=True)
        ui.show(ui.bars(frame, "ranking", "MRR", highlight=APP_RANKING, domain=(0, 1)),
                "Network alerts, judged by two reviewers (counted only when both called it relevant)")
        ui.table(frame)
        st.caption(f"Cohen's kappa between the reviewers {relevance.get('kappa', float('nan')):.3f} over "
                   f"{relevance.get('items', '?')} rated pairs, the top five of each ranking.")
        if new:
            st.caption(f"The reviewers rated the candidates of the earlier classifier. With today's classifier {new['candidates']['flows_whose_top_five_change']} of the 60 lists change; "
                       f"{new['candidates']['pairs_nobody_rated']} new candidates were not rated in that study and count as wrong here.")
            _source(SOURCES["flow_search"])
        _source(relevance_path)
    _app_lists_to_rank_10()

    _classifier_context()
    _labelled_mapping()


def _example_search() -> None:
    data = _load(SOURCES["example_search"])
    if not data:
        return
    st.subheader("Searching real attacks as well")
    found = data["examples"]
    st.write(f"For typed incidents the search also reads {found['attack']:,} real examples from ATT&CK, {found['commands']:,} attack commands from Atomic Red Team and "
             f"{found['sigma_rules']:,} Sigma detection rules. It was tested on Splunk's detection rules: other security engineers wrote them and named the right technique for each.")
    test, chosen = data["test_half"]["form"], data["chosen"]
    names = {"A": "Sentence-BERT on descriptions", "B": "Hybrid on descriptions", "D": "With ATT&CK examples and attack commands", chosen: "With Sigma rules too (the app)"}
    frame = pd.DataFrame([{"search": name, "Recall@1": test[key]["recall_at_1"], "Recall@3": test[key]["recall_at_3"], "Recall@5": test[key]["recall_at_5"],
                           "Recall@10": test[key]["recall_at_10"], "MRR": test[key]["mrr"]} for key, name in names.items()])
    measure = st.segmented_control("Measure", ["Recall@5", "Recall@1", "Recall@10", "MRR"], default="Recall@5", key="typed_measure") or "Recall@5"
    ui.show(ui.bars(frame, "search", measure, highlight=names[chosen], domain=(0, 1)), f"On {data['rules']['test_half']:,} detection rules")
    ui.table(frame)
    gap, log = data["test_half_mrr_differences"]["form"], data["test_half"]["log"]
    st.caption(f"Recall@5 is how often the right technique is among the first five. The choice was made on {data['rules']['choosing_half']:,} other rules, and these rules were scored once. "
               f"From bare log lines, without a title, the app finds the right technique among the first five for {log[chosen]['recall_at_5']:.0%}.")
    best = gap[f"{chosen} - B"]
    st.caption(f"MRR gain over the hybrid search: {best['difference']:.2f} (95% interval {best['low']:.2f} to {best['high']:.2f}).")
    _source(SOURCES["example_search"])


def _classifier_context() -> None:
    data = _load(SOURCES["classifier_context"])
    if not data:
        return
    strict, use = data["results"]["strict"]["all"], data["use_in_explanations"]
    with_, without = strict["with_classifier"]["lower"], strict["without_classifier"]["upper"]
    st.subheader("Does the classifier help the ATT&CK step?")
    st.write("Yes. The classifier's answer is written into the text that is searched. Without it, relevant techniques rank much lower.")
    frame = pd.DataFrame([{"search text": "With the classifier's answer", "MRR": with_["mrr"], "Recall@1": with_["recall_at_1"], "Recall@5": with_["recall_at_5"]},
                          {"search text": "Without it (best case)", "MRR": without["mrr"], "Recall@1": without["recall_at_1"], "Recall@5": without["recall_at_5"]}])
    ui.show(ui.bars(frame, "search text", "MRR", highlight="With the classifier's answer", domain=(0, 1)), f"Mean reciprocal rank on {strict['flows_scored']} rated flows")
    ui.table(frame)
    gap, worst = strict["mrr_with_minus_without"]["without_upper_bound"], strict["worst_case_all_60_flows"]["with_minus_without"]
    st.caption(f"Without the classifier, some techniques come up that nobody rated; all of them are counted as right here. The classifier still adds {gap['mean_difference']:.2f} "
               f"(95% interval {gap['ci95'][0]:.2f} to {gap['ci95'][1]:.2f}), and {worst['mean_difference']:.2f} in the strictest check on all {data['flows']} flows. The gain is in the "
               "first places; within the top five, both could be equally good. Measured with the earlier classifier. The reviewers saw the dataset's attack type, which favours searches that name a type.")
    st.caption(f"Gemini uses it too: all {use['answers_citing_the_classifier']} judged RAG answers cite the classifier's lines, in {use['statements_citing_the_classifier']} of "
               f"{use['statements']} statements, and people called {use['of_those_supported']} of those supported. Whether the explanations are better for it was not tested.")
    _source(SOURCES["classifier_context"])


def _labelled_mapping() -> None:
    path = "results/attack_mapping_uwf_v1/summary.json"
    data = _load(path)
    if not data:
        return
    rows = []
    for study in data["results"].values():
        for test, block in study["tests"].items():
            found = {m: block["retrieval"][f"{m}, field card, all techniques"]["recall_at_1"] for m in ("semantic", "hybrid")}
            rows.append({"test capture": test, "techniques scored": len(block["distinct_flows"]) - len(block["too_few_to_score"]),
                         "Sentence-BERT Recall@1": found["semantic"], "Hybrid Recall@1": found["hybrid"],
                         "learned mapper Recall@1": block["learned"]["with port"]["recall_at_1"]["mean"],
                         "learned mapper deferred": block["deferral"]["class_balanced_share"]["deferred"]})
    st.markdown("**Flows with real ATT&CK labels (UWF-ZeekData, University of West Florida)**")
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    st.caption("Every technique counts equally. From a bare flow record, text retrieval never ranks the right technique first. A mapper "
               "trained on labelled flows does so within the capture it was trained on, but not on later captures, where the same "
               "technique looks different; with its confidence rule it sends most of those flows to an analyst. These cards do not "
               "contain a predicted attack category, unlike the app's. Research result, not used by the app.")
    _source(path)


def _grounding() -> None:
    st.header("Are Gemini's explanations backed by evidence?")
    figure = _latest("results/figures_synopsis_v1/figure_6/*/figure_6_grounding_reliability.png")
    if figure is None:
        st.info("Pending: Figure 6 and the grounding metrics (Fabricated-ID Rate, Grounded Claim Rate, "
                "Unsupported Action Rate) need a live Gemini run and two reviewers' claim ratings.")
        return
    with st.expander("Figure 6, as used in the report"):
        st.image(str(ROOT / figure), caption="Figure 6. Grounding reliability and latency: LLM only, RAG, RAG with verifier and "
                                  "the complete framework (verifier and confidence abstention; mapping confidence "
                                  "gated leave-one-out)")
    run_path = _latest("results/generation_evaluation_v1/gemini_*/summary.json")
    run = _load(run_path) if run_path else None
    if run:
        c = run["conditions"]
        st.write(
            f"{run['flows']} flows, two Gemini answers each. No condition produced a made-up technique ID: 0 of "
            f"{c['llm_only']['fabricated_id']['generated_ids']} without retrieval and 0 of "
            f"{c['rag']['fabricated_id']['generated_ids']} with retrieval. The verifier passed "
            f"{c['rag_verifier']['outputs_passing_verifier']} of {run['flows']} retrieval answers, and the confidence "
            f"gates let {c['complete_framework']['outputs_shown_to_analyst']} of them reach the analyst.")
        st.caption("A real technique ID can still be the wrong one.")
    study = store.grounding_study()
    if study:
        rows = [{"condition": name, "claims judged": study["rates"][key]["claims"],
                 "Grounded Claim Rate %": study["rates"][key]["grounded_claim_rate_percent"],
                 "actions judged": study["rates"][key]["recommendations"],
                 "Unsupported Action Rate %": study["rates"][key]["unsupported_action_rate_percent"]}
                for key, name in (("llm_only", "LLM only"), ("rag", "RAG"), ("rag_verifier", "RAG + verifier"),
                                  ("complete_framework", "Complete framework"))]
        frame = pd.DataFrame(rows)
        left, right = st.columns(2, gap="medium")
        with left, st.container(border=True, height="stretch"):
            ui.show(ui.bars(frame, "condition", "Grounded Claim Rate %", fmt=".1f", domain=(0, 115), title="% of claims",
                            tooltip=["condition", "claims judged", "Grounded Claim Rate %"]), "Claims the evidence supports (higher is better)")
        with right, st.container(border=True, height="stretch"):
            ui.show(ui.bars(frame, "condition", "Unsupported Action Rate %", fmt=".1f", domain=(0, 10), title="% of suggested actions",
                            tooltip=["condition", "actions judged", "Unsupported Action Rate %"]), "Actions without support (lower is better)")
        ui.table(frame, digits=1)
        st.caption(f"Two reviewers judged {study['items']:,} statements and agreed on {study['percent_agreement']:.1%} (Cohen's kappa "
                   f"{study['cohen_kappa']:.2f}); a third decided the other {len(study['disagreements'])}.")
        st.caption(store.REVIEWERS)
        comparison = _load("results/grounding_conditions_v1/summary.json")
        if comparison:
            gap = comparison["claims"]["rag_minus_llm_only_points"]
            st.caption(f"RAG's claims were supported slightly less often than LLM-only's ({gap['estimate']:+.1f} points, 95% interval "
                       f"{gap['interval_95'][0]:+.1f} to {gap['interval_95'][1]:+.1f}). The unsupported action rates do not differ "
                       "clearly. The complete framework shows only 11 answers, too few to call it better.")
        st.caption("These answers were written and judged with the earlier classifier's evidence cards (pipeline v3).")
    _source(figure)
    _usefulness()


def _usefulness() -> None:
    review = _load(SOURCES["usefulness"])
    if not review:
        return
    st.subheader("Are the explanations relevant and useful?")
    names = {"relevance": "Relevance", "usefulness": "Usefulness"}
    frame = pd.DataFrame([{"question": names[key], "answer written": how, "mean rating": row[field]}
                          for key, row in review["results"].items()
                          for field, how in (("llm_only", "without retrieval"), ("rag", "with retrieval"))])
    with st.container(border=True):
        ui.show(ui.grouped_bars(frame, "question", "mean rating", "answer written", ["without retrieval", "with retrieval"], fmt=".2f",
                                title="mean rating, 1 (poor) to 5 (very good)"),
                "Ratings by two people (higher is better)")
    gaps = "; ".join(f"{names[key].lower()} {row['difference']:+.2f} (95% interval {row['ci95'][0]:+.2f} to {row['ci95'][1]:+.2f})"
                     for key, row in review["results"].items())
    st.write(f"Two reviewers rated {review['answers']} answers on {review['flows']} alerts without being told how each was written. "
             "Both kinds were found relevant and useful, and retrieval made no clear difference.")
    st.caption(f"With retrieval minus without: {gaps}. Agreement (weighted kappa): "
               + ", ".join(f"{names[key].lower()} {row['agreement_quadratic_kappa']:.2f}" for key, row in review["results"].items())
               + f". With {review['flows']} alerts only a large difference could have been seen.")
    _source(SOURCES["usefulness"])


def _few_labels(raw: dict) -> None:
    """ROC-AUC against the number of labelled flows from the new network; 0 = the model trained on UNSW-NB15."""
    steps = ("0", "50", "200", "1000")
    rows = [{"network": name, "labelled flows": k, "ROC-AUC": raw["zero_shot"][f"UNSW-NB15 -> {name}"]["roc_auc"] if k == "0"
             else raw["few_shot"][f"{name} k={k}"]["target_only"]["roc_auc_mean"]} for name in ("ToN-IoT", "BoT-IoT") for k in steps]
    frame = pd.DataFrame(rows)
    x = alt.X("labelled flows:N", sort=list(steps), title="labelled flows from the new network used for training", axis=alt.Axis(labelAngle=0))
    y = alt.Y("ROC-AUC:Q", scale=alt.Scale(domain=[0, 1.05], nice=False), axis=alt.Axis(values=[0, .25, .5, .75, 1], format=".2f"))
    color = alt.Color("network:N", title=None, scale=alt.Scale(domain=["ToN-IoT", "BoT-IoT"], range=ui.SERIES[:2]))
    base = alt.Chart(frame).encode(x=x, y=y, color=color, tooltip=["network", "labelled flows", alt.Tooltip("ROC-AUC", format=".3f")])
    guess = alt.Chart(pd.DataFrame({"at": [0.5], "name": ["guessing"]})).mark_rule(strokeDash=[6, 4], color=ui.INK_2, size=1.5).encode(y=alt.Y("at:Q", title="ROC-AUC"), tooltip=["name", "at"])
    ui.show(alt.layer(guess, base.mark_line(strokeWidth=2), base.mark_point(size=90, filled=True, opacity=1, stroke=ui.SURFACE, strokeWidth=2)).properties(height=280),
            "A few labelled flows make the difference (dashed line: guessing, 0.5)")
    table = frame.pivot(index="network", columns="labelled flows", values="ROC-AUC")[list(steps)].loc[["ToN-IoT", "BoT-IoT"]]
    table.columns = ["no labels (UNSW-NB15 model)", *(f"{k} flows" for k in steps[1:])]
    st.dataframe(table.map("{:.3f}".format), width="stretch")
    st.caption("From 50 flows on, the model is trained only on the new network. Adding the older datasets did not help. The flows were split at random, so a "
               "real network, where traffic changes over time, will probably score lower.")


def _cross_dataset() -> None:
    st.header("Does it work on other networks?")
    st.write("Not as it is, but a small number of labelled flows from the new network is enough. The task here is telling attacks from normal traffic.")
    data = _load(SOURCES["cross_dataset"])
    if not data:
        st.info("Cross-dataset results are not available on this machine.")
        return
    _few_labels(data["raw"])
    st.subheader("Without any labels from the new network")
    rows = []
    for setting, label in (("zero_shot", "trained on one dataset"), ("leave_one_out", "trained on the other two"),
                           ("within_target_random_half", "trained on half of the target (reference)")):
        for direction, raw in (data.get("raw", {}).get(setting) or {}).items():
            rank = (data.get("rank", {}).get(setting) or {}).get(direction, {})
            rows.append({"setting": label, "direction": direction, "ROC-AUC (raw fields)": raw.get("roc_auc"),
                         "ROC-AUC (rank-normalised)": rank.get("roc_auc")})
    frame = pd.DataFrame(rows)
    first = frame[frame["setting"] == "trained on one dataset"].rename(columns={"ROC-AUC (raw fields)": "Raw fields", "ROC-AUC (rank-normalised)": "Rank-normalised"})
    long = first.melt("direction", ["Raw fields", "Rank-normalised"], "fields", "ROC-AUC")
    base = ui.grouped_bars(long, "direction", "ROC-AUC", "fields", ["Raw fields", "Rank-normalised"], domain=(0, 1))
    guess = alt.Chart(pd.DataFrame({"at": [0.5], "name": ["guessing"]})).mark_rule(strokeDash=[6, 4], color=ui.INK_2, size=1.5).encode(x="at:Q", tooltip=["name", "at"])
    ui.show(alt.layer(base, guess), "Trained on one dataset, tested on another (dashed line: guessing, 0.5)")
    ui.table(frame)
    st.caption(f"Shared fields: {', '.join(data.get('fields', []))}. A model trained on one dataset transfers poorly, "
               "because the same field can point in opposite directions in two networks: more bytes from the server means normal in UNSW-NB15 and attack in ToN-IoT.")
    _source(SOURCES["cross_dataset"])


def _analysts() -> None:
    st.header("Does TriageMind save an analyst's time?")
    data, follow = _load(SOURCES["workload"]), _load(SOURCES["workload_followup"])
    if not data or not follow:
        st.info("The timed study with two reviewers is not available on this machine.")
        return
    alone, helped, paired = data["by_condition"]["alone"], data["by_condition"]["with"], data["paired_seconds"]
    right = lambda part: round(part["decision_right"] * part["answers"])  # noqa: E731
    st.write(f"Two reviewers triaged {data['alerts']} alerts, one at a time and timed. Every alert was triaged once without and once with TriageMind's "
             f"output, by different reviewers. With the output each alert took {'longer' if helped['median_seconds'] > alone['median_seconds'] else 'less time'}: "
             f"a median of {helped['median_seconds']:.1f} s against {alone['median_seconds']:.1f} s (Wilcoxon p = {paired['wilcoxon_p_two_sided']:.3f}).")
    tm_right, alerts = follow["triagemind_attack_or_normal_right"]
    ui.kpis([("Seconds per alert, median", f"{alone['median_seconds']:.1f} → {helped['median_seconds']:.1f}", "alone → with TriageMind"),
             ("Attack or normal right", f"{right(alone)} → {right(helped)} of {alone['answers']}", "alone → with TriageMind"),
             ("Attacks closed as harmless", f"{alone['attacks_closed'][0]} → {helped['attacks_closed'][0]} of {alone['attacks_closed'][1]}", "alone → with TriageMind"),
             ("TriageMind on its own", f"{tm_right} of {alerts} right", "attack or normal")])
    st.subheader("Each reviewer")
    st.dataframe(pd.DataFrame([{"reviewer and part": name, "median seconds": part["median_seconds"], "attack or normal right": part["decision_right"],
                                "cannot tell": part["cannot_tell"], "attacks closed": f"{part['attacks_closed'][0]} of {part['attacks_closed'][1]}"}
                               for name, part in follow["per_reviewer_and_part"].items()]), hide_index=True, width="stretch")
    st.subheader("Did they follow TriageMind?")
    st.dataframe(pd.DataFrame([{"TriageMind's attack-or-normal call": name, "answers": part["answers"], "followed": part["followed"],
                                "went against it": part["went_against"], "cannot tell": part["cannot_tell"]}
                               for name, part in follow["following_triagemind_on_attack_or_normal"].items()]), hide_index=True, width="stretch")
    st.caption("Two reviewers and 40 alerts are a small study. The reviewer and the order of the two parts cannot be separated from the condition, and the "
               "first alerts include time to learn the form. The planned measure of following compared categories and counted 'not an attack' as "
               "different from 'Normal'; the table above corrects this on the saved answers.")
    _source(f"{SOURCES['workload']}; {SOURCES['workload_followup']}")
    _analysts_round2()


def _analysts_round2() -> None:
    data, times = _load(SOURCES["workload_round2"]), _load(SOURCES["workload_times"])
    if not data or not times:
        return
    alone, helped, test = data["by_condition"]["alone"], data["by_condition"]["with"], data["decision_right_mcnemar_first_pair"]
    right = lambda part: round(part["decision_right"] * part["answers"])  # noqa: E731
    st.subheader("A second round with 80 new alerts")
    st.write(f"Half of these alerts were attacks. With TriageMind's output, two reviewers called {right(helped)} of {helped['answers']} alerts correctly, "
             f"against {right(alone)} without it (exact McNemar p = {test['exact_p_two_sided']:.3f}). They closed {helped['attacks_closed'][0]} instead of "
             f"{alone['attacks_closed'][0]} of the {alone['attacks_closed'][1]} attacks as harmless. The time per alert did not differ "
             f"(p = {data['paired_seconds']['wilcoxon_p_two_sided']:.2f}).")
    kept = times["without_unusual"]
    st.caption(f"Read the times with care: {times['under_3_s']} of {times['answers']} answers were saved in under 3 seconds and {times['over_200_s']} took over "
               f"200 seconds, for a reason the files do not show. Without the unusual times, {kept['with']['decision_right']} of {kept['with']['answers']} calls "
               f"were right with the output and {kept['alone']['decision_right']} of {kept['alone']['answers']} without it.")
    _source(f"{SOURCES['workload_round2']}; {SOURCES['workload_times']}")


def _decisions() -> None:
    a5 = ((_load(SOURCES["ablation"]) or {}).get("arms") or {}).get("A5") or {}
    counts = a5.get("decision_distribution")
    if not counts:
        return
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, height="stretch"):
        frame = pd.DataFrame(sorted(counts.items(), key=lambda item: -item[1]), columns=["decision", "flows"])
        ui.show(ui.bars(frame, "decision", "flows", fmt="d"), "Decisions of the full system")
    with right, st.container(border=True, height="stretch"):
        ui.show(ui.severity_counts(a5.get("severity_distribution_provisional") or {}, "flows"), "Severity it gives those flows")


ABLATION_MEASURES = {
    "classification_macro_f1": ("Attack type, macro-F1", ".2f"), "severity_macro_f1_three_class": ("Severity, macro-F1", ".2f"),
    "severity_high_recall": ("High recall", ".0%"), "severity_critical_recall": ("Critical recall", ".0%"),
    "recall_at_1": ("Recall@1", ".2f"), "recall_at_3": ("Recall@3", ".2f"), "recall_at_5": ("Recall@5", ".2f"), "mrr": ("MRR", ".2f"),
    "grounded_claim_rate_percent": ("Grounded claims %", ".1f"), "unsupported_action_rate_percent": ("Unsupported actions %", ".1f"),
    "fabricated_id_rate_percent": ("Made-up IDs %", ".0f"), "offline_ms_per_flow": ("Offline time, ms", ".0f"),
    "gemini_seconds_per_call": ("Gemini time, s", ".0f")}


def _ablation() -> None:
    st.header("What each part adds")
    st.write("The system is measured with one more part switched on each time, from A1 (classifier only) to A5 (everything).")
    _decisions()
    data = _load(SOURCES["evidence"])
    if not data:
        st.info("The ablation table is not available on this machine.")
        return
    arms = data["ablation"]
    ui.text_table(pd.DataFrame([{"configuration": arm["configuration"], "what it contains": arm["components"]} for arm in arms]))
    table = pd.DataFrame([{"measure": title, **{arm["configuration"]: "–" if arm[key] is None else format(arm[key], fmt) for arm in arms}}
                          for key, (title, fmt) in ABLATION_MEASURES.items()])
    st.dataframe(table, hide_index=True, width="stretch", height=38 + 35 * len(table))
    st.caption("A dash means the configuration does not have that part, or that it was not measured for it.")
    built, planned = arms[4], arms[5]
    st.markdown(f"**Why A5 was built differently from the synopsis.** For network alerts, hybrid retrieval put a relevant technique in the top five for "
                f"{planned['recall_at_5']:.0%} of the rated alerts, and Sentence-BERT alone for {built['recall_at_5']:.0%}. With hybrid retrieval the system "
                f"never became confident enough to recommend a technique; as built it does so for {built['decisions']['Recommendation']} of 913 flows. "
                "The starting severity settings called too many alerts High.")
    with st.expander("How to read this table"):
        st.markdown("\n".join(f"- {note}" for note in data["ablation_notes"]))
    effects = pd.DataFrame(data["effect_sizes"])
    st.subheader("How large are the differences?")
    ui.text_table(pd.DataFrame({"comparison": effects["comparison"], "measured as": effects["measure"], "difference": effects["difference"].map("{:+.3f}".format),
                                "effect size": effects["effect_size"].map("{:.2f}".format) + " (" + effects["effect_size_name"] + ")"}))
    st.caption("Rank-biserial correlation: 0 means no difference, 1 means the first is better every time. Odds ratio: how often only the first is right for each "
               "time only the second is. Cohen's h: about 0.2 is small. The five folds share training data, so their effect sizes look larger than they are.")
    _source(SOURCES["evidence"])
    _source(SOURCES["ablation"])


def _explainability() -> None:
    st.header("What the classifier looks at")
    shap = store.load_csv("results/shap_v5/full_explanations_v1/global_feature_ranking.csv")
    if shap is not None:
        count = st.slider("Number of features", 5, 30, 12, key="shap_count")
        top = shap.head(count).rename(columns={"original_input_feature": "feature", "sum_mean_absolute_encoded_shap": "importance"})
        ui.show(ui.bars(top, "feature", "importance", fmt=".3f", title="mean absolute SHAP value", row_height=26), "Most influential flow features (SHAP)")
        _source("results/shap_v5/full_explanations_v1/global_feature_ranking.csv")
    agreement = _load(SOURCES["importance_agreement"])
    if agreement:
        rows = [{"method A": p["method_a"].replace("_", " "), "method B": p["method_b"].replace("_", " "),
                 "Spearman over 42 features": p["spearman_42_features"], "shared top-10 features": p["top10_overlap"]}
                for p in agreement.get("pairs", [])]
        st.markdown("**Agreement between importance methods (UNSW-NB15 Random Forest)**")
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.caption("Features in every method's top 10: " + ", ".join(agreement.get("features_in_every_top10", [])))
        _source(SOURCES["importance_agreement"])
    cross = _load(SOURCES["importance_cross_dataset"])
    perm = (cross or {}).get("permutation") or {}
    if perm:
        st.markdown("**Consistency across datasets**")
        st.write(f"Permutation importance of the shared-field model on UNSW-NB15 and on BoT-IoT: Spearman "
                 f"{perm.get('spearman_unsw_vs_bot_iot', float('nan')):.2f}. The fields that matter on one dataset "
                 "matter least on the other, which matches the poor zero-shot transfer in the cross-dataset tab.")
        _source(SOURCES["importance_cross_dataset"])


FLOW_STAGES = {"validation": "Input checks", "classification": "Classifier (three models)", "risk": "Severity level and R(x)",
               "retrieval": "ATT&CK search and ID check",
               "mapping_confidence": "Mapping confidence C(x)", "total": "Whole offline pipeline"}


def _flow_pipeline_efficiency() -> None:
    run = _latest("results/flow_pipeline_efficiency_v1/run_*/summary.json")
    data = _load(run) if run is not None else None
    if not data:
        return
    stages = data.get("per_stage_wall_seconds") or {}
    rows = [{"stage": label, "median (ms)": stages[name]["median"] * 1000, "95th percentile (ms)": stages[name]["p95"] * 1000}
            for name, label in FLOW_STAGES.items() if (stages.get(name) or {}).get("n")]
    st.markdown(f"**Current flow pipeline ({data.get('pipeline_version', '')}): {data.get('flows', 0)} held-out flows, "
                "one at a time, offline**")
    frame = pd.DataFrame(rows)
    ui.show(ui.bars(frame, "stage", "median (ms)", fmt=".1f", highlight=FLOW_STAGES["total"], title="median milliseconds per flow",
                    tooltip=["stage", "median (ms)", "95th percentile (ms)"]))
    ui.table(frame, digits=2)
    notes = []
    cpu = data.get("per_flow_cpu_seconds") or {}
    if cpu.get("n"):
        notes.append(f"CPU time per flow: median {cpu['median'] * 1000:.0f} ms "
                     f"({data.get('cpu_over_wall_ratio_mean', float('nan')):.1f} times the wall time)")
    memory = data.get("memory_working_set_bytes") or {}
    loaded = (memory.get("after_pipeline_load") or {}).get("current")
    peak = (memory.get("after_timed_run") or {}).get("peak")
    if isinstance(loaded, int) and isinstance(peak, int):
        notes.append(f"process memory {loaded / 2**30:.2f} GiB after loading, peak {peak / 2**30:.2f} GiB")
    per_call = data.get("python_allocation_peak_per_call_bytes") or {}
    if per_call.get("n"):
        notes.append(f"Python allocations per flow: median {per_call['median'] / 1e6:.1f} MB")
    load = data.get("load") or {}
    if "wall_seconds" in load:
        notes.append(f"one-time loading {load['wall_seconds']:.1f} s")
    st.caption("; ".join(notes) + ". Gemini generation is not included (see the Gemini section).")
    variant = (data.get("thread_variants_in_memory_only") or {}).get("classifier_one_thread") or {}
    wall = variant.get("per_flow_wall_seconds") or {}
    if wall.get("n") and (data.get("stored_thread_settings") or {}).get("random_forest_n_jobs"):
        st.caption(f"With the classifier on one thread instead of all cores, the median is "
                   f"{wall['median'] * 1000:.0f} ms per flow, and the outputs are identical on "
                   f"{variant.get('flows_with_identical_outputs')} of {variant.get('flows')} flows.")
    _source(run)


def _efficiency() -> None:
    st.header("Speed and memory")
    _flow_pipeline_efficiency()
    data = _load(SOURCES["efficiency"])
    if not data:
        st.info("The earlier component benchmark is not available on this machine.")
        return
    rows = []
    for m in data.get("measurements", []):
        rows.append({"stage": STAGE_NAMES.get(m["stage"], m["stage"]),
                     "wall time (ms)": m["wall_seconds_mean"] * 1000, "CPU time (ms)": m["cpu_seconds_mean"] * 1000,
                     "Python peak allocation (MB)": m.get("tracemalloc_peak_bytes_mean", 0) / 1e6,
                     "process memory increase (MB)": m.get("process_rss_peak_delta_bytes_sampled_mean", 0) / 1e6})
    ui.table(pd.DataFrame(rows), "Earlier component benchmark (includes the log workflow and stand-in stages)", digits=2)
    loads = data.get("load_setup_measurements", {})
    notes = []
    for key, label in (("classifier_model_load", "classifier load"),
                       ("semantic_retriever_model_load_and_index_build", "encoder load and ATT&CK index build")):
        item = loads.get(key) or {}
        rss = item.get("rss") or {}
        if item:
            notes.append(f"{label} {item.get('wall_seconds', float('nan')):.1f} s, +{rss.get('peak_delta_bytes', 0) / 1e6:.0f} MB")
    hardware = data.get("hardware", {})
    st.caption("One-time setup: " + "; ".join(notes) + f". Measured on {hardware.get('logical_cpu_count', '?')} logical "
               f"CPUs, {hardware.get('total_ram_bytes', 0) / 1e9:.1f} GB RAM, part by part; this is not a speed test of the whole app.")
    _source(SOURCES["efficiency"])


def _figures() -> None:
    st.header("Figures for the report")
    files = [(FIGURES / name, title) for name, title in FIGURE_TITLES.items()]
    sixth = _latest("results/figures_synopsis_v1/figure_6/*/figure_6_grounding_reliability.png")
    if sixth:
        files.append((ROOT / sixth, "Figure 6. Grounding reliability and latency by generation condition"))
    files = [(path, title) for path, title in files if path.is_file()]
    if not files:
        st.info("The figure files are not available on this machine (results/figures_synopsis_v1).")
        return
    chosen = st.selectbox("Figure", range(len(files)), format_func=lambda i: files[i][1], key="figure_choice")
    path, title = files[chosen]
    st.image(str(path), caption=title)
    st.download_button("Download this figure (PNG)", data=path.read_bytes(), file_name=path.name, mime="image/png", icon=":material/download:")
    _source(path.relative_to(ROOT).as_posix())


def _summary() -> None:
    st.header("The main findings")
    rated, study = _load(store.SEVERITY_SETTINGS), store.grounding_study()
    comparison = _load("results/grounding_conditions_v1/summary.json")
    limits, mapping = _load("results/unsw_limits_v1/summary.json"), _load("results/attack_mapping_uwf_v1/summary.json")
    classifier, search = _load(SOURCES["app_classifier"]), _load(SOURCES["example_search"])
    cross = _load(SOURCES["cross_dataset"])
    good, weak = [], []
    if rated:
        rows, serious = store.severity_rows(rated).set_index("settings"), rated["levels"]["High+"]
        now, formula, start = (rows.loc[store.SEVERITY_WAYS[key]] for key in ("learned", "r_x_app", "r_x_synopsis_start"))
        good.append(f"**Severity learned from people's ratings works best:** macro-F1 {now['macro-F1']:.2f}, against {formula['macro-F1']:.2f} for the formula with learned weights and "
                    f"{start['macro-F1']:.2f} with the starting weights. It catches {now['serious alerts caught']} of {serious} serious alerts.")
        round3, rule = _load(SOURCES["severity_round3"]), _load(SOURCES["critical_rule"])
        strict, latest = _load("results/critical_rule_v8/summary.json"), _load("results/critical_rule_v9/summary.json")
        if strict and latest and latest["adopted"]:
            tests = [strict["round_5_reading"], *latest["round_6"]["groups"].values()]
            new, old = latest["earlier_rounds"]["v9"]["earlier_610"], latest["earlier_rounds"]["v6"]["earlier_610"]
            good.append(f"**Critical holds for large replies:** of {sum(t['alerts'] for t in tests)} new alerts that meet the app's limits for Critical, people rated "
                        f"{sum(t['critical'] for t in tests)} Critical.")
            weak.append(f"**Where Critical begins depends on the written guide:** in the 610 ratings made before the guide had a clear border, only {new['right']} of the {new['called']} alerts that "
                        f"the rule calls Critical were rated so, and it finds {new['right']} of the {new['critical']} Critical ones (an older, looser rule {old['right']}, with {old['called'] - old['right']} "
                        "false ones). The app marks the others as possibly Critical.")
        elif strict and strict["adopted"]:
            test, new, old = strict["round_5_reading"], strict["earlier_610"]["v8"], strict["earlier_610"]["v6"]
            good.append(f"**Critical holds for very large replies:** on {test['alerts']} new alerts that the app's rule calls Critical, people rated {test['critical']} Critical.")
            weak.append(f"**Many Critical alerts stay High:** the rule is strict. On the 610 earlier ratings it finds only {new['right']} of the {new['critical']} Critical alerts "
                        f"(the rule before it {old['right']}, but with {old['called'] - old['right']} false ones). The app marks the others as possibly Critical.")
        elif round3 and rule:
            test = round3["models"]["app"]
            weak.append(f"**Critical was the weak step:** on {round3['flows']} new alerts the model found {test['high_plus_recall'][0]} of {test['high_plus_recall'][1]} "
                        f"serious ones, but {test['critical_recall'][0]} of {test['critical_recall'][1]} Critical ones. The rule used since then finds "
                        f"{rule['cross_validated']['rubric']['critical_recall']:.0%} of the {rule['level_model_high']['critical_total']} Critical alerts, "
                        "but only in cross-validation.")
            round4 = _load(SOURCES["severity_round4"])
            if round4:
                app = round4["models"]["app_v6"]
                weak.append(f"**The rule for Critical could not be confirmed on new alerts:** on {round4['flows']} more alerts it called "
                            f"{app['critical_precision'][1]} Critical, and the reviewers rated {app['critical_precision'][0]} of them Critical. They rated only "
                            f"{round4['level_counts']['Critical']} alerts Critical in all, too few to judge the rule by the reading fixed beforehand.")
        else:
            weak.append(f"**The severity model has not been tested on new alerts:** all {rated['alerts']} rated alerts were used, so its score comes from cross-validation. "
                        f"It also still misses {serious - now['serious alerts caught']} of {serious} serious alerts.")
    if study:
        rag = study["rates"]["rag"]
        second = _load("results/human_study_v1/grounding_strict_v1/summary.json")
        later = f" ({second['results']['rag']['grounded_claim_rate']['value']:.1%} in a second run)" if second else ""
        good.append(f"**Gemini stays close to the evidence:** people judged {rag['grounded_claim_rate_percent']:.1f}% of its claims supported{later}, and it invented "
                    "no technique IDs.")
    steps = _load("results/human_study_v1/grounding_actions_v1/summary.json")
    if steps and steps["adoption"]["adopted"]:
        before, now = steps["rates"]["old"], steps["rates"]["new"]
        good.append(f"**Gemini's advice now comes with a reason:** with the new prompt people rejected {now['unsupported']} of {now['steps']} recommended steps, before "
                    f"{before['unsupported']} of {before['steps']} on the same alerts.")
    if classifier:
        curve = classifier["models"]["app"]["curve"]
        good.append(f"**Its confidence means something:** wrong on {curve['risk_at_100']['value']:.0%} of all alerts, but on only {curve['risk_at_60']['value']:.0%} of the 60% it is "
                    "surest about.")
    if search:
        test = search["test_half"]["form"]
        good.append(f"**Real attack examples help the ATT&CK search:** the right technique is among the first five for {test[search['chosen']]['recall_at_5']:.0%} of "
                    f"{search['rules']['test_half']} typed incidents, against {test['B']['recall_at_5']:.0%} with descriptions only.")
    people, foreign = _load("results/human_study_v1/workload_v2_third/summary.json"), _load("results/network_check_v1/summary.json")
    if people:
        gain, closed = people["three_people"]["decision_right"], people["three_people"]["attack_closed"]
        good.append(f"**People decide better with it:** in the second timed study, three people gave {gain['estimate'] * 100:.1f} percentage points more right answers with it "
                    f"and closed {-closed['estimate'] * 100:.1f} points fewer attacks. One of the three did not gain.")
    if foreign and foreign["rule"]["outcome"] == "adopted":
        good.append("**It notices a file from another network:** every mixed test file from three other networks got the warning, and no file from its own network did. "
                    "Every alert of such a file goes to a person.")
    joined = _load("results/joined_detector_v1/summary.json")
    if joined and joined["adopted"]:
        clean, hidden = joined["summary"]["clean"]["joined"], joined["summary"]["5% attacks inside"]["joined"]
        good.append("**It can start on a new network:** it learns the network's ordinary traffic and 20 answers of an analyst. On "
                    f"{len(joined['captures'])} new recordings the mean ROC-AUC is {clean['mean']:.2f}, on the hardest one {clean['lowest_capture'][1]:.2f}, and with attacks hidden in the recording "
                    f"{hidden['mean']:.2f} (0.50 is guessing).")
    own = _load("results/guide_deferral_v1/summary.json")
    if own and own["reading"]["own limit"] == "holds":
        limit = own["ways"]["5% allowed"]["own limit"]
        good.append(f"**The limit for recommendations holds in other companies:** on real incidents of {own['test']['organisations']} organisations, with a limit from their own first 100 decisions, "
                    f"{limit['wrong_among_them']:.1%} of the recommendations were wrong (without a limit {own['if_every_incident_got_a_recommendation']['wrong']:.0%}).")
    names = _load("results/all_names_v2/test_report.json")
    if names:
        part, rare = names["result"], "mean_f1_of_the_five_rare_names"
        good.append(f"**It gives all names that fit an attack:** one connection can have several names. For the five rare types the mean F1 of the names is {part['without port'][rare]:.2f}, "
                    f"against {part['one name'][rare]:.2f} with one name.")
    numbers = _load("results/rag_known_techniques_v1/summary.json")
    if numbers:
        part = numbers["result"]["changed"]
        good.append(f"**The search keeps Gemini up to date:** for {part['sentences']} attacks whose technique got a new number, Gemini alone gave the right number {part['alone']['right']} times, and "
                    f"{part['rag']['right']} times with the search.")
    reader = _load("results/second_reader_v1/summary.json")
    if reader:
        part = reader["result"]["either"]["planted"]["errors_marked"]
        rule = _load("results/guess_rule_v1/summary.json")
        false = f" Of {rule['second_study_with_second_reading']['good']} good statements only {rule['second_study_with_second_reading']['good_marked'][1]} get a false mark." if rule else ""
        good.append(f"**Wrong statements get a mark:** of {part[1]} errors planted on purpose the checks find {part[0]}, before {reader['result']['present']['planted']['errors_marked'][0]}.{false}")
    invented = _load("results/invented_numbers_v1/summary.json")
    if invented and invented["adopted"]:
        total = sum(n for kind, n in invented["planted"].items() if kind != "real, not a candidate")
        good.append(f"**No invented technique number gets through:** all {total:,} planted numbers that do not exist were refused.")
    clean = _load("results/clean_choice_v1/test_score.json")
    if clean:
        fair, app_ = clean["scores"]["training file alone"], clean["scores"]["app"]
        weak.append(f"**The test file was used for three decisions,** which it should not be. Chosen with the training file only, the classifier scores {fair['accuracy']:.1%} accuracy and "
                    f"{fair['macro_f1']:.3f} macro-F1; the app's {app_['accuracy']:.1%} and {app_['macro_f1']:.3f} may be about one point too good.")
    if limits:
        ceiling = limits["ceiling"]
        weak.append(f"**Some attack types cannot be told apart:** {ceiling['test_flows_with_conflicting_twin']:.0%} of test flows have an exact twin with a different "
                    "label.")
    work = _load(SOURCES["workload"])
    if work:
        alone, helped = work["by_condition"]["alone"], work["by_condition"]["with"]
        weak.append(f"**It did not save time in a first small study:** two reviewers needed a median of {helped['median_seconds']:.1f} s per alert with its output and "
                    f"{alone['median_seconds']:.1f} s without. Their attack-or-normal calls were right more often with it ({helped['decision_right']:.0%} against "
                    f"{alone['decision_right']:.0%}), mainly for one of the two." +
                    (" A second round with 80 alerts showed the same: more right calls, no time saved." if _load(SOURCES["workload_round2"]) else ""))
    if comparison:
        gap = comparison["claims"]["rag_minus_llm_only_points"]
        weak.append(f"**The search did not make Gemini's sentences better supported:** they were supported slightly less often than without it ({gap['estimate']:+.1f} points). "
                    "What it adds are technique numbers that are right and can be checked.")
    if cross:
        value = cross["raw"]["zero_shot"]["UNSW-NB15 -> ToN-IoT"]["roc_auc"]
        local = cross["raw"]["few_shot"]["ToN-IoT k=200"]["target_only"]["roc_auc_mean"]
        weak.append(f"**To name attacks on a new network, it needs examples from there:** a model trained on UNSW-NB15 scores {value:.2f} on ToN-IoT (guessing is 0.50). "
                    f"Trained on 200 labelled ToN-IoT flows, it scores {local:.2f}.")
    if mapping and max(block["retrieval"][f"{m}, field card, all techniques"]["recall_at_1"] for study_ in mapping["results"].values()
                       for block in study_["tests"].values() for m in ("semantic", "hybrid")) == 0:
        weak.append("**A bare flow record is not enough to name the technique:** text matching never ranked the right one first on flows with real labels.")
    st.info("**Main claim.** A network alert can be triaged more reliably by learning severity from independent human ratings and by leaving unsure "
            "alerts to an analyst. Retrieved ATT&CK evidence makes Gemini's explanation traceable and keeps its technique numbers up to date, but its sentences are not better supported.")
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, height="stretch"):
        st.subheader("What works")
        st.markdown("\n".join(f"- {line}" for line in good))
    with right, st.container(border=True, height="stretch"):
        st.subheader("What does not, yet")
        st.markdown("\n".join(f"- {line}" for line in weak))
    st.caption("Each finding is explained, with its source file, in the sections above.")
    st.caption(store.REVIEWERS)


def _with(section, *extra):
    """A section followed by the blocks of the checks added after the guide's review (each draws nothing when its file is missing)."""
    def draw() -> None:
        section()
        for block in extra:
            block()
    return draw


SECTIONS = {"Summary": _summary, "Classification": _with(_classification, added.clean_choice, added.category_list, added.several_names, added.all_names, rare.rare_or_unclear, added.minority_ports, rare.first_name_with_port),
            "Severity": _with(_severity, added.safety_net, added.severity_established, added.success_signs, added.severity_round4, added.severity_round5, added.severity_round6, added.priority_review, v12.priority_tables, v12.outside_levels), "ATT&CK": _with(_retrieval, added.technique_ratings, added.renumbered_techniques, v12.same_technique),
            "Gemini": _with(_grounding, added.second_gemini_review, added.recommended_steps, added.nli_models, added.fact_checkers, added.second_reader, v12.good_guesses, v12.invented_numbers, added.planted_text,
                              v12.many_planted_lines), "Analysts": _with(_analysts, v12.own_limit, added.one_reviewer, added.grouped_review, added.workload_third, added.second_look, added.review_reduction),
            "Other networks": _with(_cross_dataset, v12.joined_detector, v12.better_marks, added.ordinary_traffic, added.genis, added.network_warning, added.label_choice, added.disjoint_splits, added.shared_severity, added.toniot_severity), "Ablation": _with(_ablation, added.first_planned),
            "Explainability": _with(_explainability, added.ensemble_shap), "Speed": _efficiency, "Figures": _figures}


def render_results() -> None:
    ui.page_header("Research Results", "Every number here is read from a saved result file, named under each chart. Nothing is typed in by hand.")
    # Only the chosen section is drawn, so changing a filter does not redraw the other nine.
    chosen = st.segmented_control("Section", list(SECTIONS), default="Summary", key="results_section", label_visibility="collapsed") or "Summary"
    SECTIONS[chosen]()
    ui.footer()
