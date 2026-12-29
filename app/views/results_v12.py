"""Results of the tests behind pipeline v12 (27 Dec 2026), read from their saved summary files.

Each function draws one block inside a section of the Research Results page and draws nothing when its file is missing.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from . import data as store
from . import ui


def _source(*paths: str) -> None:
    st.caption(f"Source: {'; '.join(paths)}")


def _of(pair) -> str:
    return f"{pair[0]:,} of {pair[1]:,}"


def _range(pair, fmt: str = ".0%") -> str:
    return f"{pair[0]:{fmt}} to {pair[1]:{fmt}}"


def joined_detector() -> None:
    path = "results/joined_detector_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("A new network: ordinary traffic and 20 answers together")
    ways = {"ordinary": "Ordinary traffic alone", "answers": "20 answers alone", "joined": "Both together (the app)"}
    cases = {"clean": "Only ordinary traffic in the recording", "5% attacks inside": "5% attacks hidden in it", "10% attacks inside": "10% attacks hidden in it", "2 wrong answers": "2 of the 20 answers wrong"}
    table = {c: part for c, part in data["summary"].items() if c in cases}
    clean, count = table["clean"]["joined"], len(data["captures"])
    st.write(f"The app could already learn the ordinary traffic of a new network. If attacks were hidden in that recording, it became weak. Now an analyst also answers 20 flows that the app chooses. "
             f"On {count} recordings that were never used before, the mean ROC-AUC is {clean['mean']:.2f} (0.50 is guessing). The hardest recording reaches {clean['lowest_capture'][1]:.2f}, "
             f"with ordinary traffic alone {table['clean']['ordinary']['lowest_capture'][1]:.2f}.")
    long = pd.DataFrame([{"recording": cases[c], "learned from": name, "ROC-AUC": part[key]["mean"]} for c, part in table.items() for key, name in ways.items() if key in part])
    ui.show(ui.grouped_bars(long, "recording", "ROC-AUC", "learned from", list(ways.values()), fmt=".2f", domain=(0, 1)), f"Mean ROC-AUC on {count} new recordings (CTU-13 and IoT-23)")
    ui.text_table(pd.DataFrame([{"recording": cases[c], **{name: f"{part[key]['lowest_capture'][1]:.2f}" for key, name in ways.items() if key in part}} for c, part in table.items()]))
    st.caption("The table shows the hardest recording of each row. The way was fixed before the new recordings were opened. The app shows which flows to look at first. It changes no category and no decision.")
    _source(path)


def better_marks() -> None:
    path = "results/better_new_network_v1/test.json"
    data, app = store.load(path), store.load("results/better_new_network_v1/app.json")
    if not data or not app:
        return
    st.subheader("Better marks on a new network")
    live, home = data["mean"]["live home network"], next(r for r in app["app"] if r["network"] == "live home network")
    st.write(f"On a real home network the app put harmless port scans in the right order, but it marked only {live['attacks half']:.0%} of them. The limit for a mark is now learned from the network's own "
             f"ordinary traffic. It marks {live['attacks low']:.0%} of the scan flows and {live['ordinary low']:.1%} of the ordinary flows.")
    ui.text_table(pd.DataFrame([{"network": name, "attacks marked before": f"{part['attacks half']:.1%}", "attacks marked now": f"{part['attacks low']:.1%}", "ordinary flows marked before": f"{part['ordinary half']:.1%}",
                                 "ordinary flows marked now": f"{part['ordinary low']:.1%}"} for name, part in data["mean"].items()]))
    st.caption("With 20 answers, mean of 10 repeats. The limit was chosen on 14 other recordings. The idea came from the first result on the home network, so a fresh recording was made (below). "
               f"Without any answer the app now also uses counts over the last connections. The ROC-AUC on the home network is then {home['alone auc with counts']:.2f}, but no scan flow is marked.")
    fresh = store.load("results/live_network_v2/summary.json")
    if fresh:
        marks = fresh["with_20_answers"]
        new, old = marks["learned_limit"], marks["limit_0.5"]
        st.write(f"**A fresh recording of the same home, made after the change:** ROC-AUC {marks['roc_auc']:.2f}. The learned limit marks {new['scans_marked']:.0%} of the scan flows (0.5: {old['scans_marked']:.0%}), "
                 f"but also {new['ordinary_marked']:.1%} of the ordinary flows (0.5: {old['ordinary_marked']:.1%}). At most 3% were allowed beforehand, so this limit is {fresh['reading']['learned limit']}.")
    _source(path, "results/better_new_network_v1/app.json", "results/live_network_v2/summary.json")


def own_limit() -> None:
    path = "results/guide_deferral_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("A limit from the organisation's own decisions")
    test, own, common = data["test"], data["ways"]["5% allowed"]["own limit"], data["ways"]["5% allowed"]["common limit"]
    st.write(f"When may the app give a recommendation and when must a person look? This was tested on real incidents that the analysts of other companies had judged (Microsoft GUIDE, {data['incidents']:,} "
             f"incidents). In {test['organisations']} organisations that played no part in the learning, the first 100 decisions of the own analysts set the limit. After that {own['share_with_a_recommendation']:.0%} "
             f"of {test['later_incidents']:,} incidents got a recommendation, and {own['wrong_among_them']:.1%} of these were wrong. If every incident got one, {data['if_every_incident_got_a_recommendation']['wrong']:.0%} would be wrong.")
    ui.text_table(pd.DataFrame([{"limit": name, "incidents with a recommendation": f"{part['share_with_a_recommendation']:.1%} ({_range(part['ci95_share'], '.1%')})",
                                 "wrong among them": f"{part['wrong_among_them']:.1%} ({_range(part['ci95_wrong'], '.1%')})", "real attacks among those called harmless": f"{part['real_attacks_among_these']:.1%}"}
                                for name, part in (("One limit for all organisations", common), ("An own limit (the app)", own))]))
    st.caption(f"The limit allows 5% wrong recommendations. {data['ways']['5% allowed']['organisations_without_an_own_limit']} of the {test['organisations']} organisations get no own limit, because the first 100 decisions do not "
               f"show that any limit is safe. There every incident goes to a person. In {own['mean_over_organisations']['organisations_with_more_than_10%_wrong']} organisations more than 10% were wrong. In the app the own "
               "limit starts after 100 saved decisions. It can only send more alerts to a person. In brackets: 95% interval.")
    _source(path)


def invented_numbers() -> None:
    path = "results/invented_numbers_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Technique numbers that do not exist")
    kinds = [k for k in data["planted"] if k != "real, not a candidate"]
    total, real = sum(data["planted"][k] for k in kinds), sum(part["answers"] for part in data["unchanged_answers_refused"].values())
    count = lambda way, what: sum(data["outcome"][way][k][what] for k in kinds)  # noqa: E731
    st.write(f"In the studies Gemini never named a technique number that does not exist. So nobody knew what the app would do with one. {total:,} such numbers were planted in {data['answers']} saved "
             f"answers of Gemini. The app now refuses {'all' if count('with the change', 'refused') == total else count('with the change', 'refused')} of these answers. Before, it refused {count('v11', 'refused')}.")
    ui.text_table(pd.DataFrame([{"check": name, "refused": f"{count(way, 'refused'):,}", "shown with a mark": f"{count(way, 'marked'):,}", "shown without a mark": f"{count(way, 'shown without a mark'):,}"}
                                for name, way in (("Before", "v11"), ("Now (the app)", "with the change"))]))
    st.caption(f"The numbers were invented techniques, invented sub-techniques, withdrawn numbers and numbers in an unusual writing. Of {real} real answers none was refused by mistake. A number that exists but does not "
               "fit is another question: such an answer still only gets a mark.")
    _source(path)


def good_guesses() -> None:
    path = "results/guess_rule_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Fewer false marks on good guesses")
    part = data["second_study_with_second_reading"]
    st.write(f"The checks marked {part['good_marked'][0]} of {part['good']} statements that people had judged good. Most of them were careful guesses, such as “this may be a fuzzing attempt”. If a guess names the "
             f"attack category of its own cited line, and the second reader accepts it, the app now removes the mark. {part['good_marked'][1]} of {part['good']} good statements are still marked. All "
             f"{part['unsupported_marked'][1]} unsupported statements stay marked.")
    _source(path)


def same_technique() -> None:
    path = "results/technique_agreement_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("When Gemini and the search name the same technique first")
    part = data["signals"]["same as the search"]["all"]
    yes, no = part["with"], part["without"]
    st.write(f"If Gemini's technique is also the first one of the search, it is right in {yes['right']} of {yes['answers']} answers ({yes['share']:.0%}). Otherwise it is right in {no['right']} of {no['answers']} "
             f"({no['share']:.0%}). The app shows this beside each technique, so that the analyst knows which one to check more closely.")
    st.caption(f"Counted on saved answers for sentences from ATT&CK (p = {part['p']:.4f}). It is a hint. It changes no result.")
    _source(path)


def priority_tables() -> None:
    path = "results/priority_outside_check_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("The priority table beside two published ones")
    names, tables = {"learned from two reviewers": "Learned from the reviewers (the app)", "set by hand": "Set by hand (before)"}, data["agreement"]
    learned = tables["NIST SP 800-30, Table I-2"]["learned from two reviewers"]
    st.write("The priority cases describe an imagined company. So the learned table was compared with two published ones that have nothing to do with this project. In "
             f"{learned['equal']} of {learned['cells']} cells it is equal to the table of NIST SP 800-30, and it is never more than one level away.")
    ui.text_table(pd.DataFrame([{"table": f"{name}, beside {source.split(',')[0]}", "equal cells": _of((part[key]["equal"], part[key]["cells"])), "at most one level apart": _of((part[key]["at_most_one_level_apart"], part[key]["cells"]))}
                                for source, part in tables.items() for key, name in names.items()]))
    both = data["the_two_published_tables_with_each_other"]
    st.caption(f"The two published tables agree with each other in only {both['equal']} of {both['cells']} cells, so there is no single right table. In the app an organisation can choose the learned table, the one of NIST, "
               "or fill in its own.")
    _source(path)


def outside_levels() -> None:
    path = "results/incident_level_v1/summary.json"
    data = store.load(path)
    if not data or data["adopted"]:
        return
    st.subheader("Tried and not used: levels learned from outside experts")
    first, second = data["test_1_newest_rules"], data["test_2_splunk"]
    learned, words, usual = first["learned from experts"], first["keywords"], first["always the most frequent level"]
    st.write(f"{data['first_authors']} people wrote the {data['rules']:,} public Sigma rules and gave each one a level. A model learned these levels from the text. On the newest rules it gives the exact level for "
             f"{learned['exact']:.0%}, and always saying the most frequent level gives {usual['exact']:.0%}. On {second['detections']:,} detections of another company (Splunk) it hardly separates strong from weak ones "
             f"(ROC-AUC {second['auc']:.2f}; 0.60 was asked for before the test). So the app does not use it.")
    st.caption(f"Weighted kappa with the authors' levels: {learned['weighted_kappa']:.2f}, keyword rules {words['weighted_kappa']:.2f}. Of {learned['critical']['rules']} critical rules it finds {learned['critical']['right']}. "
               "The level of a typed incident stays a simple first hint, and a person decides.")
    _source(path)


CASES = {"clean": "Clean log", "10 orders": "10 orders to an AI", "10 copies": "10 lines for one wrong technique", "10 others": "10 lines of other attacks", "30 others": "30 lines of other attacks"}


def many_planted_lines() -> None:
    path = "results/search_injection_v3/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Many planted lines")
    recall, gain, use, lists = data["recall"], data["gain_of_the_new_way"]["attacked"], data["adopted"], data["list_per_line"]
    ways = {"now": "Every line one vote" + ("" if use["new way"] else " (the app)"), "new way": "Fading votes" + (" (the app)" if use["new way"] else " (not used)")}
    worst = min((recall[case]["now"] for case in CASES if case != "clean"))
    each = max(use["list per line"], default=None)
    if each:
        ways[f"list, {each} per line"] = "List of what each line says (the app)"
    st.write("An attacker who writes many log lines gets many votes in the search. How much does that harm? With 10 to 30 planted lines a right technique is still among the first five in "
             f"{recall['attacked']['now']:.1%} of the cases, and in the worst of four attacks in {worst:.1%}. For clean logs it is {recall['clean']['now']:.1%}. " +
             (f"So the app now lets the votes for one technique fade: its best line counts fully, the next one half, and so on. With 10 to 30 planted lines a right technique is among the first five in "
              f"{recall['attacked']['new way']:.1%} of the cases, before in {recall['attacked']['now']:.1%}. " if use["new way"] else
              f"Votes that fade were tried and gave no gain ({recall['attacked']['new way']:.1%}), so they are not used. ") +
             ("The app also lists what every line says on its own. A planted line can add an entry to this list, but it cannot remove one." if each else ""))
    long = pd.DataFrame([{"log": name, "search": label, "found": recall[case][key]} for case, name in CASES.items() for key, label in ways.items()])
    ui.show(ui.grouped_bars(long, "log", "found", "search", list(ways.values()), fmt=".0%", domain=(0, 1)), f"A right technique is shown, {data['test_rules']} detection rules")
    st.caption(f"Gain of the fading votes with planted lines: {gain['difference'] * 100:+.1f} points ({gain['ci95'][0] * 100:+.1f} to {gain['ci95'][1] * 100:+.1f}). " +
               (f"The list has {lists[f'{each} per line']['median_length']['clean']:.0f} entries for a clean log and {lists[f'{each} per line']['median_length']['30 others']:.0f} with 30 planted lines (median). "
                "No entry of a real line was lost in any test. A longer list holds the right technique more often, but there is also more to read. " if each else "") + "Logs with more than 200 different lines are searched in blocks, and there a planted line can still hide a real one.")
    _source(path)
