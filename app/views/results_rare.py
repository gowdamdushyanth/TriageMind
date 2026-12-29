"""Why some attack types are missed, and a try that was not adopted (28 Dec 2026), read from their saved summary files."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from . import data as store
from . import ui

DATASETS = {"unsw": "UNSW-NB15", "ton": "ToN-IoT", "genis": "GeNIS"}


def rare_or_unclear() -> None:
    path = "results/rare_or_unclear_v1/summary.json"
    data = store.load(path)
    if not data:
        return
    st.subheader("Rare attacks: is the small number the problem, or the unclear name?")
    mean, link = data["mean_recall_when_rare"], data["overlap_and_recall"]["purity"]
    table = pd.DataFrame([{"dataset": DATASETS[d], "attack type": name, "similar flows with the same name": v["purity"], "found when rare": v["recall"], "exact twins under another name": v["twins"]}
                          for d, types in data["types"].items() for name, v in types.items()])
    st.write(f"Each of {len(table)} attack types in three datasets was made rare in turn: it was cut to 1% of the training data. Rare types with clear records are still found: "
             f"{mean['genis']:.1%} on GeNIS and {mean['ton']:.1%} on ToN-IoT, but only {mean['unsw']:.1%} on UNSW-NB15. There, many flows look like flows with another name. "
             f"The more similar flows have the same name, the better a rare type is found (rank correlation {link['spearman']:.2f}, 95% interval {link['ci95'][0]:.2f} to {link['ci95'][1]:.2f}).")
    x, y, kind = (alt.X("similar flows with the same name:Q", axis=alt.Axis(format=".0%", tickCount=5), scale=alt.Scale(domain=[0, 1])), alt.Y("found when rare:Q", axis=alt.Axis(format=".0%", tickCount=5), scale=alt.Scale(domain=[0, 1])),
                  alt.Color("dataset:N", scale=alt.Scale(domain=list(DATASETS.values()), range=list(ui.SERIES[:3])), legend=alt.Legend(orient="top", title=None)))
    points = alt.Chart(table).mark_point(size=90, filled=True, opacity=0.85).encode(
        x=x, y=y, color=kind, shape=alt.Shape("dataset:N", sort=list(DATASETS.values()), legend=None),
        tooltip=["dataset", "attack type", alt.Tooltip("similar flows with the same name:Q", format=".0%"), alt.Tooltip("found when rare:Q", format=".0%")]).properties(height=300)
    ui.show(points, "One mark for each attack type")
    ui.table(table, digits=2)
    st.caption("What this means: more examples of Analysis, Backdoor or DoS would hardly help, because the same record carries several names. That is why the app shows every name that fits. "
               "Limits: three laboratories, and part of the link comes from the difference between the datasets. Worms does not fit the picture: few similar flows share its name, but it is found often.")
    st.caption(f"Source: {path}")


def first_name_with_port() -> None:
    path = "results/first_name_with_port_v1/choice.json"
    data = store.load(path)
    if not data or data["adopted"]:
        return
    st.subheader("Tried and not used: the port for the first name")
    gain, folds = data["differences"]["port minus app"], data["training_folds"]
    worms = folds["port"]["f1"]["Worms"] - folds["app"]["f1"]["Worms"]
    st.write(f"With the destination port the macro-F1 on the training file rises by {gain['value']:.3f} ({gain['ci95'][0]:.3f} to {gain['ci95'][1]:.3f}), and Shellcode gains most. But Worms loses "
             f"{-worms:.3f}. The rule fixed beforehand allowed no type to lose more than 0.010, so the first name stays as it is. The list of all names already uses the port.")
    st.caption(f"Source: {path}")
