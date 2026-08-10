"""Streamlit results panel.

Reads every evaluation CSV straight from the Hugging Face Hub, so the
dashboard needs no Modal access and no local training artifacts -- only a
read token.

    streamlit run dashboard/app.py

The comparison logic (labelling, pooling, deltas) is imported from
src.collect_results rather than reimplemented: the dashboard and the written
report must never be able to disagree about what the numbers say.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_secrets  # noqa: E402
from src import collect_results as cr  # noqa: E402

st.set_page_config(page_title="GreenWave", page_icon="🚦", layout="wide")
load_secrets()

st.title("🚦 GreenWave — adaptive signal control")
st.caption("RL traffic signal control on a real Sydney intersection "
           "(George St / Broadway, Ultimo). All results load live from the "
           "Hugging Face artifact repo.")

repo_id = st.sidebar.text_input("Hugging Face repo",
                                os.environ.get("GREENWAVE_HF_REPO", ""))
if not repo_id:
    st.info("Set GREENWAVE_HF_REPO in .env, or type a repo id in the sidebar.")
    st.stop()

METRIC_LABELS = {
    "mean_waiting_time": ("Mean waiting time (s)", "lower"),
    "mean_queue_length": ("Mean queue length (veh)", "lower"),
    "mean_speed": ("Mean speed (m/s)", "higher"),
    "throughput_vehicles": ("Throughput (veh arrived)", "higher"),
}

SCENARIO_BLURB = {
    "sydney-peak": "Peak demand — the distribution the agents were trained on.",
    "sydney-random": "Randomised turning ratios the agents never saw in "
                     "training. This is the generalisation test.",
}


@st.cache_data(ttl=120, show_spinner="Loading results from the Hub…")
def load(repo: str) -> pd.DataFrame:
    return cr.load_all(repo)


try:
    raw = load(repo_id)
except Exception as exc:
    st.error(f"Could not read {repo_id}: {exc}")
    st.stop()

available = cr.scenarios(raw)
if not available:
    st.warning("No evaluation results on the Hub yet. "
               "Run `modal run modal_app.py::eval_all` first.")
    st.stop()

scenario = st.sidebar.selectbox("Scenario", available,
                                index=available.index("sydney-peak")
                                if "sydney-peak" in available else 0)
st.sidebar.caption(SCENARIO_BLURB.get(scenario, ""))

df = cr.annotate(raw[raw["scenario"] == scenario])
episodes = int(df.groupby("label").size().min())
st.caption(f"**{scenario}** — {SCENARIO_BLURB.get(scenario, '')} "
           f"({episodes} held-out episodes per controller)")

pooled = df.groupby("group")[cr.METRICS].mean()

st.subheader("Headline — pooled across seeds, vs fixed-time")
if "fixed-time" not in pooled.index:
    st.warning("No fixed-time baseline for this scenario yet.")
else:
    base = pooled.loc["fixed-time"]
    agents = [g for g in pooled.index if g not in ("fixed-time", "max-pressure")]
    for agent in agents:
        st.markdown(f"**{agent.upper()}**")
        cols = st.columns(len(METRIC_LABELS))
        for col, (metric, (nice, better)) in zip(cols, METRIC_LABELS.items()):
            value = pooled.loc[agent, metric]
            delta = (value - base[metric]) / base[metric] * 100
            col.metric(nice, f"{value:.3f}", f"{delta:+.1f}% vs fixed-time",
                       delta_color="inverse" if better == "lower" else "normal")

st.subheader("Per-seed breakdown")
st.caption("Seed spread matters: a pooled win carried by one or two seeds is "
           "a weaker claim than a consistent one.")
per_seed = df.groupby("label")[cr.METRICS].agg(["mean", "std"]).round(3)
st.dataframe(per_seed, width="stretch")

st.subheader("Mean waiting time by controller")
chart_metric = st.selectbox("Metric", list(METRIC_LABELS),
                            format_func=lambda m: METRIC_LABELS[m][0])
st.bar_chart(df.groupby("label")[chart_metric].mean())

st.subheader("Distribution across held-out episodes")
st.caption("Each held-out route seed, every controller — shows whether a win "
           "is consistent or driven by a few easy episodes.")
pivot = df.pivot_table(index="seed_offset", columns="label",
                       values=chart_metric, aggfunc="mean")
st.line_chart(pivot)

with st.expander("Raw evaluation rows"):
    st.dataframe(df, width="stretch")

st.caption(f"Artifacts: https://huggingface.co/{repo_id}")
