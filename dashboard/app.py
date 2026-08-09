"""Streamlit results panel.

Reads evaluation CSVs straight from the Hugging Face Hub, so the dashboard
needs no Modal access and no local training artifacts -- only a read token.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_secrets  # noqa: E402
from src import hf_utils  # noqa: E402

st.set_page_config(page_title="GreenWave", page_icon="🚦", layout="wide")
load_secrets()

st.title("🚦 GreenWave — adaptive signal control")
st.caption("RL traffic signal control on a real Sydney intersection. "
           "All results load live from the Hugging Face artifact repo.")

repo_id = st.sidebar.text_input("Hugging Face repo",
                                os.environ.get("GREENWAVE_HF_REPO", ""))
if not repo_id:
    st.info("Set GREENWAVE_HF_REPO in .env, or type a repo id in the sidebar.")
    st.stop()


@st.cache_data(ttl=120)
def list_runs(repo: str) -> list[str]:
    files = hf_utils.api().list_repo_files(repo)
    return sorted({f.split("/")[1] for f in files
                   if f.startswith("results/") and f.count("/") >= 2})


@st.cache_data(ttl=120)
def load_eval(repo: str, run_id: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=repo, filename=f"results/{run_id}/eval.csv",
                           token=os.environ.get("HF_TOKEN"))
    return pd.read_csv(path)


try:
    runs = list_runs(repo_id)
except Exception as exc:
    st.error(f"Could not read {repo_id}: {exc}")
    st.stop()

if not runs:
    st.warning("No evaluation results on the Hub yet. Run `python -m src.evaluate` first.")
    st.stop()

run_id = st.sidebar.selectbox("Run", runs, index=len(runs) - 1)
df = load_eval(repo_id, run_id)

METRICS = {
    "mean_waiting_time": ("Mean waiting time (s)", "lower"),
    "mean_queue_length": ("Mean queue length (vehicles)", "lower"),
    "mean_speed": ("Mean speed (m/s)", "higher"),
    "throughput_vehicles": ("Throughput (vehicles arrived)", "higher"),
}

summary = df.groupby("controller")[list(METRICS)].agg(["mean", "std"])

st.subheader("Headline: RL vs baselines")
cols = st.columns(len(METRICS))
for col, (metric, (label, better)) in zip(cols, METRICS.items()):
    means = df.groupby("controller")[metric].mean()
    if "rl-agent" not in means or "fixed-time" not in means:
        col.metric(label, "—")
        continue
    rl, fixed = means["rl-agent"], means["fixed-time"]
    delta_pct = (rl - fixed) / fixed * 100 if fixed else 0.0
    col.metric(label, f"{rl:.2f}", f"{delta_pct:+.1f}% vs fixed-time",
               delta_color="inverse" if better == "lower" else "normal")

st.subheader("Per-controller summary")
st.dataframe(summary, width="stretch")

st.subheader("Distribution across held-out episodes")
metric = st.selectbox("Metric", list(METRICS), format_func=lambda m: METRICS[m][0])
st.bar_chart(df.pivot(index="seed_offset", columns="controller", values=metric))

with st.expander("Raw evaluation rows"):
    st.dataframe(df, width="stretch")

st.caption(f"Run `{run_id}` · artifacts: https://huggingface.co/{repo_id}")
