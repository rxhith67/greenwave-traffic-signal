"""Pull every evaluation CSV off the Hub and build the Phase 4 comparison.

    python -m src.collect_results

Answers the question Phase 4 exists to answer: does the RL agent beat
fixed-time, and does it beat MaxPressure, across seeds?
"""
from __future__ import annotations

import os

import pandas as pd

from .config import load_secrets
from . import hf_utils

METRICS = ["mean_waiting_time", "mean_queue_length", "mean_speed", "throughput_vehicles"]
LOWER_IS_BETTER = {"mean_waiting_time", "mean_queue_length"}


def load_all(repo_id: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    files = [f for f in hf_utils.api().list_repo_files(repo_id)
             if f.startswith("results/") and f.endswith("eval.csv")]
    if not files:
        raise SystemExit("No results/*/eval.csv on the Hub yet -- run eval_all first.")

    frames = []
    for f in files:
        local = hf_hub_download(repo_id=repo_id, filename=f,
                                token=os.environ.get("HF_TOKEN"))
        df = pd.read_csv(local)
        df["source"] = f.split("/")[1]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def label(row) -> str:
    """Baselines are one row each; RL rows are identified by their run_id."""
    if row["controller"] != "rl-agent":
        return row["controller"]
    run_id = str(row.get("run_id", ""))
    return run_id.split("-")[0] + "-" + run_id.split("seed")[-1][:1] if "seed" in run_id else "rl-agent"


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Add the label (per-seed) and group (pooled across seeds) columns.

    Shared by the CLI report and the dashboard so both always agree; the two
    drifting apart is exactly how a demo ends up contradicting the report.
    """
    df = df.copy()
    df["label"] = df.apply(label, axis=1)
    df["group"] = df["label"].str.replace(r"-\d$", "", regex=True)
    return df


def scenarios(df: pd.DataFrame) -> list[str]:
    return sorted(df["scenario"].dropna().unique())


def deltas_vs_fixed_time(df: pd.DataFrame) -> pd.DataFrame:
    """Percent change vs fixed-time per group, with a 'better?' flag per metric."""
    means = df.groupby("group")[METRICS].mean()
    if "fixed-time" not in means.index:
        return pd.DataFrame()
    base = means.loc["fixed-time"]
    rows = {}
    for group in means.index:
        if group == "fixed-time":
            continue
        rows[group] = {m: (means.loc[group, m] - base[m]) / base[m] * 100 for m in METRICS}
    return pd.DataFrame(rows).T.round(1)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Pool evaluation results from the Hub")
    p.add_argument("--scenario", default="sydney-peak",
                   help="which scenario's results to report "
                        "(sydney-peak = Phase 4, sydney-random = Phase 5 robustness)")
    args = p.parse_args()

    load_secrets()
    repo_id = os.environ.get("GREENWAVE_HF_REPO")
    if not repo_id:
        raise SystemExit("Set GREENWAVE_HF_REPO in .env")

    df = load_all(repo_id)
    # Scenario must partition the table: a baseline measured on peak traffic is
    # not a valid comparator for an agent measured on random-turn-ratio traffic.
    available = scenarios(df)
    df = annotate(df[df["scenario"] == args.scenario])
    if df.empty:
        raise SystemExit(f"No results for scenario '{args.scenario}'. "
                         f"Available: {available}")
    print(f"scenario: {args.scenario}")

    per_run = df.groupby("label")[METRICS].agg(["mean", "std"]).round(3)
    print("\n=== Per-controller / per-seed (10 held-out episodes each) ===")
    print(per_run.to_string())

    # Algorithm-level: pool an algorithm's seeds so "across 3 seeds" is one number.
    pooled = df.groupby("group")[METRICS].agg(["mean", "std"]).round(3)
    print("\n=== Pooled across seeds ===")
    print(pooled.to_string())

    means = df.groupby("group")[METRICS].mean()
    if "fixed-time" not in means.index:
        print("\n(no fixed-time baseline present -- cannot compute deltas)")
        return

    print("\n=== Change vs fixed-time (negative = better for wait/queue) ===")
    base = means.loc["fixed-time"]
    for group in means.index:
        if group == "fixed-time":
            continue
        parts = []
        for m in METRICS:
            delta = (means.loc[group, m] - base[m]) / base[m] * 100
            better = (delta < 0) if m in LOWER_IS_BETTER else (delta > 0)
            parts.append(f"{m}={delta:+.1f}% {'✓' if better else '✗'}")
        print(f"  {group:16s} " + "  ".join(parts))

    print("\n=== Phase 4 exit criterion ===")
    mp = means.loc["max-pressure", "mean_waiting_time"] if "max-pressure" in means.index else None
    for group in means.index:
        if group in ("fixed-time", "max-pressure"):
            continue
        w = means.loc[group, "mean_waiting_time"]
        beats_fixed = w < base["mean_waiting_time"]
        line = f"  {group:16s} beats fixed-time: {'YES' if beats_fixed else 'NO'}"
        if mp is not None:
            line += f" | beats max-pressure: {'YES' if w < mp else 'NO'}"
        print(line)


if __name__ == "__main__":
    main()
