"""Frozen evaluation protocol -- fix this before any hyperparameter tuning.

Every controller (fixed-time, max-pressure, trained agent) is run through the
identical loop on the identical held-out route seeds. Results go to a CSV in
results/<run_id>/ on the Hub.

    python -m src.evaluate --config configs/ppo_sydney.json \
        --controllers fixed-time max-pressure rl-agent --model outputs/models/<run_id>/best.zip
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RunConfig, load_secrets, resolve_hf_repo
from . import baselines, hf_utils

# Held-out seeds. Training uses seed + rank*1000; these sit far away from that
# range so evaluation traffic is never traffic the agent trained on.
EVAL_SEED_OFFSETS = [900_001, 900_002, 900_003, 900_004, 900_005,
                     900_006, 900_007, 900_008, 900_009, 900_010]


def run_episode(cfg: RunConfig, controller, seed_offset: int) -> dict:
    from .env_factory import make_env

    env = make_env(cfg, use_gui=False, fixed_ts=controller.needs_fixed_ts,
                   seed_offset=seed_offset)
    waiting, stopped, speeds = [], [], []
    arrived = 0
    try:
        obs, _info = env.reset()
        done = False
        while not done:
            action = controller.act(obs, env)
            obs, _reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if "system_mean_waiting_time" in info:
                waiting.append(info["system_mean_waiting_time"])
            if "system_total_stopped" in info:
                stopped.append(info["system_total_stopped"])
            if "system_mean_speed" in info:
                speeds.append(info["system_mean_speed"])
            try:
                arrived += env.sumo.simulation.getArrivedNumber()
            except Exception:
                pass
    finally:
        env.close()

    return {
        "controller": controller.name,
        "seed_offset": seed_offset,
        "mean_waiting_time": float(np.mean(waiting)) if waiting else float("nan"),
        "mean_queue_length": float(np.mean(stopped)) if stopped else float("nan"),
        "mean_speed": float(np.mean(speeds)) if speeds else float("nan"),
        "throughput_vehicles": int(arrived),
    }


def evaluate(cfg: RunConfig, controller_names: list[str], model_path: str | None,
             n_episodes: int, work_dir: str | Path = "outputs",
             results_key: str | None = None) -> pd.DataFrame:
    """results_key names the results/<key>/ folder, defaulting to cfg.run_id.

    Override it when several evaluation jobs share one config but must not
    overwrite each other -- e.g. the model-independent baselines are measured
    once under their own key rather than re-run for every trained model.
    """
    load_secrets()
    model = None
    if "rl-agent" in controller_names:
        if not model_path:
            raise ValueError("--model is required when evaluating the rl-agent controller")
        from stable_baselines3 import DQN, PPO
        cls = DQN if cfg.algo.upper() == "DQN" else PPO
        model = cls.load(model_path, device="cpu")  # inference is trivial on CPU

    rows = []
    for name in controller_names:
        controller = baselines.build(name, model=model)
        for offset in EVAL_SEED_OFFSETS[:n_episodes]:
            row = run_episode(cfg, controller, offset)
            rows.append(row)
            print(f"[eval] {name} seed{offset}: "
                  f"wait={row['mean_waiting_time']:.2f}s "
                  f"queue={row['mean_queue_length']:.1f} "
                  f"throughput={row['throughput_vehicles']}", flush=True)

    df = pd.DataFrame(rows)
    df["run_id"] = cfg.run_id
    df["scenario"] = cfg.scenario

    key = results_key or cfg.run_id
    out_dir = Path(work_dir) / "results" / key
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "eval.csv"
    df.to_csv(csv_path, index=False)

    summary = df.groupby("controller")[
        ["mean_waiting_time", "mean_queue_length", "mean_speed", "throughput_vehicles"]
    ].agg(["mean", "std"])
    summary_path = out_dir / "summary.csv"
    summary.to_csv(summary_path)
    print("\n[eval] summary\n" + summary.to_string(), flush=True)

    if cfg.push_to_hf:
        try:
            repo_id = hf_utils.ensure_repo(resolve_hf_repo(cfg))
            hf_utils.upload_dir(repo_id, out_dir, f"results/{key}",
                                f"eval results for {key}")
        except Exception as exc:
            print(f"[eval] HF upload failed: {exc}", flush=True)

    return df


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate controllers on held-out traffic")
    p.add_argument("--config", required=True)
    p.add_argument("--controllers", nargs="+",
                   default=["fixed-time", "max-pressure", "rl-agent"])
    p.add_argument("--model", help="path to a trained SB3 .zip (for rl-agent)")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--no-hf", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    cfg = RunConfig.from_json(args.config)
    if args.no_hf:
        cfg.push_to_hf = False
    evaluate(cfg, args.controllers, args.model, args.episodes)
