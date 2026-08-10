"""Replay a controller in sumo-gui for the before/after demo, and dump the
per-step trace behind it.

    # side-by-side demo: run these in two terminals on the same route seed
    python -m src.replay --config configs/ppo_sydney.json --controller fixed-time --gui
    python -m src.replay --config configs/ppo_sydney.json --controller rl-agent \
        --model outputs/models/ppo-sydney-peak-seed0-2026-08-09/best.zip --gui

    # headless: just produce the trace CSV used for the report figure
    python -m src.replay --config configs/ppo_sydney.json --controller fixed-time

Both controllers are pinned to the SAME route seed, so the two windows are
showing identical traffic and any difference is the controller's doing --
that is the whole point of the demo, and it is easy to get wrong by letting
each run randomise separately.

`--model` accepts a local path or `hf:<run_id>` to pull best.zip off the Hub.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from .config import RunConfig, load_secrets, resolve_hf_repo
from . import baselines

# Same seed the demo always uses, so "before" and "after" are comparable and
# reruns are reproducible. Deliberately one of the held-out eval seeds.
DEMO_SEED_OFFSET = 900_001


def resolve_model(spec: str, cfg: RunConfig) -> str:
    if not spec.startswith("hf:"):
        return spec
    from huggingface_hub import hf_hub_download
    run_id = spec[3:]
    load_secrets()
    return hf_hub_download(
        repo_id=resolve_hf_repo(cfg),
        filename=f"models/{run_id}/best.zip",
        local_dir="outputs/hf_models",
        token=os.environ.get("HF_TOKEN"),
    )


def replay(cfg: RunConfig, controller_name: str, model_path: str | None,
           use_gui: bool, seed_offset: int, out_dir: str | Path,
           gui_delay_ms: int = 60, step_pause_s: float = 0.0,
           side: str | None = None, screen: str = "1536x864",
           traffic_scale: float = 1.0) -> pd.DataFrame:
    import time

    from .env_factory import (make_env, resolve_path, tls_junction_xy,
                              write_gui_settings)

    model = None
    if controller_name == "rl-agent":
        if not model_path:
            raise SystemExit("--model is required for the rl-agent controller")
        from stable_baselines3 import DQN, PPO
        cls = DQN if cfg.algo.upper() == "DQN" else PPO
        model = cls.load(resolve_model(model_path, cfg), device="cpu")

    controller = baselines.build(controller_name, model=model)

    win_pos = win_size = settings_file = None
    if use_gui:
        sw, sh = (int(v) for v in screen.lower().split("x"))
        win_w, win_h = sw // 2, sh - 90
        if side == "left":
            win_pos, win_size = "0,0", f"{win_w},{win_h}"
        elif side == "right":
            win_pos, win_size = f"{win_w},0", f"{win_w},{win_h}"
        settings_file = write_gui_settings(
            Path(out_dir) / f"gui_{controller.name}.xml",
            tls_junction_xy(resolve_path(cfg.net_file, "net")),
        )

    env = make_env(cfg, use_gui=use_gui, fixed_ts=controller.needs_fixed_ts,
                   seed_offset=seed_offset,
                   gui_delay_ms=gui_delay_ms if use_gui else None,
                   gui_window_pos=win_pos, gui_window_size=win_size,
                   gui_settings_file=settings_file,
                   traffic_scale=traffic_scale)

    if use_gui and side:
        print(f"[replay] {controller.name} -> {side.upper()} half of the screen",
              flush=True)

    rows = []
    try:
        obs, _ = env.reset()
        done = False
        step = 0
        while not done:
            action = controller.act(obs, env)
            obs, _reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            # TraCI, not sumo-gui, owns the clock here: every env.step drives
            # the simulation forward immediately, so --delay alone can still
            # race. Throttling the agent loop is what actually makes the
            # window watchable.
            if step_pause_s:
                time.sleep(step_pause_s)
            rows.append({
                "step": step,
                "sim_time": step * cfg.delta_time,
                "controller": controller.name,
                "mean_waiting_time": info.get("system_mean_waiting_time"),
                "total_stopped": info.get("system_total_stopped"),
                "mean_speed": info.get("system_mean_speed"),
            })
            step += 1
    finally:
        env.close()

    df = pd.DataFrame(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"trace_{controller.name}_{cfg.scenario}.csv"
    df.to_csv(path, index=False)

    print(f"\n[replay] {controller.name} on {cfg.scenario} (seed offset {seed_offset})")
    print(f"  mean waiting time : {df['mean_waiting_time'].mean():.3f} s")
    print(f"  mean queue        : {df['total_stopped'].mean():.2f} vehicles")
    print(f"  mean speed        : {df['mean_speed'].mean():.3f} m/s")
    print(f"  trace -> {path}")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Replay a controller (optionally in sumo-gui)")
    p.add_argument("--config", required=True)
    p.add_argument("--controller", default="fixed-time",
                   choices=["fixed-time", "max-pressure", "rl-agent"])
    p.add_argument("--model", help="local .zip path, or hf:<run_id>")
    p.add_argument("--gui", action="store_true", help="open sumo-gui (the demo)")
    p.add_argument("--seconds", type=int, help="override episode length for a shorter clip")
    p.add_argument("--seed-offset", type=int, default=DEMO_SEED_OFFSET)
    p.add_argument("--out-dir", default="outputs/replay")
    p.add_argument("--gui-delay", type=int, default=60,
                   help="sumo-gui per-step delay in ms (GUI only)")
    p.add_argument("--pause", type=float, default=0.12,
                   help="seconds to pause per agent decision so the GUI is "
                        "watchable; 0 runs flat out (GUI only)")
    p.add_argument("--side", choices=["left", "right"],
                   help="pin the window to one half of the screen, so a "
                        "side-by-side demo is self-labelling")
    p.add_argument("--screen", default="1536x864", help="screen size, WxH")
    p.add_argument("--traffic-scale", type=float, default=1.0,
                   help="multiply traffic demand. >1 makes queues form so the "
                        "before/after gap is visible on screen. Presentation "
                        "aid only -- reported results use scale 1.")
    args = p.parse_args()

    cfg = RunConfig.from_json(args.config)
    if args.seconds:
        cfg.num_seconds = args.seconds
    replay(cfg, args.controller, args.model, args.gui, args.seed_offset,
           args.out_dir, gui_delay_ms=args.gui_delay,
           step_pause_s=args.pause if args.gui else 0.0,
           side=args.side, screen=args.screen,
           traffic_scale=args.traffic_scale)


if __name__ == "__main__":
    main()
