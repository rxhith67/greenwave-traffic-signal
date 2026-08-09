"""Training entrypoint. Deliberately knows nothing about Modal.

    python -m src.train --config configs/dqn_smoke.json
    python -m src.train --config configs/ppo_sydney.json --total-timesteps 500000

modal_app.py is a thin wrapper that calls run_training() inside a container.
The same function runs on a laptop or in Colab if Modal is ever unavailable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import RunConfig, load_secrets, resolve_hf_repo
from . import hf_utils


def _build_model(cfg: RunConfig, vec_env, tb_log: str, resume_from: Path | None):
    from stable_baselines3 import DQN, PPO

    policy_kwargs = {"net_arch": list(cfg.net_arch)}
    algo = cfg.algo.upper()

    if algo == "DQN":
        cls, kwargs = DQN, dict(
            learning_rate=cfg.learning_rate,
            buffer_size=cfg.buffer_size,
            learning_starts=cfg.learning_starts,
            batch_size=cfg.batch_size,
            exploration_fraction=cfg.exploration_fraction,
            gamma=cfg.gamma,
        )
    elif algo == "PPO":
        cls, kwargs = PPO, dict(
            learning_rate=cfg.learning_rate,
            n_steps=cfg.n_steps,
            batch_size=cfg.batch_size,
            n_epochs=cfg.n_epochs,
            gamma=cfg.gamma,
        )
    else:
        raise ValueError(f"Unsupported algo: {cfg.algo} (use DQN or PPO)")

    if resume_from is not None:
        print(f"[train] resuming from {resume_from}", flush=True)
        return cls.load(str(resume_from), env=vec_env, device=cfg.device,
                        tensorboard_log=tb_log)

    return cls("MlpPolicy", vec_env, verbose=1, seed=cfg.seed, device=cfg.device,
               tensorboard_log=tb_log, policy_kwargs=policy_kwargs, **kwargs)


def _find_resume_checkpoint(ckpt_dir: Path, repo_id: str | None, run_id: str) -> tuple[Path | None, int]:
    """Volume first (fast, same region), then Hugging Face (durable)."""
    local = sorted(ckpt_dir.glob("ckpt_*.zip"),
                   key=lambda p: int(p.stem.split("_")[-1]))
    if local:
        newest = local[-1]
        return newest, int(newest.stem.split("_")[-1])

    if repo_id:
        try:
            pulled = hf_utils.download_latest_checkpoint(repo_id, run_id, ckpt_dir)
            if pulled:
                return pulled, int(Path(pulled).stem.split("_")[-1])
        except Exception as exc:
            print(f"[train] could not pull checkpoint from HF: {exc}", flush=True)
    return None, 0


def run_training(cfg: RunConfig, work_dir: str | Path = "outputs") -> dict:
    from .callbacks import CheckpointAndPushCallback
    from .env_factory import make_vec_env

    load_secrets()
    work_dir = Path(work_dir)
    ckpt_dir = work_dir / "models" / cfg.run_id
    log_dir = work_dir / "logs" / cfg.run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    repo_id = None
    if cfg.push_to_hf:
        try:
            repo_id = hf_utils.ensure_repo(resolve_hf_repo(cfg))
            hf_utils.write_run_config(repo_id, cfg.run_id, cfg.to_dict(), work_dir / "tmp")
        except Exception as exc:
            print(f"[train] HF unavailable, running without remote artifacts: {exc}", flush=True)

    resume_from, done_steps = _find_resume_checkpoint(ckpt_dir, repo_id, cfg.run_id)
    remaining = max(0, cfg.total_timesteps - done_steps)
    if remaining == 0:
        print(f"[train] {cfg.run_id} already reached {done_steps} steps; nothing to do", flush=True)
        return {"run_id": cfg.run_id, "timesteps": done_steps, "status": "already-complete"}

    print(f"[train] {cfg.run_id}: {done_steps} done, {remaining} to go "
          f"(device={cfg.device}, n_envs={cfg.n_envs})", flush=True)

    vec_env = make_vec_env(cfg, log_dir)
    try:
        model = _build_model(cfg, vec_env, str(log_dir / "tb"), resume_from)
        callback = CheckpointAndPushCallback(
            save_dir=ckpt_dir, run_id=cfg.run_id, repo_id=repo_id,
            save_every=cfg.checkpoint_every_steps,
        )
        model.learn(total_timesteps=remaining, callback=callback,
                    reset_num_timesteps=resume_from is None, progress_bar=False)
        best = ckpt_dir / "best.zip"
        model.save(best)
    finally:
        vec_env.close()

    if repo_id:
        try:
            hf_utils.upload_file(repo_id, best, f"models/{cfg.run_id}/best.zip",
                                 f"final model for {cfg.run_id}")
            hf_utils.upload_dir(repo_id, log_dir, f"logs/{cfg.run_id}",
                                f"logs for {cfg.run_id}")
        except Exception as exc:
            print(f"[train] final HF upload failed: {exc}", flush=True)

    return {"run_id": cfg.run_id, "timesteps": cfg.total_timesteps,
            "model": str(best), "hf_repo": repo_id, "status": "ok"}


def parse_args(argv=None) -> RunConfig:
    p = argparse.ArgumentParser(description="Train a GreenWave signal controller")
    p.add_argument("--config", required=True, help="path to a JSON run config")
    p.add_argument("--seed", type=int)
    p.add_argument("--algo")
    p.add_argument("--total-timesteps", type=int, dest="total_timesteps")
    p.add_argument("--n-envs", type=int, dest="n_envs")
    p.add_argument("--device")
    p.add_argument("--no-hf", action="store_true", help="skip all Hugging Face uploads")
    args = p.parse_args(argv)

    cfg = RunConfig.from_json(args.config)
    for field in ("seed", "algo", "total_timesteps", "n_envs", "device"):
        val = getattr(args, field, None)
        if val is not None:
            setattr(cfg, field, val)
    if args.no_hf:
        cfg.push_to_hf = False
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    result = run_training(cfg)
    print(json.dumps(result, indent=2))
