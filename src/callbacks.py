"""Checkpointing that survives a killed Modal container.

Two copies of every checkpoint: the Modal Volume (fast resume, same region)
and the Hugging Face Hub (durable, survives the Volume being wiped).
"""
from __future__ import annotations

import time
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from . import hf_utils


class CheckpointAndPushCallback(BaseCallback):
    """Save locally every `save_every` steps; mirror to HF, rate-limited.

    The rate limit matters: HF commits are not free and a 50k-step interval on
    a fast run could otherwise fire every couple of minutes. Push when BOTH
    the step interval and the minimum wall-clock interval have elapsed.
    """

    def __init__(self, save_dir: str | Path, run_id: str, repo_id: str | None,
                 save_every: int = 50_000, min_push_seconds: int = 900, verbose: int = 1):
        super().__init__(verbose)
        self.save_dir = Path(save_dir)
        self.run_id = run_id
        self.repo_id = repo_id
        self.save_every = save_every
        self.min_push_seconds = min_push_seconds
        self._last_save_step = 0
        self._last_push_time = 0.0

    def _on_training_start(self) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._last_push_time = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_save_step < self.save_every:
            return True
        self._last_save_step = self.num_timesteps
        path = self.save_dir / f"ckpt_{self.num_timesteps}.zip"
        self.model.save(path)
        if self.verbose:
            print(f"[checkpoint] saved {path}", flush=True)

        if self.repo_id and (time.time() - self._last_push_time) >= self.min_push_seconds:
            self._push(path)
        return True

    def _push(self, path: Path) -> None:
        try:
            hf_utils.upload_file(self.repo_id, path,
                                 f"models/{self.run_id}/{path.name}",
                                 f"checkpoint {self.num_timesteps} for {self.run_id}")
            self._last_push_time = time.time()
            if self.verbose:
                print(f"[checkpoint] pushed {path.name} to {self.repo_id}", flush=True)
        except Exception as exc:  # never let an upload hiccup kill a training run
            print(f"[checkpoint] HF push failed (continuing): {exc}", flush=True)

    def _on_training_end(self) -> None:
        """Final save always pushes, ignoring the rate limit."""
        path = self.save_dir / f"ckpt_{self.num_timesteps}.zip"
        self.model.save(path)
        if self.repo_id:
            self._last_push_time = 0.0
            self._push(path)
