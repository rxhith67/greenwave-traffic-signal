"""Run configuration, secret loading, and run_id construction.

Nothing in this module knows about Modal. Configs are plain dicts loaded from
JSON so the same file drives a local run, a Colab run, or a Modal run.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, asdict, field
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_secrets() -> None:
    """Populate os.environ from a .env file if one exists.

    Looks in the repo root first, then the parent directory, so an .env kept
    beside the other project docs still works. On Modal there is no .env --
    the values arrive as real environment variables from a modal.Secret.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for candidate in (REPO_ROOT / ".env", REPO_ROOT.parent / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)


def git_sha() -> str:
    """Short git SHA of the working tree, or 'unknown' outside a repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


@dataclass
class RunConfig:
    # identity
    algo: str = "DQN"                 # DQN | PPO
    scenario: str = "smoke"           # smoke | sydney-peak | sydney-offpeak | sydney-random
    seed: int = 0
    run_date: str = field(default_factory=lambda: date.today().isoformat())

    # environment (paths relative to repo root; "sumo-rl:<name>" uses a bundled net)
    net_file: str = "sumo-rl:single-intersection"
    route_file: str = "sumo-rl:single-intersection"
    num_seconds: int = 20000          # simulated seconds per episode
    delta_time: int = 5               # seconds between agent decisions
    yellow_time: int = 2
    min_green: int = 5
    max_green: int = 60
    reward_fn: str = "diff-waiting-time"

    # training
    total_timesteps: int = 100_000
    n_envs: int = 4
    device: str = "auto"              # "cuda" on the A100 function, "cpu" for debug runs
    learning_rate: float = 3e-4
    batch_size: int = 256
    net_arch: list = field(default_factory=lambda: [256, 256])
    # DQN-only
    buffer_size: int = 100_000
    learning_starts: int = 2_000
    exploration_fraction: float = 0.15
    # PPO-only
    n_steps: int = 512
    n_epochs: int = 10
    gamma: float = 0.99

    # checkpointing / artifacts
    checkpoint_every_steps: int = 50_000
    push_to_hf: bool = True
    hf_repo: str = ""                 # falls back to $GREENWAVE_HF_REPO

    @property
    def run_id(self) -> str:
        return f"{self.algo.lower()}-{self.scenario}-seed{self.seed}-{self.run_date}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["run_id"] = self.run_id
        d["git_sha"] = git_sha()
        return d

    @classmethod
    def from_json(cls, path: str | Path) -> "RunConfig":
        data = json.loads(Path(path).read_text())
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "RunConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known - {"run_id", "git_sha"}
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in data.items() if k in known})


def resolve_hf_repo(cfg: RunConfig) -> str:
    repo = cfg.hf_repo or os.environ.get("GREENWAVE_HF_REPO", "")
    if not repo:
        raise RuntimeError(
            "No Hugging Face repo configured. Set GREENWAVE_HF_REPO in .env "
            "or hf_repo in the run config."
        )
    return repo
