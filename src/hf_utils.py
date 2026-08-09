"""Hugging Face Hub is the single durable store for this project.

Laptops, Modal containers and Modal Volumes are all disposable. Anything not
pushed here within ~15 minutes of being produced does not exist.

Layout inside the Hub repo:
    models/<run_id>/    ckpt_<steps>.zip, best.zip, config.json
    logs/<run_id>/      tensorboard event files, monitor csvs
    results/<run_id>/   evaluation csvs
    configs/            net/route/sumocfg for each scenario
    videos/             before/after mp4
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def api() -> HfApi:
    return HfApi(token=_token())


def ensure_repo(repo_id: str, private: bool = True) -> str:
    """Create the artifact repo if missing. Safe to call on every run."""
    api().create_repo(repo_id=repo_id, private=private, exist_ok=True, repo_type="model")
    return repo_id


def upload_dir(repo_id: str, local_dir: str | Path, path_in_repo: str,
               commit_message: str | None = None) -> None:
    local_dir = Path(local_dir)
    if not local_dir.exists() or not any(local_dir.rglob("*")):
        return
    api().upload_folder(
        repo_id=repo_id,
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        commit_message=commit_message or f"upload {path_in_repo}",
    )


def upload_file(repo_id: str, local_path: str | Path, path_in_repo: str,
                commit_message: str | None = None) -> None:
    api().upload_file(
        repo_id=repo_id,
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        commit_message=commit_message or f"upload {path_in_repo}",
    )


def write_run_config(repo_id: str, run_id: str, cfg_dict: dict, tmp_dir: str | Path) -> None:
    """Every model on the Hub sits next to the exact config + git SHA that made it."""
    tmp = Path(tmp_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "config.json"
    p.write_text(json.dumps(cfg_dict, indent=2))
    upload_file(repo_id, p, f"models/{run_id}/config.json", f"config for {run_id}")


def download_latest_checkpoint(repo_id: str, run_id: str, dest: str | Path) -> Path | None:
    """Pull the newest ckpt_<steps>.zip for a run, for resume-after-preemption."""
    files = [f for f in api().list_repo_files(repo_id)
             if f.startswith(f"models/{run_id}/ckpt_") and f.endswith(".zip")]
    if not files:
        return None

    def steps(f: str) -> int:
        try:
            return int(Path(f).stem.split("_")[-1])
        except ValueError:
            return -1

    newest = max(files, key=steps)
    local = hf_hub_download(repo_id=repo_id, filename=newest,
                            local_dir=str(dest), token=_token())
    return Path(local)


def download_run(repo_id: str, run_id: str, dest: str | Path) -> Path:
    """Fetch everything for one run (models + logs + results) for local analysis."""
    path = snapshot_download(
        repo_id=repo_id, token=_token(), local_dir=str(dest),
        allow_patterns=[f"models/{run_id}/*", f"logs/{run_id}/*", f"results/{run_id}/*"],
    )
    return Path(path)
