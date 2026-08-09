"""Modal wrapper. Thin on purpose -- all real logic lives in src/.

Setup once:
    modal setup
    modal secret create greenwave-secrets HF_TOKEN=hf_xxx GREENWAVE_HF_REPO=user/greenwave

Smoke test the image (cheap, CPU only, no GPU billed):
    modal run modal_app.py::smoke_test

Train (A100, detached so closing the laptop does not kill it):
    modal run --detach modal_app.py::train_remote --config configs/ppo_sydney.json

Multi-seed sweep -- the reason Modal beats Colab:
    modal run --detach modal_app.py::sweep --config configs/ppo_sydney.json --seeds 0,1,2
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

LOCAL_ROOT = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    # SUMO from Debian, plus the python tools libsumo/traci live in.
    .apt_install("sumo", "sumo-tools", "sumo-doc", "git")
    .pip_install_from_requirements(str(LOCAL_ROOT / "requirements.txt"))
    .env({
        "SUMO_HOME": "/usr/share/sumo",
        # libsumo is ~8x faster than TraCI; safe because SubprocVecEnv gives
        # every env its own process.
        "LIBSUMO_AS_TRACI": "1",
        "PYTHONUNBUFFERED": "1",
    })
    # Ship our code into the image. Configs and envs/ (the SUMO network files)
    # must travel with it -- a model is meaningless without its network.
    .add_local_dir(LOCAL_ROOT / "src", "/root/src")
    .add_local_dir(LOCAL_ROOT / "configs", "/root/configs")
    .add_local_dir(LOCAL_ROOT / "envs", "/root/envs")
)

app = modal.App("greenwave", image=image)

# Fast-resume copy of checkpoints. The durable copy is on Hugging Face.
volume = modal.Volume.from_name("greenwave-ckpts", create_if_missing=True)

COMMON = dict(
    secrets=[modal.Secret.from_name("greenwave-secrets")],
    volumes={"/ckpts": volume},
)

# A100 for real training runs. SUMO stepping is CPU-bound, so the GPU only
# earns its cost when 16 vec envs keep it fed and the batch/network are large.
# If nvidia-smi shows <20% utilisation, switch gpu to "L4" or drop it entirely.
GPU_CONFIG = dict(gpu="A100", cpu=16.0, memory=32768, timeout=6 * 60 * 60, **COMMON)
CPU_CONFIG = dict(cpu=8.0, memory=16384, timeout=60 * 60, **COMMON)


def _load_config(config_path: str, overrides: dict | None = None):
    import sys
    sys.path.insert(0, "/root")
    from src.config import RunConfig

    path = Path("/root") / config_path if not Path(config_path).is_absolute() else Path(config_path)
    data = json.loads(path.read_text())
    data.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return RunConfig.from_dict(data)


def _parse_overrides(overrides_json: str) -> dict:
    """CLI-exposed Modal functions can't take a `dict | None` parameter --
    the CLI arg parser has no type for it. Every CLI-facing function takes a
    JSON string instead; starmap() calls (used by sweep) pass real dicts
    straight to _load_config and never go through this."""
    return json.loads(overrides_json) if overrides_json else {}


@app.function(**CPU_CONFIG)
def smoke_test() -> dict:
    """Phase 2 exit criterion: prove SUMO runs and the Hub is writable before
    anything expensive depends on either."""
    import os
    import subprocess
    import sys
    sys.path.insert(0, "/root")

    sumo_version = subprocess.run(["sumo", "--version"], capture_output=True, text=True).stdout
    checks = {
        "sumo_version": sumo_version.splitlines()[0] if sumo_version else "MISSING",
        "sumo_home": os.environ.get("SUMO_HOME", "UNSET"),
        "libsumo_as_traci": os.environ.get("LIBSUMO_AS_TRACI", "UNSET"),
    }

    import libsumo  # must succeed or training falls back to slow TraCI
    checks["libsumo_import"] = f"ok ({libsumo.__name__})"

    import sumo_rl, stable_baselines3, torch
    checks["sumo_rl"] = sumo_rl.__version__ if hasattr(sumo_rl, "__version__") else "installed"
    checks["stable_baselines3"] = stable_baselines3.__version__
    checks["torch"] = torch.__version__
    checks["cuda_available"] = torch.cuda.is_available()

    from src.config import load_secrets
    from src import hf_utils
    load_secrets()
    repo = os.environ.get("GREENWAVE_HF_REPO")
    if repo:
        hf_utils.ensure_repo(repo)
        marker = Path("/tmp/smoke_test.txt")
        marker.write_text(json.dumps(checks, indent=2, default=str))
        hf_utils.upload_file(repo, marker, "logs/_smoke_test.txt", "modal smoke test")
        checks["hf_write"] = f"ok -> {repo}/logs/_smoke_test.txt"
    else:
        checks["hf_write"] = "SKIPPED (GREENWAVE_HF_REPO unset in the modal secret)"

    print(json.dumps(checks, indent=2, default=str), flush=True)
    return checks


@app.function(**GPU_CONFIG)
def train_remote(config_path: str, overrides_json: str = "") -> dict:
    import sys
    sys.path.insert(0, "/root")
    from src.train import run_training

    cfg = _load_config(config_path, _parse_overrides(overrides_json))
    # /ckpts is the Modal Volume: survives container death, enables resume.
    result = run_training(cfg, work_dir="/ckpts")
    volume.commit()
    return result


@app.function(**CPU_CONFIG)
def train_debug(config_path: str, overrides_json: str = "") -> dict:
    """Same code path, no GPU billed. Use for every short/debug run."""
    import sys
    sys.path.insert(0, "/root")
    from src.train import run_training

    cfg = _load_config(config_path, _parse_overrides(overrides_json))
    cfg.device = "cpu"
    result = run_training(cfg, work_dir="/ckpts")
    volume.commit()
    return result


@app.function(**CPU_CONFIG)
def evaluate_remote(config_path: str, model_path: str = "",
                    controllers_csv: str = "fixed-time,max-pressure,rl-agent",
                    episodes: int = 10) -> dict:
    """Evaluation is pure simulation -- CPU only, never burn A100 hours here."""
    import sys
    sys.path.insert(0, "/root")
    from src.evaluate import evaluate

    cfg = _load_config(config_path)
    controllers = [c.strip() for c in controllers_csv.split(",") if c.strip()]
    if "rl-agent" in controllers and not model_path:
        model_path = f"/ckpts/models/{cfg.run_id}/best.zip"
    df = evaluate(cfg, controllers, model_path or None, episodes, work_dir="/ckpts")
    volume.commit()
    return df.groupby("controller")["mean_waiting_time"].mean().to_dict()


@app.local_entrypoint()
def sweep(config: str = "configs/ppo_sydney.json", seeds: str = "0,1,2",
          timesteps: int = 0, debug: bool = False):
    """Launch one training job per seed, all in parallel."""
    seed_list = [int(s) for s in seeds.split(",")]
    fn = train_debug if debug else train_remote
    overrides = [
        {"seed": s, **({"total_timesteps": timesteps} if timesteps else {})}
        for s in seed_list
    ]
    args = [(config, json.dumps(o)) for o in overrides]
    print(f"launching {len(args)} runs of {config} on "
          f"{'CPU (debug)' if debug else 'A100'}: seeds {seed_list}", flush=True)
    for result in fn.starmap(args):
        print(json.dumps(result, indent=2), flush=True)
