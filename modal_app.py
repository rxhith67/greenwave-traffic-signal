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

_SUMO_HOME = "/usr/local/lib/python3.11/site-packages/sumo"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # libsumo's compiled extension is linked against X11/GL libs even though
    # we only ever run headless -- these are just the runtime .so files, no
    # display needed.
    .apt_install(
        "libxext6", "libxrender1", "libxcursor1", "libxinerama1", "libxi6",
        "libxrandr2", "libsm6", "libice6", "libfontconfig1", "libgl1", "libglu1-mesa",
    )
    .pip_install_from_requirements(str(LOCAL_ROOT / "requirements.txt"))
    .env({
        # SUMO comes from the eclipse-sumo/libsumo pip wheels above, NOT apt.
        # Debian's apt sumo package trails PyPI by several major versions and
        # its network-file parser rejects vClasses (container, cable_car, ...)
        # that netconvert 1.27.1 writes -- mixing the two silently breaks
        # (crashes under plain TraCI, hangs under libsumo). One version,
        # from one source, everywhere: local dev, netconvert, and this image
        # all pin eclipse-sumo/libsumo==1.27.1.
        "SUMO_HOME": _SUMO_HOME,
        # libsumo hangs (not crashes -- hangs) inside this container even
        # with matching SUMO versions and X11 runtime libs present; root
        # cause not yet identified (isolated via modal_app.py::diagnose_vecenv).
        # Plain TraCI, confirmed reliable and fast, is used instead --
        # SubprocVecEnv already puts each env in its own process, so most of
        # libsumo's parallelism benefit is unneeded here anyway. Revisit if
        # single-process throughput ever becomes the bottleneck.
        "PYTHONUNBUFFERED": "1",
    })
    # Symlink onto the default PATH -- Image.env() values are shlex-quoted,
    # so "$PATH:..." tricks don't expand and would break PATH entirely.
    .run_commands(f"ln -sf {_SUMO_HOME}/bin/* /usr/local/bin/")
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

# Measured on this project: a 16-env PPO run on the A100 showed 0% GPU
# utilization across five nvidia-smi samples (only ~583MiB used for the CUDA
# context, ~70W idle draw) -- SUMO's rollout collection is entirely CPU-bound
# for a single-intersection network, and 16 subprocess envs plus the main
# process were already contending for the 16 allocated CPUs before the GPU
# ever got fed. Per the plan's own decision rule, training now runs CPU-only
# with more cores instead of paying for an idle A100. Re-enable
# gpu="A100"/"L4" here (and device="cuda" in the run config) only if a much
# larger network/policy ever makes the GPU the actual bottleneck --
# modal_app.py::diagnose_vecenv plus `nvidia-smi` inside the container (via
# `modal container exec <id> -- nvidia-smi ...`) is how to check.
GPU_CONFIG = dict(cpu=20.0, memory=32768, timeout=6 * 60 * 60, **COMMON)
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


@app.function(cpu=4.0, memory=8192, timeout=180, **COMMON)
def diagnose_vecenv(config_path: str, n_envs: int = 4, num_seconds: int = 500,
                    use_libsumo: bool = True) -> dict:
    """Short-timeout isolation test: single-env step, then vec-env step, each
    with wall-clock timing. A short function timeout (180s) turns a hang into
    a clean Modal timeout error instead of an open-ended stall."""
    import os
    import sys
    import time
    if not use_libsumo:
        os.environ.pop("LIBSUMO_AS_TRACI", None)
    sys.path.insert(0, "/root")
    from src.config import RunConfig
    from src.env_factory import make_env, make_vec_env

    cfg = RunConfig.from_json(f"/root/{config_path}") if not config_path.startswith("/") else RunConfig.from_json(config_path)
    cfg.num_seconds = num_seconds
    result = {"use_libsumo": use_libsumo}

    t0 = time.time()
    env = make_env(cfg)
    result["single_env_create_s"] = time.time() - t0
    t0 = time.time()
    env.reset()
    result["single_env_reset_s"] = time.time() - t0
    t0 = time.time()
    for _ in range(10):
        env.step(0)
    result["single_env_10steps_s"] = time.time() - t0
    env.close()
    print(f"[diagnose] single-env OK: {result}", flush=True)

    cfg.n_envs = n_envs
    t0 = time.time()
    venv = make_vec_env(cfg, "/tmp/diag_logs")
    result["vec_env_create_s"] = time.time() - t0
    print(f"[diagnose] vec env created in {result['vec_env_create_s']:.1f}s", flush=True)
    t0 = time.time()
    venv.reset()
    result["vec_env_reset_s"] = time.time() - t0
    print(f"[diagnose] vec env reset in {result['vec_env_reset_s']:.1f}s", flush=True)
    t0 = time.time()
    for i in range(10):
        venv.step([0] * n_envs)
        print(f"[diagnose] vec step {i} at {time.time()-t0:.1f}s", flush=True)
    result["vec_env_10steps_s"] = time.time() - t0
    venv.close()
    print(f"[diagnose] vec-env OK: {result}", flush=True)
    return result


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
                    episodes: int = 10, overrides_json: str = "",
                    results_key: str = "") -> dict:
    """Evaluation is pure simulation -- CPU only, never burn GPU hours here."""
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, "/root")
    from src.evaluate import evaluate
    from src.config import load_secrets, resolve_hf_repo

    cfg = _load_config(config_path, _parse_overrides(overrides_json))
    controllers = [c.strip() for c in controllers_csv.split(",") if c.strip()]

    if "rl-agent" in controllers:
        if not model_path:
            model_path = f"/ckpts/models/{cfg.run_id}/best.zip"
        # The Volume is the fast path, but it is disposable -- fall back to the
        # durable copy on the Hub so evaluation never depends on Volume state.
        if not _Path(model_path).exists():
            load_secrets()
            print(f"[eval] {model_path} not on the Volume; pulling from HF", flush=True)
            from huggingface_hub import hf_hub_download
            import os
            # Derive the model's own run_id from its path, NOT from cfg.run_id:
            # robustness evaluation deliberately runs peak-trained models against
            # the random-turn-ratio routes, so cfg.run_id names a run that was
            # never trained and would 404 here.
            parts = _Path(model_path).parts
            model_run_id = parts[-2] if len(parts) >= 2 else cfg.run_id
            model_path = hf_hub_download(
                repo_id=resolve_hf_repo(cfg),
                filename=f"models/{model_run_id}/best.zip",
                local_dir="/tmp/hf_models",
                token=os.environ.get("HF_TOKEN"),
            )

    df = evaluate(cfg, controllers, model_path or None, episodes,
                  work_dir="/ckpts", results_key=results_key or None)
    volume.commit()
    return df.groupby("controller")["mean_waiting_time"].mean().to_dict()


@app.local_entrypoint()
def sweep(config: str = "configs/ppo_sydney.json", seeds: str = "0,1,2",
          timesteps: int = 0, debug: bool = False):
    """Launch one training job per seed, all in parallel.

    Uses .spawn() (fire-and-forget) rather than .starmap(), which blocks the
    local process until every call returns -- for a 1M-timestep run that's
    hours, and killing the local process (a bash timeout, a closed terminal)
    cancels every in-flight call even under `modal run --detach`, since
    starmap's result iteration is what's keeping those calls alive. spawn()
    hands the call to Modal and returns immediately; the local process can
    die the instant this prints without affecting the remote runs.
    """
    seed_list = [int(s) for s in seeds.split(",")]
    fn = train_debug if debug else train_remote
    overrides = [
        {"seed": s, **({"total_timesteps": timesteps} if timesteps else {})}
        for s in seed_list
    ]
    print(f"launching {len(overrides)} runs of {config} on "
          f"{'CPU debug' if debug else 'CPU'}: seeds {seed_list}", flush=True)
    for o in overrides:
        call = fn.spawn(config, json.dumps(o))
        print(f"seed {o['seed']}: spawned call_id={call.object_id}", flush=True)
    print("All calls spawned and detached. Check progress with "
          "`modal app list` / `modal app logs <app-id>` -- this local "
          "process exiting now does not affect them.", flush=True)


@app.local_entrypoint()
def eval_all(seeds: str = "0,1,2", episodes: int = 10,
             algos: str = "ppo,dqn", scenario_config: str = "configs/ppo_sydney.json"):
    """Fan the whole Phase 4 comparison out in parallel, one job per cell.

    Two things keep this cheap. First, fixed-time and max-pressure do not
    depend on any trained model, so they are measured ONCE under their own
    results key instead of being re-run for every model (which would repeat
    identical work 6x). Second, every cell is spawned rather than run in
    sequence: ~10 min of wall clock instead of ~3 h.

    scenario_config only supplies the environment (net/routes/episode length)
    for the two baselines -- it is identical across all runs.
    """
    seed_list = [int(s) for s in seeds.split(",")]
    algo_list = [a.strip().lower() for a in algos.split(",") if a.strip()]

    spawned = []
    for controller in ("fixed-time", "max-pressure"):
        call = evaluate_remote.spawn(
            scenario_config, "", controller, episodes, "",
            f"baseline-{controller}",
        )
        spawned.append((f"baseline/{controller}", call.object_id))

    for algo in algo_list:
        cfg_path = f"configs/{algo}_sydney.json"
        for seed in seed_list:
            call = evaluate_remote.spawn(
                cfg_path, "", "rl-agent", episodes,
                json.dumps({"seed": seed}), "",
            )
            spawned.append((f"{algo}/seed{seed}", call.object_id))

    print(f"spawned {len(spawned)} evaluation jobs "
          f"({episodes} episodes each, all in parallel):", flush=True)
    for label, call_id in spawned:
        print(f"  {label:24s} call_id={call_id}", flush=True)
    print("\nResults land on the Hub under results/. Collect them with "
          "`python -m src.collect_results`.", flush=True)


@app.local_entrypoint()
def eval_robustness(seeds: str = "0,1,2", episodes: int = 10,
                    algos: str = "ppo,dqn", train_date: str = "2026-08-09"):
    """Phase 5: do the peak-trained policies survive traffic they never saw?

    Every agent here was trained on peak.rou.xml and is evaluated on
    random.rou.xml (different seed and a wider fringe-factor, so the turning
    ratios shift). This is the headline generalisation claim, so the models
    are deliberately NOT retrained -- the exact peak-trained best.zip is
    loaded by explicit path while the env config supplies the unseen routes.

    Baselines are re-measured on the random routes too: comparing an agent on
    random traffic against a baseline on peak traffic would be meaningless.
    """
    seed_list = [int(s) for s in seeds.split(",")]
    algo_list = [a.strip().lower() for a in algos.split(",") if a.strip()]

    spawned = []
    for controller in ("fixed-time", "max-pressure"):
        call = evaluate_remote.spawn(
            "configs/ppo_sydney_random.json", "", controller, episodes, "",
            f"robustness-baseline-{controller}",
        )
        spawned.append((f"baseline/{controller}", call.object_id))

    for algo in algo_list:
        for seed in seed_list:
            trained_run_id = f"{algo}-sydney-peak-seed{seed}-{train_date}"
            call = evaluate_remote.spawn(
                f"configs/{algo}_sydney_random.json",
                f"/ckpts/models/{trained_run_id}/best.zip",
                "rl-agent", episodes,
                json.dumps({"seed": seed}),
                f"robustness-{algo}-seed{seed}",
            )
            spawned.append((f"{algo}/seed{seed}", call.object_id))

    print(f"spawned {len(spawned)} robustness jobs on unseen random-turn-ratio "
          f"routes ({episodes} episodes each):", flush=True)
    for label, call_id in spawned:
        print(f"  {label:24s} call_id={call_id}", flush=True)
    print("\nCollect with `python -m src.collect_results --scenario sydney-random`.",
          flush=True)
