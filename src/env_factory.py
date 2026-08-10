"""Builds the SUMO environment. Single place where sumo-rl is touched.

Path resolution supports three forms so the same config works everywhere:
  "sumo-rl:<net-name>"  -> a net bundled inside the installed sumo-rl package
  "envs/sydney/..."     -> relative to this repo (our cleaned Sydney network)
  "/abs/path/..."       -> used as-is
"""
from __future__ import annotations

import os
from pathlib import Path

from .config import REPO_ROOT, RunConfig


def _sumo_rl_nets_dir() -> Path:
    import sumo_rl
    return Path(sumo_rl.__file__).resolve().parent / "nets"


def resolve_path(spec: str, kind: str) -> str:
    """kind is 'net' or 'route'; used to pick the right file from a bundled folder."""
    if spec.startswith("sumo-rl:"):
        name = spec.split(":", 1)[1]
        folder = _sumo_rl_nets_dir() / name
        if not folder.is_dir():
            available = sorted(p.name for p in _sumo_rl_nets_dir().iterdir() if p.is_dir())
            raise FileNotFoundError(
                f"sumo-rl has no bundled net '{name}'. Available: {available}"
            )
        pattern = "*.net.xml" if kind == "net" else "*.rou.xml"
        matches = sorted(folder.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No {pattern} inside {folder}")
        return str(matches[0])

    p = Path(spec)
    if not p.is_absolute():
        p = REPO_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"{kind} file not found: {p}")
    return str(p)


def check_sumo_home() -> str:
    home = os.environ.get("SUMO_HOME")
    if not home:
        raise RuntimeError(
            "SUMO_HOME is not set. Install SUMO locally (the Windows installer sets it) "
            "or run inside the Modal image, which sets it to /usr/share/sumo."
        )
    return home


def tls_junction_xy(net_path: str) -> tuple[float, float] | None:
    """Coordinates of the signalised junction, for centring the GUI camera."""
    import xml.etree.ElementTree as ET
    try:
        for j in ET.parse(net_path).getroot().iter("junction"):
            if j.get("type") == "traffic_light":
                return float(j.get("x")), float(j.get("y"))
    except Exception:
        pass
    return None


def write_gui_settings(path: str | Path, center: tuple[float, float] | None,
                       zoom: int = 900) -> str:
    """Minimal viewsettings file that zooms the camera onto the intersection.

    Without it sumo-gui opens showing the whole imported map, where the
    queues at the junction are a few pixels tall and the demo reads as
    "two identical grey rectangles".
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    viewport = ""
    if center:
        viewport = f'    <viewport zoom="{zoom}" x="{center[0]:.2f}" y="{center[1]:.2f}"/>\n'
    path.write_text('<viewsettings>\n'
                    '    <scheme name="real world"/>\n'
                    f'{viewport}'
                    '</viewsettings>\n')
    return str(path)


def make_env(cfg: RunConfig, *, use_gui: bool = False, out_csv: str | None = None,
             fixed_ts: bool = False, seed_offset: int = 0,
             gui_delay_ms: int | None = None,
             gui_window_pos: str | None = None,
             gui_window_size: str | None = None,
             gui_settings_file: str | None = None,
             traffic_scale: float | None = None,
             check_junction_collisions: bool = False):
    """Return a single-agent Gymnasium SumoEnvironment.

    fixed_ts=True runs SUMO's built-in fixed-time program -- that is the
    baseline controller, not a learned one.

    gui_delay_ms paces sumo-gui for a human watching it. Without this the
    window opens, TraCI steps the whole episode as fast as the CPU allows,
    and the window closes again in a couple of seconds -- technically a
    successful run, useless as a demo.

    Only --delay goes here. sumo-rl appends its own "--start --quit-on-end"
    after additional_sumo_cmd whenever use_gui is set, and SUMO rejects a
    duplicated option, so passing either of those ourselves kills the server
    at startup ("TraCI server already finished") rather than erroring
    visibly. The window therefore closes when the episode ends -- control the
    demo length with the episode length instead.
    """
    check_sumo_home()
    from sumo_rl import SumoEnvironment

    extra = None
    args = []
    # Demand multiplier. At the routes' native density the junction barely
    # queues, so both controllers look identical on screen even though the
    # measured gap is real. Scaling up makes the fixed timer visibly back up.
    # Presentation only -- reported numbers always use unscaled demand.
    if traffic_scale and traffic_scale != 1.0:
        args += ["--scale", str(traffic_scale)]
    # SUMO does NOT check collisions on a junction's internal lanes unless
    # asked. Default output therefore reports collisions=0 on a network that
    # is in fact producing them -- which is exactly how the Phase 3
    # validation here passed a network with a defect in it.
    if check_junction_collisions:
        args += ["--collision.check-junctions", "true",
                 "--collision.action", "warn"]
    if use_gui:
        if gui_delay_ms:
            args += ["--delay", str(gui_delay_ms)]
        # Deterministic placement is what makes a side-by-side demo readable:
        # two sumo-gui windows are otherwise pixel-identical, so "which one is
        # the agent?" has no answer except launch order.
        if gui_window_pos:
            args += ["--window-pos", gui_window_pos]
        if gui_window_size:
            args += ["--window-size", gui_window_size]
        if gui_settings_file:
            args += ["--gui-settings-file", gui_settings_file]
    # Outside the use_gui block on purpose: --scale must also apply headless,
    # otherwise a scaled GUI demo and a scaled measurement would disagree.
    extra = " ".join(args) or None

    return SumoEnvironment(
        net_file=resolve_path(cfg.net_file, "net"),
        route_file=resolve_path(cfg.route_file, "route"),
        out_csv_name=out_csv,
        use_gui=use_gui,
        num_seconds=cfg.num_seconds,
        delta_time=cfg.delta_time,
        yellow_time=cfg.yellow_time,
        min_green=cfg.min_green,
        max_green=cfg.max_green,
        reward_fn=cfg.reward_fn,
        single_agent=True,
        fixed_ts=fixed_ts,
        sumo_seed=cfg.seed + seed_offset,
        sumo_warnings=False,
        additional_sumo_cmd=extra,
    )


def make_vec_env(cfg: RunConfig, log_dir: str | Path):
    """Vectorized envs -- this is what keeps the A100 fed on Modal.

    libsumo (LIBSUMO_AS_TRACI=1) is ~8x faster but is a single global
    connection per process, so SubprocVecEnv (separate processes) would be
    required for n_envs > 1 -- never use DummyVecEnv with libsumo. NOTE: the
    Modal image currently leaves LIBSUMO_AS_TRACI unset because libsumo hangs
    (not crashes) inside that container for reasons not yet root-caused; see
    modal_app.py for the diagnostic that isolated this. Plain TraCI is used
    there instead and is confirmed reliable.
    """
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    def _factory(rank: int):
        def _init():
            env = make_env(cfg, seed_offset=rank * 1000)
            return Monitor(env, filename=str(log_dir / f"monitor_{rank}"))
        return _init

    fns = [_factory(i) for i in range(cfg.n_envs)]
    if cfg.n_envs == 1:
        return DummyVecEnv(fns)
    return SubprocVecEnv(fns, start_method="spawn")
