"""Non-learned controllers. These are the bar the RL agent has to clear.

1. Fixed-time  -- SUMO's own signal program (env built with fixed_ts=True).
                  The agent's actions are ignored by the simulator in that mode.
2. MaxPressure -- the standard strong heuristic from the literature: each
                  decision step, serve the phase with the greatest pressure,
                  where pressure = (vehicles on incoming lanes) minus
                  (vehicles on outgoing lanes) over the movements that phase
                  gives green to.

Both expose the same `act(obs, env) -> int` interface as a trained policy, so
evaluate.py runs all three controllers through identical code.
"""
from __future__ import annotations

import numpy as np


class FixedTimeController:
    """No-op policy. The env must be built with fixed_ts=True for this to mean
    anything -- SUMO then runs its default program and ignores the action."""

    name = "fixed-time"
    needs_fixed_ts = True

    def act(self, obs, env) -> int:
        return 0


class MaxPressureController:
    """Greedy max-pressure over the traffic signal's green phases."""

    name = "max-pressure"
    needs_fixed_ts = False

    def __init__(self):
        self._links_cache: dict[str, list] = {}

    def _controlled_links(self, sumo, ts_id: str):
        if ts_id not in self._links_cache:
            self._links_cache[ts_id] = sumo.trafficlight.getControlledLinks(ts_id)
        return self._links_cache[ts_id]

    def act(self, obs, env) -> int:
        ts_id = env.ts_ids[0]
        ts = env.traffic_signals[ts_id]
        sumo = env.sumo
        try:
            links = self._controlled_links(sumo, ts_id)
            counts: dict[str, int] = {}

            def n_veh(lane: str) -> int:
                if lane not in counts:
                    counts[lane] = sumo.lane.getLastStepVehicleNumber(lane)
                return counts[lane]

            pressures = []
            for phase in ts.green_phases:
                state = phase.state
                pressure = 0
                for idx, link_group in enumerate(links):
                    if idx >= len(state) or state[idx] not in ("G", "g"):
                        continue
                    for in_lane, out_lane, _via in link_group:
                        pressure += n_veh(in_lane) - n_veh(out_lane)
                pressures.append(pressure)

            if pressures:
                return int(np.argmax(pressures))
        except Exception as exc:
            print(f"[max-pressure] link-based pressure unavailable ({exc}); "
                  f"falling back to queue-greedy", flush=True)

        return self._queue_greedy(obs, env)

    @staticmethod
    def _queue_greedy(obs, env) -> int:
        """Fallback: sumo-rl's default observation ends with per-lane queue
        densities. Serve whichever phase index has the longest queue block."""
        ts = env.traffic_signals[env.ts_ids[0]]
        n_phases = len(ts.green_phases)
        obs = np.asarray(obs, dtype=float).ravel()
        queues = obs[-len(ts.lanes):] if len(ts.lanes) <= obs.size else obs
        if n_phases <= 0 or queues.size == 0:
            return 0
        per_phase = np.array_split(queues, n_phases)
        return int(np.argmax([block.sum() for block in per_phase]))


class TrainedPolicy:
    """Wraps an SB3 model so it matches the controller interface."""

    needs_fixed_ts = False

    def __init__(self, model, name: str = "rl-agent", deterministic: bool = True):
        self.model = model
        self.name = name
        self.deterministic = deterministic

    def act(self, obs, env) -> int:
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(action)


def build(name: str, model=None):
    if name == "fixed-time":
        return FixedTimeController()
    if name == "max-pressure":
        return MaxPressureController()
    if name == "rl-agent":
        if model is None:
            raise ValueError("rl-agent controller needs a loaded SB3 model")
        return TrainedPolicy(model)
    raise ValueError(f"Unknown controller: {name}")
