# GreenWave Implementation Plan
### Adaptive traffic signal control on a real Sydney intersection — SUMO + sumo-rl + SB3, trained on Modal, artifacts on Hugging Face Hub

Companion to `RL_Top5_Ideas_Reference.md` (Idea 1). Compute strategy changed from Colab Pro to **Modal** (serverless training) with **Hugging Face Hub** as the durable artifact store.

---

## 0. Architecture at a glance

```
Local (Windows / VSCode)                Modal (cloud)                     Hugging Face Hub
─────────────────────────              ─────────────────────             ─────────────────────
map prep (osmWebWizard,      modal run  Docker image:                    hf repo: <user>/greenwave
netconvert), scenario  ───────────────► SUMO + sumo-rl + SB3   push ───► models/   (best.zip, ckpt_*.zip)
files, code, dashboards                 libsumo headless, CPU            logs/     (tensorboard, csv)
                                        Volume for checkpoints           videos/   (before/after mp4)
Streamlit demo + sumo-gui  ◄── pull ────────────────────────────────────  configs/ (net/route/sumocfg)
```

Compute strategy: **CPU-only, measured.** The plan originally targeted a Modal A100, with the caveat that SUMO simulation is CPU-bound and the GPU only pays off if fed with many vectorized envs and a large batch/network. That prediction was tested directly: a 16-env PPO run on an A100 showed **0% GPU utilization across five `nvidia-smi` samples** (only the ~583MiB CUDA context resident, ~70W idle draw) — the single-intersection network's rollout collection is entirely CPU-bound, and 16 subprocess envs were already contending for CPU before the GPU ever got fed anything to compute. Training now runs CPU-only with more cores (`cpu=20`) instead of paying for an idle A100; `device="cpu"` in all run configs. Re-check with `modal_app.py::diagnose_vecenv` plus `modal container exec <id> -- nvidia-smi ...` before re-enabling a GPU — worth revisiting only if a much larger network/policy (e.g. the multi-agent corridor stretch goal) ever makes the GPU the actual bottleneck.

---

## Phase 1 — Repo, secrets, and skeleton (Week 1)

1. Create a git repo `greenwave/` with:
   ```
   greenwave/
   ├── envs/           # sumo net/route/config files (committed — they ARE the experiment)
   ├── src/
   │   ├── train.py        # SB3 training entrypoint (runs locally AND on Modal)
   │   ├── evaluate.py     # rollout vs baselines, metrics CSV
   │   ├── baselines.py    # fixed-time + MaxPressure controllers
   │   └── hf_utils.py     # push/pull artifacts to HF Hub
   ├── modal_app.py    # Modal function definitions (image, volume, secrets)
   ├── dashboard/      # Streamlit metrics panel
   ├── requirements.txt  # pin: sumo-rl==1.4.5, stable-baselines3==2.9.*, gymnasium, huggingface_hub
   └── .env            # LOCAL ONLY — in .gitignore from commit #1
   ```
2. Secrets — never in code or git:
   - Local: `.env` with `HF_TOKEN=...` (write-scoped fine-grained token limited to the one repo).
   - Modal: `modal secret create greenwave-secrets HF_TOKEN=...` — the training function reads it via `modal.Secret.from_name("greenwave-secrets")`. Do **not** bake the token into the image.
3. Create the HF Hub repo once: `huggingface_hub.create_repo("greenwave", private=True)`. Private until the assignment is submitted.
4. Install SUMO **locally** too (Windows installer sets `SUMO_HOME`) — you need sumo-gui locally for the demo and for map debugging; Modal is headless-only.

**Exit criteria:** `modal run modal_app.py::smoke_test` executes `sumo --version` and writes a test file to the HF repo.

## Phase 2 — Modal image + smoke-test training loop (Week 1–2)

The Modal image is the highest-risk piece of the new stack, so prove it before touching the real map.

```python
# modal_app.py (sketch)
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    # SUMO from apt trails PyPI by several versions and rejects vClasses that
    # a newer netconvert writes -- pin the exact same version pip-side that
    # built the network locally, everywhere.
    .apt_install("libxext6", "libxrender1", "libgl1", ...)  # libsumo's X11/GL runtime deps
    .pip_install_from_requirements("requirements.txt")  # eclipse-sumo==libsumo==sumo-rl pinned
    .env({"SUMO_HOME": "/usr/local/.../site-packages/sumo"})
    .run_commands("ln -sf $SUMO_HOME/bin/* /usr/local/bin/")
)
app = modal.App("greenwave", image=image)
vol = modal.Volume.from_name("greenwave-ckpts", create_if_missing=True)

common = dict(secrets=[modal.Secret.from_name("greenwave-secrets")],
              volumes={"/ckpts": vol})

# Measured 0% GPU utilization on this workload -- CPU-only, more cores instead.
@app.function(cpu=20, memory=32768, timeout=6*60*60, **common)
def train_remote(config: dict):
    # SB3 with device="cpu"; SubprocVecEnv(n_envs=16) so 16 of the 20 cores
    # run simulation in parallel, leaving headroom for the main process.
    ...

@app.function(cpu=8, timeout=60*60, **common)   # smaller variant
def train_debug(config: dict): ...              # smoke tests, tiny runs, eval
```

Rules that make it foolproof:
- **Checkpoint every N steps to the Modal Volume AND push to HF** (SB3 `CheckpointCallback` + a custom `HFPushCallback` calling `upload_folder`). Push cadence: every ~50k steps or 15 min, whichever is rarer — HF is the durable copy, the Volume is the fast resume copy.
- **Resume logic in `train.py`:** on start, if a checkpoint exists (Volume first, else HF), load it and continue. Modal functions can be preempted/timeout — training must be idempotent to restart.
- **`timeout` generous, runs detached:** launch with `modal run --detach` so closing your laptop doesn't kill training.
- Sanity run: train DQN on the bundled sumo-rl `single-intersection` example net for 20k steps on Modal, confirm checkpoints appear on HF. Only then move to the Sydney map.

**Exit criteria:** a killed-and-restarted Modal run resumes from its checkpoint and the final model lands on HF Hub.

## Phase 3 — Real Sydney intersection (Week 2–3, the known time sink)

- Pick ONE well-behaved signalized intersection (4-way, clear lane markings on OSM). Extract with osmWebWizard, clean with netedit: verify lane counts, connections, and that exactly one traffic-light program exists.
- Build 2–3 route files: peak, off-peak, and a randomized-turning-ratio variant (robustness technique from arXiv:2603.12096).
- **Commit the cleaned `.net.xml` / `.rou.xml` / `.sumocfg` to git AND upload to HF `configs/`** — the trained model is meaningless without the exact network it was trained on.
- Validate locally in sumo-gui with the default fixed-time plan before any RL: traffic must flow plausibly. Budget the full week; this is the reference doc's #1 risk.

**Exit criteria:** fixed-time baseline runs 1 simulated hour in sumo-gui with no teleports/gridlock warnings.

## Phase 4 — Baselines first, then RL (Week 3–5)

1. Implement and log **fixed-time** and **MaxPressure** on the Sydney net. Record mean waiting time, queue length, throughput per episode → CSV → HF `logs/`. These numbers are the bar for everything after.
2. Train **DQN** then **PPO** (SB3) via sumo-rl's Gymnasium API on Modal:
   - libsumo headless (`LIBSUMO_AS_TRACI=1`) was the plan for an ~8x speedup, but it hangs (not crashes) inside the Modal container for reasons not yet root-caused, even with matched SUMO versions and X11 runtime libs installed — isolated with a short-timeout diagnostic function rather than left as an open-ended stall. Training runs on plain TraCI instead (confirmed fast and reliable); `SubprocVecEnv` already gives each env its own OS process, so most of libsumo's benefit was redundant anyway. Revisit only if per-step throughput becomes the actual bottleneck.
   - `SubprocVecEnv` with 16 parallel envs, `device="cpu"` (measured: A100 sat at 0% utilization on this network size — see Compute strategy above), `net_arch` (e.g. [256, 256]).
   - 3 seeds per algorithm (launch as parallel Modal calls with `.spawn()` / `starmap` — this is where Modal beats Colab outright).
   - Log to TensorBoard locally in the container, sync the log dir to HF each checkpoint push. (Optional: W&B instead — but HF-synced TensorBoard keeps one artifact store.)
3. Evaluation protocol fixed up front: 10 eval episodes on held-out route seeds, same for every controller. `evaluate.py` runs on Modal too and writes `results/<run_id>.csv` to HF.

**Exit criteria:** at least one RL agent beats fixed-time on mean waiting time across 3 seeds; results CSVs on HF reproduce from one command.

## Phase 5 — Demo, dashboard, report material (Week 5–8)

- **Before/after video:** pull `best.zip` from HF, replay locally in sumo-gui side-by-side (fixed-time vs RL), screen-record. Upload mp4s to HF `videos/`.
- **Streamlit panel:** reads the results CSVs straight from HF Hub (`hf_hub_download`) — dashboard needs no Modal access, only read token. Plots waiting time curves, per-episode comparisons, and a live metric readout.
- Robustness study: evaluate the trained policy on the randomized-turning-ratio routes it never saw — this is your headline differentiation claim.

## Phase 6 — Stretch (only if Weeks 1–5 landed): 3-intersection corridor

- sumo-rl PettingZoo parallel API, independent PPO per light first; MAPPO only if that's stable. Each corridor training run is just another Modal job — same image, bigger `cpu=` and `timeout`.

---

## Artifact policy on Hugging Face (single source of truth)

| Path in repo | Contents | Pushed by | Cadence |
|---|---|---|---|
| `models/` | `ckpt_<steps>.zip`, `best.zip` per run_id | HFPushCallback / EvalCallback | every ~50k steps; best on improvement |
| `logs/` | TensorBoard event files, monitor CSVs | HFPushCallback | with each checkpoint push |
| `results/` | eval CSVs (agent + baselines) | evaluate.py | per eval run |
| `configs/` | net/route/sumocfg + train config JSON | manual on change | on change |
| `videos/` | before/after mp4 | manual | Phase 5 |

Every run gets a `run_id` (`{algo}-{scenario}-seed{n}-{date}`) used as the subfolder name and embedded in a `config.json` alongside the model — so any result is traceable to exact code (git SHA in config), network files, and hyperparameters.

## Risk register

| Risk | Mitigation |
|---|---|
| SUMO won't install cleanly in Modal image | Proven in Phase 2 before anything depends on it; fallback: SUMO's official Docker image as base (`modal.Image.from_registry`) |
| Modal run dies mid-training (timeout/preemption) | Idempotent resume from Volume/HF checkpoint; `--detach` runs |
| HF token leak | `.env` gitignored day 1; Modal Secret, not baked into image; fine-grained write token scoped to one repo |
| OSM cleanup drags past a week | Fall back to sumo-rl's bundled nets to keep RL work unblocked in parallel; swap the Sydney net in when ready |
| RL doesn't beat MaxPressure | Still reportable (honest negative result vs strong baseline); tune reward (diff-waiting-time is sumo-rl default and works), longer training via cheap Modal CPU hours |
| Modal CPU-hours cost | `train_debug` (8 CPU) for all smoke tests/eval, `train_remote` (20 CPU) only for real training runs; set a spend alert in the Modal dashboard. Colab Pro remains the fallback since `train.py` is Modal-agnostic |
| GPU underutilized (resolved, kept for reference) | Measured directly: a 16-env PPO run on an A100 showed 0% `nvidia-smi` utilization across five samples — SUMO's CPU-bound rollout collection never fed the GPU anything. Switched to CPU-only (`cpu=20`, `device="cpu"`) instead of guessing; re-check with `diagnose_vecenv` + `nvidia-smi` before ever re-enabling a GPU |
| Multi-agent instability (stretch) | Explicitly optional; single-intersection result is the graded core |

## Guardrails that make it "foolproof"

1. **`train.py` never knows about Modal.** It takes a config dict and paths; `modal_app.py` is a thin wrapper. You can always run everything locally or on Colab if Modal breaks.
2. **HF Hub is the only durable store.** Laptop, Modal Volume, and containers are all disposable; anything not on HF within 15 minutes of being produced doesn't exist.
3. **Baselines before RL, eval protocol frozen before tuning.** Prevents the classic trap of comparing a tuned agent against an untested baseline.
4. **One-command reproducibility:** `modal run modal_app.py::train --config configs/dqn_sydney.json` must recreate any reported number.
5. **Every phase has an exit criterion** — don't start the next phase until it's met.

## Week-by-week summary (10–12 week semester, 3 students)

| Weeks | Milestone |
|---|---|
| 1 | Repo + secrets + Modal smoke test writes to HF |
| 2 | Sanity DQN run on bundled net completes on Modal, resumes after kill |
| 2–3 | Sydney intersection imported, cleaned, validated in sumo-gui |
| 3–4 | Fixed-time + MaxPressure baselines logged |
| 4–5 | DQN + PPO trained (3 seeds each), first agent beats fixed-time |
| 5–6 | Robustness eval, before/after videos, Streamlit dashboard |
| 7–8 | Stretch corridor OR polish + report figures |
| 9+ | Report writing, demo rehearsal, HF repo made public |

Natural 3-way split: (A) simulation/map + baselines, (B) Modal/HF infra + training, (C) evaluation + dashboard + demo.
