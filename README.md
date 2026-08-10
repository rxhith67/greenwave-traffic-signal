# GreenWave

Adaptive traffic signal control on a real Sydney intersection. SUMO + sumo-rl +
Stable-Baselines3, trained on Modal (A100), all artifacts stored on the
Hugging Face Hub.

See [`../GreenWave_Implementation_Plan.md`](../GreenWave_Implementation_Plan.md)
for the phase plan, exit criteria and risk register.

## Design rules

1. **`src/` never imports Modal.** `modal_app.py` is a thin wrapper. Everything
   runs locally or on Colab unchanged if Modal is unavailable.
2. **Hugging Face is the only durable store.** Laptops, containers and Modal
   Volumes are disposable.
3. **Training is idempotent.** A killed run resumes from its newest checkpoint
   (Modal Volume first, Hub second), so preemption costs minutes, not hours.
4. **Baselines before RL; evaluation protocol frozen before tuning.**
5. **A100 only for real training runs.** Smoke tests and evaluation use the
   CPU-only Modal functions.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # fill in HF_TOKEN and GREENWAVE_HF_REPO

modal setup
modal secret create greenwave-secrets \
    HF_TOKEN=hf_xxx GREENWAVE_HF_REPO=your-username/greenwave
```

Install SUMO locally too — you need `sumo-gui` for map cleanup (Phase 3) and
the before/after demo video (Phase 5). The Windows installer sets `SUMO_HOME`
automatically; alternatively `pip install eclipse-sumo==1.27.1` ships the
binaries without an installer — set `SUMO_HOME` to that package's directory
yourself (`python -c "import sumo,os;print(os.path.dirname(sumo.__file__))"`).

## Workflow

```bash
# Phase 2 — prove the image and the Hub write path (CPU, cheap)
modal run modal_app.py::smoke_test

# Short training run on the bundled net, no GPU billed
modal run modal_app.py::train_debug --config-path configs/dqn_smoke.json

# Real training on the A100, detached so a closed laptop cannot kill it
modal run --detach modal_app.py::train_remote --config-path configs/ppo_sydney.json

# Three seeds in parallel — the reason Modal beats Colab
modal run --detach modal_app.py::sweep --config configs/ppo_sydney.json --seeds 0,1,2

# Evaluation: all controllers, identical held-out seeds (CPU)
modal run modal_app.py::evaluate_remote --config-path configs/ppo_sydney.json

# Results panel, reads straight from the Hub
streamlit run dashboard/app.py
```

Everything also runs locally once SUMO is installed:

```bash
python -m src.train --config configs/dqn_smoke.json --no-hf
python -m src.evaluate --config configs/dqn_smoke.json \
    --controllers fixed-time max-pressure --episodes 3 --no-hf
```

## Artifact layout on the Hub

| Path | Contents |
|---|---|
| `models/<run_id>/` | `ckpt_<steps>.zip`, `best.zip`, `config.json` (incl. git SHA) |
| `logs/<run_id>/` | TensorBoard events, monitor CSVs |
| `results/<run_id>/` | `eval.csv`, `summary.csv` |
| `configs/` | SUMO net/route/sumocfg per scenario |
| `videos/` | before/after mp4 |

`run_id` is `{algo}-{scenario}-seed{n}-{date}`, so every reported number traces
back to exact code, network files and hyperparameters.

## Status

- [x] Phase 1 — repo, secrets, skeleton
- [x] Phase 2 — Modal image smoke test + resumable sanity run
- [x] Phase 3 — Sydney intersection (George St / Broadway) imported, validated
- [x] Phase 4 — PPO + DQN, 3 seeds each @ 1M steps; **both beat fixed-time and
      MaxPressure** on mean waiting time (PPO −16.8%, DQN −11.2%, 10 held-out
      episodes/seed)
- [x] Phase 5 — robustness eval on unseen turning ratios (PPO −14.9%, DQN
      −10.3%), dashboard verified against real data, replay script for the
      before/after demo
- [ ] Phase 6 — corridor stretch goal

## Results

| Controller | Peak (trained) | Random turn ratios (unseen) |
|---|---|---|
| PPO (3 seeds)  | **−16.8%** waiting time | **−14.9%** |
| DQN (3 seeds)  | **−11.2%** | **−10.3%** |
| MaxPressure    | +4.9% (worse than fixed-time) | +1.6% |

```bash
python -m src.collect_results                          # Phase 4 table
python -m src.collect_results --scenario sydney-random # Phase 5 robustness
```

Three caveats to carry into the report rather than paper over:

1. **Seed variance is large.** Seed 2 is weak for both algorithms (dqn-2 is
   effectively tied with fixed-time on the random routes). Pooled std is ~3x
   the baselines'. Report the mean *with* the per-seed spread; the dashboard's
   per-seed table exists for exactly this.
2. **Our MaxPressure loses to fixed-time**, contrary to the literature. That
   points at our phase/link-pressure mapping suiting this junction poorly, so
   the honest claim is "beats our MaxPressure implementation", not "beats
   MaxPressure".
3. **Throughput dips ~2-3% for every controller including MaxPressure** while
   waiting time improves — consistent with holding vehicles at the fringe.
   Acknowledge it; a marker will look for it.

## Demo (before / after)

Two sumo-gui windows on the *same* route seed, so the only variable is the
controller:

```bash
python -m src.replay --config configs/ppo_sydney.json --controller fixed-time --gui
python -m src.replay --config configs/ppo_sydney.json --controller rl-agent \
    --model hf:ppo-sydney-peak-seed0-2026-08-09 --gui
```

On the demo seed the gap looks larger (−39.8% waiting time) than the measured
10-episode average (−16.8%). Use the average as the claim and the demo purely
as the illustration.
- [ ] Phase 6 — corridor stretch goal
