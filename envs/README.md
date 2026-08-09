# SUMO network and route files

These files ARE the experiment. A trained model is meaningless without the
exact network it was trained on, so everything here is committed to git and
mirrored to the Hugging Face repo under `configs/`.

## Expected layout (Phase 3)

```
envs/sydney/
├── sydney.net.xml      # cleaned network, exactly one traffic-light program
├── peak.rou.xml        # AM peak demand
├── offpeak.rou.xml     # off-peak demand
├── random.rou.xml      # randomised turning ratios -- the robustness test set
└── sydney.sumocfg      # ties net + routes together for sumo-gui
```

Until these exist, all configs point at `sumo-rl:single-intersection` (a net
bundled with the sumo-rl package) so training work is never blocked on the map.

## Building the Sydney network

1. Pick ONE well-behaved signalised 4-way intersection with clear lane
   markings in OpenStreetMap.
2. Extract it: `python $SUMO_HOME/tools/osmWebWizard.py` — draw a tight box
   around the single intersection.
3. Clean it in `netedit`. Check specifically:
   - lane counts match the real road
   - all turn connections exist and are plausible
   - exactly ONE traffic light program is defined (sumo-rl controls one `tls` id)
   - no disconnected edges
4. Validate before any RL: run the fixed-time plan for one simulated hour in
   `sumo-gui`. Traffic must flow with no teleport warnings and no permanent
   gridlock. This is the Phase 3 exit criterion.
5. Generate the randomised-turning-ratio routes with
   `$SUMO_HOME/tools/randomTrips.py` for the robustness evaluation.
