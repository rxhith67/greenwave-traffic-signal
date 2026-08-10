# SUMO network and route files

These files ARE the experiment. A trained model is meaningless without the
exact network it was trained on, so everything here is committed to git and
mirrored to the Hugging Face repo under `configs/`.

## Sydney intersection (Phase 3 — done)

**George Street / Broadway, Ultimo, Sydney NSW** — a signalised junction near
Central/Railway Square. Imported from OpenStreetMap via the Overpass API and
`netconvert` (no GUI needed; `envs/sydney/build_network.sh` reproduces it from
scratch).

```
envs/sydney/
├── sydney.net.xml       # 32 edges, 1 tlLogic, imported + auto-cleaned
├── peak.rou.xml         # busy demand,   ~10000 vehicles over 20000s
├── offpeak.rou.xml      # sparse demand,  ~3300 vehicles over 20000s
├── random.rou.xml       # different seed + wider fringe-factor -> shifted
│                         # turn ratios; the robustness/held-out test set
├── sydney.sumocfg        # ties net + peak route together for sumo-gui
└── build_network.sh      # re-fetches OSM data and rebuilds all of the above
```

First OSM extract (bounding box around the whole Railway Square hub) produced
172 edges / 5 signals — too big for a single-intersection RL problem. Re-fetched
a tight ~120m box around the exact George St/Broadway junction nodes
(`1810704590`, `1810704591` from Overpass) instead: 32 edges, 1 `tlLogic`.

**Validation:** fixed-time plan run for one full simulated hour (peak demand,
`time-to-teleport=300`) completes with `teleports total="0"` and no gridlock:
1800/1820 vehicles inserted and cleared.

### Known defect: junction-internal collisions

The network produces a small number of real collisions (**8 per 1800 vehicles
at normal density; 27 at `--scale 2`**), all on the internal lanes of the
signalised junction.

**Cause (measured, after one wrong guess).** The first explanation here blamed
`--junctions.join-dist 25` for creating an oversized junction. That was tested
and is wrong: rebuilding with no junction joining at all still produced 5
collisions/hr, and `--junctions.join-dist 10` also gave 5.

What the collisions actually are: pairs of vehicles on *crossing paths inside
the junction* (e.g. both reported on `:1810704590_0_0` / `:1810704590_4_3`,
`stage=move`). Two connections leaving the same approach have internal paths
that intersect geometrically, because the lane-to-turn assignments inferred
from OSM don't match the real lane markings. SUMO treats connections from a
shared approach as non-conflicting, so nothing stops them.

The traffic-light program is NOT at fault -- conflicting movements never share
a green phase (verified against the phase states and the junction foe matrix).

**This was originally reported as "collisions=0", which was wrong.** SUMO does
not check collisions on junction-internal lanes unless explicitly asked, so
the default statistics report zero on a network that is producing them.
Always validate with:

```bash
sumo -n sydney.net.xml -r peak.rou.xml -e 3600 \
     --collision.check-junctions true --collision.action warn \
     --statistic-output stats.xml
```

**Does it invalidate the results?** No -- measured per controller over the same
hour of traffic, colliding-vehicle-steps were: fixed-time 4, max-pressure 2,
**RL agent 0**. The agent is not exploiting the defect to win; it is the
safest of the three. The defect affects the shared environment, not the
comparison. It is still worth disclosing in the report.

**Verified remedy, deliberately not applied.** Re-importing with
`--no-internal-links true` gives **0 collisions/hr** (tested). It removes the
junction's internal lanes so vehicles cross instantly instead of traversing
the box, which makes the collisions impossible by construction. Not applied
because:

- it is a *simplification*, not more realism -- it trades rare collisions for
  no junction-traversal dynamics at all;
- it changes the environment, so all 6 trained models and every evaluation
  result would have to be regenerated (~2-3 h);
- the defect is shared by all controllers and the RL agent already causes
  none of the collisions on the current network.

To apply it later, add `--no-internal-links true` to the netconvert call in
`build_network.sh`, then retrain and re-evaluate from scratch.

Fixing it *properly* (rather than by simplification) means correcting the
lane-to-turn connections in `netedit` so the internal paths stop crossing.

If a different real intersection is ever needed, re-run
`envs/sydney/build_network.sh` after editing the Overpass bounding box and the
`--period`/`--seed` values for demand — it regenerates everything above from
scratch.

## Bundled fallback

`configs/dqn_smoke.json` still points at `sumo-rl:single-intersection` (a net
bundled with the sumo-rl package), used for cheap Modal smoke tests and CI-style
sanity runs so training work is never blocked on the Sydney map. The real
configs (`configs/dqn_sydney.json`, `configs/ppo_sydney.json`) point at
`envs/sydney/sydney.net.xml` + `peak.rou.xml`.

## Notes for netedit cleanup (if the map needs manual fixes)

The auto-generated network validated cleanly, so no manual `netedit` pass was
required. If a future re-import needs one, check specifically:
- lane counts match the real road
- all turn connections exist and are plausible
- exactly ONE traffic light program is defined (sumo-rl controls one `tls` id)
- no disconnected edges
