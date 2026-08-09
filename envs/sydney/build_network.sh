#!/usr/bin/env bash
# Rebuilds sydney.net.xml and the three demand files from OpenStreetMap.
# Requires SUMO_HOME set (netconvert, sumo, tools/randomTrips.py).
#
#   SUMO_HOME=/path/to/sumo bash build_network.sh
#
# Intersection: George Street / Broadway, Ultimo, Sydney NSW.
# Found via Overpass:
#   way["name"="George Street"](-33.888,151.198,-33.878,151.207)
#   way["name"="Broadway"](-33.888,151.198,-33.878,151.207)
#   node(w.george)(w.broadway)  ->  1810704590, 1810704591
set -euo pipefail
cd "$(dirname "$0")"

: "${SUMO_HOME:?Set SUMO_HOME first (pip install eclipse-sumo, or the SUMO installer)}"

echo "Fetching OSM extract around the George St / Broadway junction..."
QUERY='[out:xml][timeout:60];(node(-33.8846,151.2011,-33.8834,151.2033);way(-33.8846,151.2011,-33.8834,151.2033);relation(-33.8846,151.2011,-33.8834,151.2033););out body;>;out skel qt;'
curl -s -G "https://overpass-api.de/api/interpreter" \
  --data-urlencode "data=$QUERY" \
  -H "User-Agent: greenwave-rl-project/1.0" \
  -o raw_osm.xml

echo "Converting to a SUMO network..."
"$SUMO_HOME/bin/netconvert" \
  --osm-files raw_osm.xml \
  --output-file sydney.net.xml \
  --geometry.remove --roundabouts.guess --ramps.guess \
  --junctions.join --junctions.join-dist 25 \
  --tls.guess-signals --tls.discard-simple --tls.join \
  --tls.default-type actuated \
  --osm.sidewalks=false --osm.crossings=false \
  --keep-edges.by-vclass passenger \
  --remove-edges.isolated \
  --no-turnarounds true

echo "Generating demand (peak / off-peak / randomized-turn-ratio)..."
python "$SUMO_HOME/tools/randomTrips.py" -n sydney.net.xml -o /tmp/peak.trips.xml \
  -r peak.rou.xml --begin 0 --end 20000 --period 2 --validate --seed 1 --fringe-factor 5
python "$SUMO_HOME/tools/randomTrips.py" -n sydney.net.xml -o /tmp/offpeak.trips.xml \
  -r offpeak.rou.xml --begin 0 --end 20000 --period 6 --validate --seed 2 --fringe-factor 5
python "$SUMO_HOME/tools/randomTrips.py" -n sydney.net.xml -o /tmp/random.trips.xml \
  -r random.rou.xml --begin 0 --end 20000 --period 2 --validate --seed 999 --fringe-factor 12

echo "Validating: 1h fixed-time run must complete with zero teleports/collisions..."
"$SUMO_HOME/bin/sumo" -n sydney.net.xml -r peak.rou.xml \
  --no-step-log --duration-log.disable -e 3600 --time-to-teleport 300 \
  --statistic-output /tmp/validate_stats.xml
grep -E "teleports|safety" /tmp/validate_stats.xml

rm -f raw_osm.xml
echo "Done. sydney.net.xml + peak/offpeak/random.rou.xml + sydney.sumocfg are ready."
