# road_passability

Builds a map of how well openpilot's driving model can see the road, from ordinary drives. After a flood, landslide or earthquake, stretches where the model suddenly can't find lanes or road edges are good candidates for damaged or blocked roads. The output is a GeoJSON file that aid and logistics teams can open in any map tool.

This is a **triage aid, not ground truth**. A low score can also mean an unmarked rural road, night, heavy rain or a dirty windshield. Compare against earlier drives of the same road, and have a person check flagged segments before routing around them.

## How it scores

For each `modelV2` frame it combines, each in [0, 1]:

| Signal | Source | Weight |
|---|---|---|
| Lane visibility | highest probability of the two lines bounding the ego lane (`laneLineProbs[1:3]`) | 0.4 |
| Edge certainty | the more certain road edge (`roadEdgeStds`): 0.3 m or less counts as 1, 1.5 m or more as 0 | 0.4 |
| Model confidence | `confidence`: green 1, yellow 0.5, red 0 | 0.2 |

Frames are placed on the map by interpolating GPS (`gpsLocationExternal`, falling back to `gpsLocation`). GPS goes through the [OSINT toolkit](../osint)'s normalization: fixes without `hasFix`, with impossible jumps, or worse than 50 m are dropped (Qualcomm fixes report no accuracy, so that filter can't apply to them). Frames below 1 m/s and GPS gaps over 2 s are skipped. The drive is cut into ~100 m segments, and each segment is classed by its 10th-percentile score, so a short bad patch isn't averaged away: **good** ≥ 0.65, **degraded** ≥ 0.35, **poor** below that.

## Usage

`modelV2` is only in **rlogs**, not qlogs; with qlogs the tool warns and the map is empty.

```bash
# local rlog files, e.g. copied from the device's /data/media/0/realdata
openpilot/tools/road_passability/passability.py realdata/*--*--*/rlog.zst -o roads.geojson

# a route name also works, but it downloads the logs from comma's servers
openpilot/tools/road_passability/passability.py "<dongle_id>/<route>" -o roads.geojson

# several drives into one map, with 50 m segments
openpilot/tools/road_passability/passability.py route1 route2 --segment-m 50

# without openpilot logs: JSON with "frames" and "gps" arrays (see read_samples_json)
openpilot/tools/road_passability/passability.py --json drive.json
```

Open the GeoJSON in [geojson.io](https://geojson.io), QGIS or uMap. Each line carries `stroke` colors (green, amber, red) and properties for the score, its parts, speed, length and time range. `utc_start` and `utc_end` are UTC from GNSS time, so reports from different drives and vehicles can be compared; `t_start` and `t_end` are device log time.

The GeoJSON has exact positions. Before sharing it publicly, remove sensitive places such as homes and shelters with `openpilot/tools/osint/redact.py geo roads.geojson --out-dir public --trim-m 500 --exclude LAT,LON,R`.

## Tests

```bash
pytest openpilot/tools/road_passability
```
