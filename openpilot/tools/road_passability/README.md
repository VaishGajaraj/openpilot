# road_passability

Builds a map of how well openpilot's driving model can see the road, from ordinary drives. After a flood, landslide or earthquake, stretches where the model suddenly can't find lanes or road edges are good candidates for damaged or blocked roads. The output is a GeoJSON file that aid and logistics teams can open in any map tool.

This is a **triage aid, not ground truth**. A low score can also mean an unmarked rural road, night, heavy rain or a dirty windshield. Compare against earlier drives of the same road, and have a person check flagged segments before routing around them.

## How it scores

For each driving-model frame it measures, each in [0, 1]:

| Signal | Source |
|---|---|
| Lane visibility | highest probability of the two lines bounding the ego lane (`modelV2.laneLineProbs[1:3]`; on pre-2020 logs the legacy `model.leftLane.prob` / `rightLane.prob`) |
| Edge certainty | the more certain road edge (`modelV2.roadEdgeStds`): 1.0 m or less counts as 1, 3.0 m or more as 0. Legacy models have no road edges. |

The frame score is the **better** of the two: the road counts as visible if the model can locate either the lane lines or a road edge, and a frame scores low only when it can locate neither. Lane lines alone are a poor signal: on a normal real drive they faded below 0.37 on a quarter of the frames (intersections, worn paint). The model's `confidence` class is not used: on that same drive it was `red` for 80% of frames, because it rates driving decisions, not road visibility.

The thresholds were calibrated on real `modelV2` output of one normal 20 s drive (better edge std: median 0.81 m, 95th percentile 2.1 m), where every frame scores at least 0.92. That is a small sample: before relying on the map, run it on normal drives of your own roads to set a baseline.

Frames are placed on the map by interpolating GPS (`gpsLocationExternal`, falling back to `gpsLocation`). GPS goes through the [OSINT toolkit](../osint)'s normalization: fixes without `hasFix`, with impossible jumps, or worse than 50 m are dropped (Qualcomm fixes report no accuracy, so that filter can't apply to them). Frames below 1 m/s and GPS gaps over 2 s are skipped. The drive is cut into ~100 m segments, and each segment is classed by its 10th-percentile score, so a short bad patch isn't averaged away: **good** ≥ 0.65, **degraded** ≥ 0.35, **poor** below that.

## Usage

`modelV2` is only in **rlogs**, not qlogs; with qlogs the tool warns and the map is empty. Pre-2020 rlogs use the legacy model, which has lane lines but no road edges, so their scores are less informative.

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

The tests use only real recordings: a 2018 comma2k19 segment (legacy model and u-blox GPS), two 2021 drives with GPS, and real `modelV2` output from openpilot's model replay. They're downloaded once and checked against pinned SHA-256 hashes; see `openpilot/tools/osint/common/realdata.py`. No real recording has both model output and a stop, so the low-speed filter isn't tested end to end.
