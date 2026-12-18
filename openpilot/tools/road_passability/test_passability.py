import itertools
import json

from openpilot.tools.road_passability.passability import (
  GpsFix, ModelFrame, build_samples, classify, frame_scores, haversine, main, segment_samples, summarize, to_geojson,
)

GOOD = {"lane_line_probs": [0.3, 0.95, 0.95, 0.3], "road_edge_stds": [0.2, 0.25], "confidence": 2}
POOR = {"lane_line_probs": [0.0, 0.05, 0.1, 0.0], "road_edge_stds": [1.8, 2.0], "confidence": 0}

LAT0, LON0 = 34.0, 36.0
DEG_PER_M = 1 / 111195.0  # degrees of latitude per meter


def synthetic_drive(speed=10.0, hz=20, bad_from_m=500.0, bad_to_m=800.0, total_m=1300.0):
  """Straight drive due north at constant speed, with a stretch where the model can't see the road."""
  frames, fixes = [], []
  n = int(total_m / speed * hz)
  for i in range(n + 1):
    t = i / hz
    dist = speed * t
    if i % hz == 0:  # 1 Hz GPS
      fixes.append(GpsFix(t, LAT0 + dist * DEG_PER_M, LON0, speed))
    quality = POOR if bad_from_m <= dist < bad_to_m else GOOD
    frames.append(ModelFrame(t, **quality))
  return frames, fixes


def test_frame_scores_bounds():
  assert classify(frame_scores(ModelFrame(0, **GOOD))[3]) == "good"
  assert classify(frame_scores(ModelFrame(0, **POOR))[3]) == "poor"
  for parts in (frame_scores(ModelFrame(0, **GOOD)), frame_scores(ModelFrame(0, **POOR))):
    assert all(0.0 <= p <= 1.0 for p in parts)


def test_one_visible_edge_is_enough():
  _, edge, _, _ = frame_scores(ModelFrame(0, [0, 0, 0, 0], [0.2, 5.0], 1))
  assert edge == 1.0


def test_haversine():
  assert abs(haversine(LAT0, LON0, LAT0 + 1000 * DEG_PER_M, LON0) - 1000) < 1


def test_bad_stretch_is_flagged():
  frames, fixes = synthetic_drive()
  segments = segment_samples(build_samples(frames, fixes), 100.0)
  geojson = to_geojson(segments)
  totals = summarize(geojson)
  assert 250 < totals["poor"] < 400
  assert totals["good"] > 800
  # the poor segments are where the bad stretch was
  for f in geojson["features"]:
    if f["properties"]["class"] == "poor":
      lat = f["geometry"]["coordinates"][0][1]
      assert 450 < (lat - LAT0) / DEG_PER_M < 850


def test_segments_are_contiguous_and_sized():
  frames, fixes = synthetic_drive()
  segments = segment_samples(build_samples(frames, fixes), 100.0)
  for a, b in itertools.pairwise(segments):
    assert a.samples[-1] is b.samples[0]
  assert all(seg.length_m < 110 for seg in segments)


def test_stationary_frames_skipped():
  frames, fixes = synthetic_drive(speed=0.5, total_m=50)
  assert build_samples(frames, fixes) == []


def test_gps_gap_breaks_track():
  frames, fixes = synthetic_drive(total_m=400)
  fixes = [g for g in fixes if not 10 <= g.t < 20]  # 10 s outage
  samples = build_samples(frames, fixes)
  assert not any(10 < s.t < 19 for s in samples)
  segments = segment_samples(samples, 1000.0)
  assert len(segments) == 2


def test_cli_json(tmp_path):
  frames, fixes = synthetic_drive()
  src = tmp_path / "drive.json"
  src.write_text(json.dumps({
    "frames": [{"t": f.t, "lane_line_probs": f.lane_line_probs, "road_edge_stds": f.road_edge_stds, "confidence": f.confidence} for f in frames],
    "gps": [{"t": g.t, "lat": g.lat, "lon": g.lon, "speed": g.speed} for g in fixes],
  }))
  out = tmp_path / "out.geojson"
  main(["--json", str(src), "-o", str(out)])
  geojson = json.loads(out.read_text())
  assert geojson["type"] == "FeatureCollection"
  assert {f["properties"]["class"] for f in geojson["features"]} >= {"good", "poor"}
  assert all(f["geometry"]["type"] == "LineString" for f in geojson["features"])
