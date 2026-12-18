import itertools
import json

import pytest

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


def _write_rlog(path, gps_service="gpsLocation", source="qcomdiag", with_model=True, no_fix_every=0):
  from openpilot.cereal import log
  evts = []
  for i in range(400):
    t = 100 + i * 0.05
    if with_model:
      e = log.Event.new_message(logMonoTime=int(t * 1e9), valid=True)
      m = e.init("modelV2")
      good = i < 200
      m.laneLineProbs = [0.3, 0.9, 0.9, 0.3] if good else [0.0, 0.05, 0.05, 0.0]
      m.roadEdgeStds = [0.2, 0.3] if good else [2.0, 2.0]
      m.confidence = "green" if good else "red"
      evts.append(e)
    if i % 20 == 0:
      g = log.Event.new_message(logMonoTime=int(t * 1e9), valid=True)
      gg = g.init(gps_service)
      gg.latitude, gg.longitude, gg.speed = LAT0 + (t - 100) * 10 * DEG_PER_M, LON0, 10.0
      gg.source = source
      gg.hasFix = not (no_fix_every and (i // 20) % no_fix_every == 0)
      gg.flags = 1 if gg.hasFix else 0
      gg.unixTimestampMillis = int((1.7e9 + t) * 1000)
      gg.horizontalAccuracy = 0.0 if source == "qcomdiag" else 5.0  # qcomgpsd never sets it
      evts.append(g)
  path.write_bytes(b"".join(e.to_bytes() for e in evts))


def test_openpilot_log_qcom_gps_and_utc(tmp_path):
  pytest.importorskip("capnp")
  from openpilot.tools.road_passability.passability import read_openpilot_log
  rlog = tmp_path / "rlog"
  _write_rlog(rlog)
  frames, fixes, to_utc = read_openpilot_log(str(rlog))
  assert len(frames) == 400 and len(fixes) == 20
  assert abs(to_utc(105.0) - (1.7e9 + 105.0)) < 1.0

  out = tmp_path / "out.geojson"
  main([str(rlog), "-o", str(out), "--segment-m", "50"])
  feats = json.loads(out.read_text())["features"]
  assert {f["properties"]["class"] for f in feats} >= {"good", "poor"}
  assert all(f["properties"]["utc_start"].startswith("2023-11-14T") for f in feats)


def test_openpilot_log_drops_fixes_without_fix(tmp_path):
  pytest.importorskip("capnp")
  from openpilot.tools.road_passability.passability import read_openpilot_log
  rlog = tmp_path / "rlog"
  _write_rlog(rlog, gps_service="gpsLocationExternal", source="ublox", no_fix_every=2)
  _, fixes, _ = read_openpilot_log(str(rlog))
  assert len(fixes) == 10


def test_openpilot_log_without_model_warns(tmp_path, capsys):
  pytest.importorskip("capnp")
  from openpilot.tools.road_passability.passability import read_openpilot_log
  rlog = tmp_path / "rlog"
  _write_rlog(rlog, with_model=False)
  frames, _, _ = read_openpilot_log(str(rlog))
  assert frames == []
  assert "no modelV2" in capsys.readouterr().out
