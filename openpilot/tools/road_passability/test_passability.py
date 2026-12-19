"""Tests on real recordings only (openpilot/tools/osint/common/realdata.py): no generated drives.

- model_events: real modelV2 output of a normal drive (openpilot model replay, 20 s, no GPS)
- c2k19_route: real 2018 comma2k19 segment, San Francisco, legacy driving model + u-blox GPS
- ci_route_a / ci_route_b: real 2021 drives with GPS but no driving model output
"""
import itertools
import json

import pytest

from openpilot.tools.osint.common import realdata
from openpilot.tools.road_passability.passability import (
  EDGE_STD_GOOD, GOOD_THRESHOLD, MAX_GPS_GAP, ModelFrame, build_samples, classify, frame_scores, haversine, main, read_openpilot_log,
  segment_samples, summarize, to_geojson,
)


def _modelv2_frames(model_events):
  return [ModelFrame(e.logMonoTime * 1e-9, list(e.modelV2.laneLineProbs), list(e.modelV2.roadEdgeStds), e.modelV2.confidence.raw)
          for e in model_events if e.which() == "modelV2"]


@pytest.fixture(scope="module")
def c2k19(_c2k19_master):
  rlog = next(_c2k19_master.rglob("rlog.bz2"))
  frames, fixes, to_utc = read_openpilot_log(str(rlog))
  return rlog, frames, fixes, to_utc


def test_normal_real_drive_scores_good(model_events):
  frames = _modelv2_frames(model_events)
  assert len(frames) == 400
  scores = [frame_scores(f) for f in frames]
  for lane, edge, score in scores:
    assert 0.0 <= lane <= 1.0 and 0.0 <= edge <= 1.0 and 0.0 <= score <= 1.0
  # a normal road: the thresholds were calibrated so that this drive is classed good throughout
  assert sum(classify(s) == "good" for _, _, s in scores) / len(scores) >= 0.99


def test_faded_lane_lines_alone_do_not_flag_a_real_road(model_events):
  # real frames where the lane lines faded (e.g. intersections) but a road edge was located to within EDGE_STD_GOOD
  faded = [f for f in _modelv2_frames(model_events) if max(f.lane_line_probs[1:3]) < 0.37 and min(f.road_edge_stds) <= EDGE_STD_GOOD]
  assert len(faded) > 20
  for f in faded:
    lane, edge, score = frame_scores(f)
    assert lane < 0.37 and edge == 1.0 and score >= GOOD_THRESHOLD


def test_model_confidence_class_is_not_scored(model_events):
  # the confidence class is 'red' on most frames of this normal drive, so it must not lower the score
  frames = _modelv2_frames(model_events)
  red = [f for f in frames if f.confidence == 0]
  assert len(red) > 0.7 * len(frames)
  assert all(classify(frame_scores(f)[2]) == "good" for f in red)


def test_legacy_model_and_gps_from_a_real_2018_drive(c2k19):
  _, frames, fixes, to_utc = c2k19
  # the legacy model has lane lines but no road edges
  assert len(frames) == 1200 and all(f.road_edge_stds == [] for f in frames)
  assert frame_scores(frames[0])[1] is None
  # u-blox at ~10 Hz over the one-minute segment, even though 2018 logs never set hasFix
  assert len(fixes) > 500
  assert all(37.6 < f.lat < 37.8 and -122.6 < f.lon < -122.4 for f in fixes)  # San Francisco
  utc = to_utc(frames[600].t)
  assert utc is not None and json.dumps(utc)  # GNSS-fitted
  from datetime import UTC, datetime
  assert datetime.fromtimestamp(utc, UTC).date().isoformat() == "2018-08-02"


def test_real_track_length_matches_receiver_speed(c2k19):
  # positions and Doppler speed are separate u-blox measurements; the path length from positions must match the
  # integral of speed over time
  _, _, fixes, _ = c2k19
  dist = sum(haversine(a.lat, a.lon, b.lat, b.lon) for a, b in itertools.pairwise(fixes))
  integ = sum((b.t - a.t) * (a.speed + b.speed) / 2 for a, b in itertools.pairwise(fixes))
  assert integ > 300
  assert abs(dist - integ) / integ < 0.03


def test_real_drive_map(c2k19, tmp_path):
  rlog, frames, fixes, to_utc = c2k19
  segments = segment_samples(build_samples(frames, fixes), 100.0)
  assert len(segments) >= 3
  # a piece ends either at ~100 m, and then the next starts on its last sample so the map line has no gap, or at a GPS gap
  for a, b in itertools.pairwise(segments):
    if a.samples[-1] is b.samples[0]:
      assert 100.0 <= a.length_m < 120.0
    else:
      assert b.samples[0].t - a.samples[-1].t > MAX_GPS_GAP
  assert sum(a.samples[-1] is b.samples[0] for a, b in itertools.pairwise(segments)) >= 3
  geojson = to_geojson(segments, to_utc=to_utc)
  for f in geojson["features"]:
    p = f["properties"]
    assert f["geometry"]["type"] == "LineString" and len(f["geometry"]["coordinates"]) >= 2
    assert p["edge_certainty"] is None  # legacy model
    assert p["utc_start"].startswith("2018-08-02T") and p["utc_start"] <= p["utc_end"]
    assert p["stroke"] and p["class"] in ("good", "degraded", "poor")
  # the CLI gives the same map
  out = tmp_path / "out.geojson"
  main([str(rlog), "-o", str(out)])
  assert json.loads(out.read_text()) == json.loads(json.dumps(geojson))
  assert sum(summarize(geojson).values()) == pytest.approx(sum(s.length_m for s in segments), abs=1.0)


def test_gps_outage_splits_the_map(c2k19, tmp_path):
  # a copy of the real log with 10 s of GPS removed, as in a tunnel
  rlog = c2k19[0]
  events = realdata.load_events(rlog)
  t0 = min(e.logMonoTime for e in events) / 1e9
  cut = realdata.drop_events(events, lambda e: e.which() in ("gpsLocationExternal", "gpsLocation")
                                              and t0 + 20 <= e.logMonoTime / 1e9 < t0 + 30)
  path = realdata.write_events(tmp_path / "rlog.bz2", cut)
  frames, fixes, _ = read_openpilot_log(str(path))
  samples = build_samples(frames, fixes)
  assert not any(t0 + 21 < s.t < t0 + 29 for s in samples)
  # the outage cuts the track: no piece spans it
  for seg in segment_samples(samples, 10_000.0):
    assert not (seg.samples[0].t < t0 + 20 and seg.samples[-1].t > t0 + 30)


def test_real_drive_without_driving_model_output(ci_route_a, capsys):
  rlog = next(ci_route_a.rglob("rlog.zst"))
  frames, fixes, to_utc = read_openpilot_log(str(rlog))
  assert frames == [] and "no modelV2" in capsys.readouterr().out
  assert len(fixes) > 500 and to_utc(fixes[0].t) is not None


def test_real_fixes_without_a_fix_are_rejected(ci_route_b):
  # drive B starts before the receiver has a fix: those reports must never reach the map
  rlog = next(ci_route_b.rglob("rlog.zst"))
  _, fixes, _ = read_openpilot_log(str(rlog))
  raw = [g for _, g in realdata.gps_events(realdata.load_events(rlog))]
  with_fix = [g for g in raw if g.hasFix]
  assert 0 < len(fixes) <= len(with_fix) < len(raw)


def test_json_input_matches_log_input(c2k19, tmp_path):
  # the --json format, filled from the real drive, gives the same map as reading the log
  rlog, frames, fixes, _ = c2k19
  src = tmp_path / "drive.json"
  src.write_text(json.dumps({
    "frames": [{"t": f.t, "lane_line_probs": f.lane_line_probs, "road_edge_stds": f.road_edge_stds} for f in frames],
    "gps": [{"t": g.t, "lat": g.lat, "lon": g.lon, "speed": g.speed} for g in fixes],
  }))
  out_json, out_log = tmp_path / "a.geojson", tmp_path / "b.geojson"
  main(["--json", str(src), "-o", str(out_json)])
  main([str(rlog), "-o", str(out_log)])

  def strip(d):
    return [{k: v for k, v in f["properties"].items() if not k.startswith("utc_")} for f in d["features"]]
  assert strip(json.loads(out_json.read_text())) == strip(json.loads(out_log.read_text()))
