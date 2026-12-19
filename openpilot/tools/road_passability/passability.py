#!/usr/bin/env python3
"""
Road passability map from openpilot drives.

Uses how well the driving model can locate the road (lane line visibility
and road edge certainty) together with GPS to build a
GeoJSON map of road segments. Segments where the model struggles to see
the road are flagged for a person to review: after a flood, landslide or
earthquake these are candidates for blocked or damaged roads.

This is a triage aid, not ground truth. A low score can also mean an
unmarked rural road, night, rain or a dirty windshield.
"""
import argparse
import json
import math
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from dataclasses import dataclass, field

# Road edge std (m) at or below which the edge counts as fully certain, and at or above which it counts as unknown.
# Calibrated on real modelV2 output of a normal drive (openpilot model replay, 400 frames): the better edge's std
# had median 0.81 m, 95th percentile 2.1 m and 99th percentile 2.4 m. One 20 s drive is a small sample; recheck on
# your own baseline drives.
EDGE_STD_GOOD = 1.0
EDGE_STD_BAD = 3.0

# The model's confidence class is not used: on that normal drive it was 'red' for 80% of frames, because it rates
# driving decisions, not road visibility.
GOOD_THRESHOLD = 0.65
POOR_THRESHOLD = 0.35
CLASS_COLORS = {"good": "#2e7d32", "degraded": "#f9a825", "poor": "#c62828"}

MIN_SPEED = 1.0          # m/s, frames slower than this are skipped (parked or creeping)
MAX_GPS_GAP = 2.0        # s, no position is interpolated across a longer gap
MAX_GPS_ACCURACY = 50.0  # m, fixes worse than this are dropped
EARTH_RADIUS = 6371000.0


@dataclass
class GpsFix:
  t: float  # seconds
  lat: float
  lon: float
  speed: float  # m/s


@dataclass
class ModelFrame:
  t: float  # seconds
  lane_line_probs: list[float]  # modelV2: 4 lines (left-left, left, right, right-right); legacy model: [left, right]
  road_edge_stds: list[float]  # modelV2: 2 edges (left, right); legacy model: [] (it did not predict road edges)
  confidence: int = -1  # modelV2 ConfidenceClass (0 red, 1 yellow, 2 green), -1 unknown; read, not scored


@dataclass
class Sample:
  t: float
  lat: float
  lon: float
  speed: float
  lane_visibility: float
  edge_certainty: float | None
  score: float


@dataclass
class Segment:
  samples: list[Sample] = field(default_factory=list)
  length_m: float = 0.0


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
  return max(lo, min(hi, x))


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dp, dl = p2 - p1, math.radians(lon2 - lon1)
  a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
  return 2 * EARTH_RADIUS * math.asin(math.sqrt(a))


def frame_scores(frame: ModelFrame) -> tuple[float, float | None, float]:
  """Returns (lane_visibility, edge_certainty, score) in [0, 1]; edge_certainty is None when the model has no road edges.

  The score is the better of the two: the road counts as visible when the model sees either the lane lines or a road
  edge. Lane lines alone are a poor signal, since on a normal drive they fade at intersections and on worn paint
  (a quarter of the real frames above had inner lane probability below 0.37), so a frame scores low only when the
  model can locate neither."""
  # the two lines bounding the ego lane are the ones that matter
  inner = frame.lane_line_probs[1:3] if len(frame.lane_line_probs) >= 3 else frame.lane_line_probs
  lane_visibility = clip(max(inner, default=0.0))

  # the better of the two edges; one visible edge is enough to know where the road is
  edge_certainty = None
  if frame.road_edge_stds:
    edge_certainty = clip((EDGE_STD_BAD - min(frame.road_edge_stds)) / (EDGE_STD_BAD - EDGE_STD_GOOD))
  return lane_visibility, edge_certainty, max(lane_visibility, edge_certainty or 0.0)


def classify(score: float) -> str:
  if score >= GOOD_THRESHOLD:
    return "good"
  if score >= POOR_THRESHOLD:
    return "degraded"
  return "poor"


def interpolate_fix(fixes: list[GpsFix], t: float, start: int) -> tuple[GpsFix | None, int]:
  """Position at time t, linearly interpolated between bracketing fixes. fixes must be sorted by time.
  start is a search hint; returns the hint to use for the next (later) t."""
  i = start
  while i + 1 < len(fixes) and fixes[i + 1].t <= t:
    i += 1
  if i + 1 >= len(fixes) or fixes[i].t > t:
    return None, i
  a, b = fixes[i], fixes[i + 1]
  if b.t - a.t > MAX_GPS_GAP:
    return None, i
  f = (t - a.t) / (b.t - a.t) if b.t > a.t else 0.0
  return GpsFix(t, a.lat + f * (b.lat - a.lat), a.lon + f * (b.lon - a.lon), a.speed + f * (b.speed - a.speed)), i


def build_samples(frames: Iterable[ModelFrame], fixes: Iterable[GpsFix]) -> list[Sample]:
  fixes = sorted(fixes, key=lambda g: g.t)
  samples = []
  hint = 0
  for frame in sorted(frames, key=lambda m: m.t):
    pos, hint = interpolate_fix(fixes, frame.t, hint)
    if pos is None or pos.speed < MIN_SPEED:
      continue
    lane, edge, score = frame_scores(frame)
    samples.append(Sample(frame.t, pos.lat, pos.lon, pos.speed, lane, edge, score))
  return samples


def segment_samples(samples: list[Sample], segment_m: float) -> list[Segment]:
  """Cuts the drive into pieces of about segment_m meters, also cutting where the GPS track has a gap."""
  segments: list[Segment] = []
  cur = Segment()
  for s in samples:
    if cur.samples:
      prev = cur.samples[-1]
      if s.t - prev.t > MAX_GPS_GAP:
        segments.append(cur)
        cur = Segment()
      else:
        cur.length_m += haversine(prev.lat, prev.lon, s.lat, s.lon)
    cur.samples.append(s)
    if cur.length_m >= segment_m:
      segments.append(cur)
      # the next segment starts where this one ends, so the line on the map has no gaps
      cur = Segment(samples=[s])
  if len(cur.samples) > 1:
    segments.append(cur)
  return [seg for seg in segments if len(seg.samples) > 1]


def mean(xs: Iterable[float | None]) -> float | None:
  xs = [x for x in xs if x is not None]
  return sum(xs) / len(xs) if xs else None


def _r(x: float | None, n: int) -> float | None:
  return None if x is None else round(x, n)


def iso_utc(utc_s: float | None) -> str | None:
  return None if utc_s is None else datetime.fromtimestamp(utc_s, UTC).isoformat(timespec='seconds').replace('+00:00', 'Z')


def to_geojson(segments: list[Segment], max_points: int = 50, to_utc: Callable[[float], float | None] | None = None) -> dict:
  features = []
  for seg in segments:
    pts = seg.samples
    step = max(1, math.ceil(len(pts) / max_points))
    coords = [[round(p.lon, 7), round(p.lat, 7)] for p in pts[::step]]
    if pts[::step][-1] is not pts[-1]:
      coords.append([round(pts[-1].lon, 7), round(pts[-1].lat, 7)])
    # the 10th percentile score, so a short bad patch isn't averaged away
    scores = sorted(p.score for p in pts)
    p10 = scores[int(0.1 * (len(scores) - 1))]
    cls = classify(p10)
    features.append({
      "type": "Feature",
      "geometry": {"type": "LineString", "coordinates": coords},
      "properties": {
        "class": cls,
        "score": round(p10, 3),
        "mean_score": _r(mean(scores), 3),
        "lane_visibility": _r(mean(p.lane_visibility for p in pts), 3),
        "edge_certainty": _r(mean(p.edge_certainty for p in pts), 3),
        "mean_speed_mps": _r(mean(p.speed for p in pts), 2),
        "length_m": round(seg.length_m, 1),
        "samples": len(pts),
        "t_start": round(pts[0].t, 2),
        "t_end": round(pts[-1].t, 2),
        # t_start/t_end are device log time; these are UTC from GNSS time, None when there was no usable GNSS time
        "utc_start": iso_utc(to_utc(pts[0].t)) if to_utc else None,
        "utc_end": iso_utc(to_utc(pts[-1].t)) if to_utc else None,
        # simplestyle properties, so geojson.io and similar viewers color the line
        "stroke": CLASS_COLORS[cls],
        "stroke-width": 4,
      },
    })
  return {"type": "FeatureCollection", "features": features}


def summarize(geojson: dict) -> dict[str, float]:
  totals = dict.fromkeys(CLASS_COLORS, 0.0)
  for f in geojson["features"]:
    totals[f["properties"]["class"]] += f["properties"]["length_m"]
  return totals


def read_openpilot_log(identifier: str) -> tuple[list[ModelFrame], list[GpsFix], Callable[[float], float | None]]:
  """Reads modelV2 and GPS messages from an openpilot route, segment or log file.

  Returns the model frames, the usable GPS fixes and a function mapping log time (s) to UTC (s) fitted from GNSS time.
  GPS goes through the OSINT toolkit's per-source normalization, which knows that Qualcomm fixes carry no
  horizontalAccuracy and checks hasFix and impossible jumps.
  """
  from openpilot.tools.lib.logreader import LogReader
  from openpilot.tools.osint.common import gnss, timebase

  frames, legacy, raw_fixes = [], [], {"gpsLocationExternal": [], "gpsLocation": []}
  for msg in LogReader(identifier):
    which = msg.which()
    if which == "modelV2":
      m = msg.modelV2
      frames.append(ModelFrame(msg.logMonoTime * 1e-9, list(m.laneLineProbs), list(m.roadEdgeStds), m.confidence.raw))
    elif which == "model":
      # the pre-2020 driving model: left and right lane probabilities, no road edges
      m = msg.model
      legacy.append(ModelFrame(msg.logMonoTime * 1e-9, [m.leftLane.prob, m.rightLane.prob], []))
    elif which in raw_fixes:
      raw_fixes[which].append(gnss.normalize(which, msg.logMonoTime, getattr(msg, which)))

  # the external receiver is the better one when a device has both and it has usable fixes
  kept, drops = [], {}
  for service in ("gpsLocationExternal", "gpsLocation"):
    # 2018 receivers never set hasFix: their fixes are judged by evidence (accuracy, satellites, neighbours)
    judged = gnss.apply_fix_evidence(sorted(raw_fixes[service], key=lambda f: f.mono_s))
    kept, drops = gnss.filter_fixes(judged, max_h_acc=MAX_GPS_ACCURACY)
    if kept:
      break
  if any(drops.values()):
    print(f"{identifier}: dropped GPS fixes {drops}")
  if not frames and legacy:
    print(f"{identifier}: using the legacy driving model (lane lines only, no road edges)")
    frames = legacy
  if not frames:
    print(f"{identifier}: WARNING no modelV2 messages. They are only in rlogs, not qlogs; pass rlog files.")
  tb = timebase.fit_timebase(kept)
  return frames, [GpsFix(f.mono_s, f.lat, f.lon, f.speed) for f in kept], tb.utc


def read_samples_json(path: str) -> tuple[list[ModelFrame], list[GpsFix]]:
  """Reads {"frames": [{t, lane_line_probs, road_edge_stds, confidence}], "gps": [{t, lat, lon, speed}]}."""
  with open(path) as f:
    data = json.load(f)
  frames = [ModelFrame(d["t"], d["lane_line_probs"], d["road_edge_stds"], d.get("confidence", -1)) for d in data["frames"]]
  fixes = [GpsFix(d["t"], d["lat"], d["lon"], d["speed"]) for d in data["gps"]]
  return frames, fixes


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description="Build a road passability GeoJSON map from openpilot drives.")
  parser.add_argument("logs", nargs="+", help="openpilot routes, segments or rlog/qlog files (or JSON files with --json)")
  parser.add_argument("-o", "--output", default="road_passability.geojson", help="output GeoJSON path")
  parser.add_argument("--segment-m", type=float, default=100.0, help="road segment length in meters")
  parser.add_argument("--json", action="store_true", help="inputs are JSON sample files instead of openpilot logs")
  args = parser.parse_args(argv)

  features = []
  for identifier in args.logs:
    if args.json:
      frames, fixes = read_samples_json(identifier)
      to_utc = None
    else:
      frames, fixes, to_utc = read_openpilot_log(identifier)
    samples = build_samples(frames, fixes)
    print(f"{identifier}: {len(frames)} model frames, {len(fixes)} GPS fixes, {len(samples)} usable samples")
    features += to_geojson(segment_samples(samples, args.segment_m), to_utc=to_utc)["features"]

  geojson = {"type": "FeatureCollection", "features": features}
  with open(args.output, "w") as f:
    json.dump(geojson, f)

  totals = summarize(geojson)
  print(f"wrote {len(features)} segments to {args.output}")
  for cls, length in totals.items():
    print(f"  {cls:>8}: {length / 1000:.2f} km")


if __name__ == "__main__":
  main()
