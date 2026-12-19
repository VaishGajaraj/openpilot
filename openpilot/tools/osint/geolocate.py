#!/usr/bin/env python3
"""geolocate: put your own openpilot drive footage on the map.

Outputs are made to be compared, by a person, with satellite imagery, OSM and
other reports (Bellingcat-style geolocation):

  geolocate.py track ROUTE... -o PREFIX [--format gpx,kml,geojson] [--trim-start-m 0] [--trim-end-m 0]
                     [--exclude LAT,LON,R ...] [--exclude-last-gps R] [--max-h-acc 50] [--points] [--merge-window 10]
  geolocate.py bookmarks ROUTE... -o OUTDIR [--camera fcamera|qcamera|thumbnail] [--merge-window 10] [--no-stills]
                         [--exclude LAT,LON,R ...] [--exclude-last-gps R]
  geolocate.py frame ROUTE... (--frame SEG:IDX | --utc ISO) -o OUTDIR [--camera fcamera|qcamera] [--range-m 300] [--no-still]
  geolocate.py triangulate ROUTE... --pick SEG:IDX:U [--pick ...] -o landmark.geojson [--camera fcamera] [--pick-px-sigma 2]

track        time-stamped track as GPX, KML (gx:Track for the Google Earth time slider) and GeoJSON, with
             deterministic privacy trimming and exclusion zones.
bookmarks    one point (and still) per press of the bookmark button: field notes taken while driving.
frame        camera position, heading and field-of-view cone for one frame, as a KML PhotoOverlay that
             places the still in Google Earth, plus where the sun was relative to the camera.
triangulate  locate a landmark from bearings picked by hand (pixel columns) in several frames.

Every publishable file goes through the toolkit's identifier guard, so a dongle id, serial, GitHub user
or VIN can never be written. Output names come from the user and never include the route name.

This tool supports human judgment. It does no recognition of any kind: no faces, no licence plates, no
identification or tracking of people or vehicles.

Exit codes: 0 success; 2 no usable GPS, frame not found, or heading unknown for `frame` (the still is
still written, without a cone); 3 triangulation rejected.
"""
import argparse
import bisect
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
from dataclasses import dataclass, field

import numpy as np

from openpilot.tools.osint.common import TOOLKIT_VERSION, camera, evidence, export, frames, geo, gnss, logio, privacy, segments, solar, timebase

TOOL = 'geolocate'
TOOL_VERSION = f'{TOOLKIT_VERSION}+geolocate.1'

EXIT_OK = 0
EXIT_NO_DATA = 2
EXIT_TRIANGULATION = 3

# thresholds
SEG_GAP_S = 5.0
SEG_JUMP_M = 200.0
LONG_STOP_S = 600.0
STOP_SPEED_MPS = 0.5
ACC_GOOD_M = 10.0
ACC_WARN_M = 30.0
INTERP_MAX_GAP_S = 2.0
CAMERA_AZ_MIN_SPEED = 2.0
TURNING_RAD_S = 0.1
TURNING_WINDOW_S = 1.0
FRAME_UTC_TOL_S = 0.1
DEFAULT_CAM_HEIGHT_M = 1.22
CONE_ARC_POINTS = 8
SUN_RAY_M = 200.0
EDGE_FRAC = 0.15
THUMB_MAX_DT_S = 30.0
ASSUMED_OBSERVER_SIGMA_M = 5.0  # GNSS position error used when the receiver reports none (Qualcomm)
JPEG_SOI = b'\xff\xd8'

LIMITATIONS = [
  'course over ground is not vehicle yaw while turning or slipping; camera azimuth comes from the GNSS course',
  'camera calibration (extrinsicsCalibration) is good to about ±1°',
  'narrow-camera lens distortion is ignored, so bearings from picks near the image edges are worse',
  'GNSS position error (h_acc) adds directly to every position; GNSS is published 0.05-0.2 s after measurement, ' +
  'so positions lag by speed × latency along the track and frame times fitted from it can read early by that latency ' +
  '(inside the stated time uncertainty)',
  'the triangulation ellipse includes bearing, shared calibration and GNSS errors but not lens distortion or picking a ' +
  'different feature in different frames',
  'trimming the ends of a track does not hide the habitual shape of a route: publish only the window you need',
  'stills can show bystanders, vehicles and plates: review (and blur by hand) every still before publishing',
  'this tool does no recognition; identifying a place or landmark is a human judgment to verify against imagery',
]
ALTITUDE_NOTE = 'GPX <ele> is WGS84 ellipsoidal height from the receiver, not height above mean sea level; KML is clamped to ground'
BOOKMARK_CAVEAT = 'the location is where the button was pressed, usually after passing the feature; use speed and course to work back'
TURNING_CAVEAT = 'course over ground differs from vehicle yaw while turning'
FISHEYE_CAVEAT = 'wide camera is a fisheye lens modelled as a pinhole: angles are approximate, worse towards the edges'

BOOKMARK_HEADER = ['id', 'utc_iso', 'uncertainty_s', 'seg_num', 'frame_idx', 'lat', 'lon', 'h_acc_m', 'gps_source', 'speed_mps',
                   'course_deg', 'camera_azimuth_deg', 'still', 'still_sha256', 'video_sha256', 'note', 'still_source', 'still_offset_s']


def _warn(msg: str) -> None:
  print(f'warning: {msg}', file=sys.stderr)


def _finite(x) -> float | None:
  if x is None:
    return None
  x = float(x)
  return x if math.isfinite(x) else None


def _r(x, nd: int = 3):
  x = _finite(x)
  return None if x is None else round(x, nd)


# ---------------------------------------------------------------- shared inputs

@dataclass
class Context:
  route: segments.RouteFiles
  drive: logio.Drive
  tb: timebase.Timebase
  fixes: list[gnss.GpsFix]
  drops: dict[str, int]
  identifiers: list[str]
  video_hash_cache: dict[str, str] = field(default_factory=dict)
  video_size_cache: dict[str, tuple[int, int] | None] = field(default_factory=dict)

  @property
  def gps_source(self) -> str | None:
    return self.fixes[0].source if self.fixes else None

  def video_path(self, cam: str, seg_num: int) -> str | None:
    s = self.route.segment(seg_num)
    return None if s is None else s.files.get(cam)

  def video_size(self, path: str | None) -> tuple[int, int] | None:
    """Native (width, height) of a video, probed once per file."""
    if path is None:
      return None
    if path not in self.video_size_cache:
      info = frames.ffprobe_stream(path)
      self.video_size_cache[path] = (int(info['width']), int(info['height'])) if info.get('width') and info.get('height') else None
    return self.video_size_cache[path]

  def video_sha(self, path: str) -> str:
    if path not in self.video_hash_cache:
      self.video_hash_cache[path] = evidence.sha256_file(path)
    return self.video_hash_cache[path]


def _load_timebase(path: str) -> timebase.Timebase:
  with open(path, encoding='utf-8') as f:
    d = json.load(f)
  try:
    tb = timebase.Timebase.from_json(d.get('timebase', d))
  except (KeyError, TypeError, AttributeError) as e:
    raise ValueError(f'{path} is not a timebase.json (from chrono.py): {type(e).__name__} {e}') from None
  if tb.source != 'none' and not tb.pieces:
    # e.g. this tool's own still.json or track metadata, whose 'timebase' block is a summary without the fit: accepting
    # it would label every output 'gnss' with no time at all
    raise ValueError(f'{path} is not a timebase.json (from chrono.py): its timebase has no fitted pieces')
  return tb


def load_context(args, services: set[str], max_h_acc: float = gnss.MAX_H_ACC_M) -> Context:
  route = segments.resolve_inputs(args.route)
  drive = logio.load_drive(route, prefer=args.prefer, services=services | {'gps', 'clocks'})
  tb = _load_timebase(args.timebase) if getattr(args, 'timebase', None) else timebase.fit_timebase(drive.gps, drive.clocks)
  fixes, drops = gnss.filter_fixes(drive.gps, max_h_acc=max_h_acc)
  if getattr(args, 'timebase', None) and tb.source != 'none' and fixes:
    # a timebase.json from another drive (or another boot) would silently attach wrong times
    covered = sum(1 for f in fixes if tb.utc(f.mono_s) is not None)
    if covered < len(fixes):
      _warn(f'--timebase covers only {covered} of {len(fixes)} GPS fixes of this drive: is it the timebase of this route?')
    resid = [abs(tb.utc(f.mono_s) - f.utc_ms / 1000.0) for f in fixes if f.utc_ms is not None and tb.utc(f.mono_s) is not None]
    unc = _finite(tb.uncertainty_s)
    if resid and statistics.median(resid) > max(5 * unc if unc is not None else 1.0, 1.0):
      _warn(f'--timebase disagrees with this drive\'s GNSS time by {statistics.median(resid):.1f} s (median): is it the timebase of this route?')
  for s in drive.segments:
    if s.read.truncated:
      _warn(f'segment {s.seg_num} log is damaged or truncated ({s.read.parse_error or s.read.decompress_error or "incomplete"}); ' +
            'events after the damage are missing')
  if fixes and fixes[0].fix_basis == 'evidence':
    # 2018 logs (comma2k19) never set the receiver's fix flag: say how fixes were judged instead of hiding it
    _warn(f'{drive.gps_service} never logged a fix flag: fixes were judged by accuracy, satellites and agreement with ' +
          'their neighbours (gnss.apply_fix_evidence)')
  # route: 2018 logs have no initData, so the dongle id exists only in the folder and file names
  return Context(route, drive, tb, fixes, drops, privacy.collect_identifiers(drive.init, drive.car_vin, route=route))


def _timebase_meta(tb: timebase.Timebase) -> dict:
  return {'source': tb.source, 'uncertainty_s': _finite(tb.uncertainty_s), 'flags': list(tb.flags)}


def _gps_meta(ctx: Context) -> dict:
  """Which GPS stream was used and how its fixes were judged ('flag' from the receiver, or 'evidence' for logs that
  never set the flag)."""
  return {'service': ctx.drive.gps_service, 'source': ctx.gps_source, 'fix_basis': ctx.fixes[0].fix_basis if ctx.fixes else None,
          'n_logged': len(ctx.drive.gps), 'n_kept': len(ctx.fixes)}


def frame_time_uncertainty(tb: timebase.Timebase, ref: frames.FrameRef) -> float | None:
  """UTC uncertainty of a frame: the timebase's, combined with the frame-time fallback's (legacy logs with no
  timestampSof: ±0.05 s from the camera's end of frame, ±0.11 s from logMonoTime)."""
  u = _finite(tb.uncertainty_s)
  if u is None:
    return None
  return math.hypot(u, float(ref.time_unc_s or 0.0))


def _utc(tb: timebase.Timebase, mono_s: float) -> float | None:
  if tb.source == 'none':
    return None
  return tb.utc(mono_s)


def _iso(t: float | None) -> str | None:
  return None if t is None else timebase.iso_utc(t)


def mono_for_utc(tb: timebase.Timebase, utc_s: float) -> float | None:
  """Invert the timebase: mono = (utc - offset) / slope, using the piece whose UTC span holds utc_s (or the nearest, within 120 s)."""
  best, best_d = None, float('inf')
  for p in tb.pieces:
    if not (math.isfinite(p.slope) and p.slope > 0):
      continue
    m = (utc_s - p.offset_s) / p.slope
    if p.mono_start_s <= m <= p.mono_end_s:
      return m
    d = p.mono_start_s - m if m < p.mono_start_s else m - p.mono_end_s
    if d < best_d:
      best, best_d = m, d
  if best is None or best_d > timebase.MAX_EXTRAPOLATE_S:
    return None
  return best


def _latest(samples: list, mono_ns: int):
  """Most recent sample at or before mono_ns (else the first one)."""
  if not samples:
    return None
  i = bisect.bisect_right([c.mono for c in samples], mono_ns)
  return samples[i - 1] if i > 0 else samples[0]


def is_turning(motion: list, mono_s: float, window_s: float = TURNING_WINDOW_S, thresh: float = TURNING_RAD_S,
               gyro: list | None = None) -> bool | None:
  """True if |yaw rate| exceeds thresh within ±window_s, from deviceMotion (locationd), else from the raw gyro z axis
  (device frame, z down: yaw for a level device; 2018 logs such as comma2k19 have no deviceMotion). None without either."""
  return turning_at(motion, mono_s, window_s, thresh, gyro)[0]


def turning_at(motion: list, mono_s: float, window_s: float = TURNING_WINDOW_S, thresh: float = TURNING_RAD_S,
               gyro: list | None = None) -> tuple[bool | None, str | None]:
  """(turning, source) with source 'deviceMotion', 'gyro' or None (see is_turning)."""
  lo_ns, hi_ns = round((mono_s - window_s) * 1e9), round((mono_s + window_s) * 1e9)
  if motion:
    monos = [m.mono for m in motion]
    near = [m for m in motion[bisect.bisect_left(monos, lo_ns):bisect.bisect_right(monos, hi_ns)] if m.valid]
    if near:
      return any(abs(m.yaw_rate) > thresh for m in near), 'deviceMotion'
  if gyro:
    monos = [g.mono for g in gyro]
    near = gyro[bisect.bisect_left(monos, lo_ns):bisect.bisect_right(monos, hi_ns)]
    if near:
      return any(abs(g.z) > thresh for g in near), 'gyro'
  return None, None


def _write_json(path: str, obj, identifiers) -> None:
  data = json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False, default=str).encode('utf-8') + b'\n'
  export.write_guarded(path, data, identifiers)


def _write_still(rgb: np.ndarray, out_path: str, identifiers) -> None:
  """Encode without metadata in a private temp dir, then write through the identifier guard."""
  with tempfile.TemporaryDirectory() as td:
    tmp = os.path.join(td, 'still' + (os.path.splitext(out_path)[1] or '.jpg'))
    frames.encode_jpeg(rgb, tmp)
    with open(tmp, 'rb') as f:
      data = f.read()
  export.write_guarded(out_path, data, identifiers)


def frame_table(ctx: Context, cam: str) -> list[frames.FrameRef]:
  # camera_entries: 2018 logs index every camera in one EncodeIdx service, told apart by encoder type
  return frames.build_frame_table(frames.camera_entries(ctx.drive.encode, cam), cam)


def _frame_missing(table: list, cam: str, seg: int, idx: int) -> str:
  if not table:
    return f'frame {seg}:{idx} not found: this drive has no {cam} EncodeIdx (no video index was logged for that camera)'
  segs = sorted({f.seg_num for f in table})
  return f'frame {seg}:{idx} not found in the {cam} EncodeIdx (segments {segs[0]}-{segs[-1]}, ' + \
         f'frame indices 0-{max(f.frame_idx for f in table)})'


# ---------------------------------------------------------------- thumbnails (not in logio)

@dataclass(frozen=True)
class Thumb:
  mono_ns: int
  ts_ns: int
  frame_id: int
  data: bytes


def load_thumbnails(route: segments.RouteFiles, prefer: str) -> list[Thumb]:
  """JPEG thumbnail events (bytes starting FFD8) from every segment's log. Their encoding field usually reads 'unknown'."""
  out: list[Thumb] = []
  for _, path in route.log_paths(prefer):
    rr = logio.read_log(path)
    for mono, w, m in logio.iter_timed(rr.events):
      if w != 'thumbnail':
        continue
      try:
        data = bytes(m.thumbnail)
        ts = int(m.timestampEof)
        fid = int(m.frameId)
      except Exception:
        continue
      if data.startswith(JPEG_SOI):
        out.append(Thumb(mono, ts or mono, fid, data))
  out.sort(key=lambda t: t.ts_ns)
  return out


def nearest_thumb(thumbs: list[Thumb], mono_ns: int, max_dt_s: float = THUMB_MAX_DT_S) -> Thumb | None:
  if not thumbs:
    return None
  best = min(thumbs, key=lambda t: abs(t.ts_ns - mono_ns))
  return best if abs(best.ts_ns - mono_ns) <= max_dt_s * 1e9 else None


# ---------------------------------------------------------------- track

@dataclass(frozen=True)
class Zone:
  lat: float
  lon: float
  radius_m: float


def parse_zone(s: str) -> Zone:
  try:
    a, b, c = (float(x) for x in s.split(','))
  except ValueError:
    raise argparse.ArgumentTypeError(f'expected LAT,LON,R (metres), got {s!r}') from None
  # NaN compares False with everything: a NaN radius would silently exclude nothing
  if not all(math.isfinite(x) for x in (a, b, c)) or not (-90 <= a <= 90 and -180 <= b <= 180) or c <= 0:
    raise argparse.ArgumentTypeError(f'zone out of range: {s!r}')
  return Zone(a, b, c)


@dataclass
class PrivacyFilter:
  """Deterministic deletion (never random fuzzing, which averaging defeats)."""
  trim_start_m: float = 0.0
  trim_end_m: float = 0.0
  zones: list[Zone] = field(default_factory=list)
  last_gps_radius_m: float | None = None
  last_gps: tuple[float, float] | None = None
  total_m: float = 0.0
  start: tuple[float, float] | None = None
  end: tuple[float, float] | None = None

  def all_zones(self) -> list[tuple[float, float, float]]:
    z = [(x.lat, x.lon, x.radius_m) for x in self.zones]
    if self.last_gps is not None and self.last_gps_radius_m:
      z.append((self.last_gps[0], self.last_gps[1], self.last_gps_radius_m))
    return z

  def reason(self, lat: float, lon: float, cum_m: float | None) -> str | None:
    # Trimming is conservative: by distance travelled AND by straight-line distance from the first/last fix. GNSS jitter
    # inflates distance travelled, and a route can loop back past its start, so either test alone can leave points too close.
    if self.trim_start_m > 0 and ((cum_m is not None and cum_m < self.trim_start_m) or
                                  (self.start is not None and geo.haversine_m(lat, lon, *self.start) < self.trim_start_m)):
      return 'trim_start'
    if self.trim_end_m > 0 and ((cum_m is not None and cum_m > self.total_m - self.trim_end_m) or
                                (self.end is not None and geo.haversine_m(lat, lon, *self.end) < self.trim_end_m)):
      return 'trim_end'
    for z in self.zones:
      if geo.haversine_m(lat, lon, z.lat, z.lon) <= z.radius_m:
        return 'exclude_zone'
    if self.last_gps is not None and self.last_gps_radius_m and \
       geo.haversine_m(lat, lon, self.last_gps[0], self.last_gps[1]) <= self.last_gps_radius_m:
      return 'exclude_last_gps'
    return None

  def metadata(self) -> dict:
    # radii only: zone coordinates would reveal exactly what they protect
    return {'method': 'deterministic deletion', 'trim_rule': 'distance travelled or straight-line distance from the first/last fix',
            'trim_start_m': self.trim_start_m, 'trim_end_m': self.trim_end_m,
            'exclude_zone_radii_m': [z.radius_m for z in self.zones], 'exclude_last_gps_m': self.last_gps_radius_m,
            'last_gps_position_found': None if not self.last_gps_radius_m else self.last_gps is not None}


@dataclass
class TPoint:
  fix: gnss.GpsFix
  utc_s: float | None
  cum_m: float


def split_segments(points: list[TPoint], gap_s: float = SEG_GAP_S, jump_m: float = SEG_JUMP_M) -> list[list[TPoint]]:
  segs: list[list[TPoint]] = []
  for p in points:
    if segs:
      q = segs[-1][-1]
      if p.fix.mono_s - q.fix.mono_s > gap_s or geo.haversine_m(q.fix.lat, q.fix.lon, p.fix.lat, p.fix.lon) > jump_m:
        segs.append([p])
        continue
      segs[-1].append(p)
    else:
      segs.append([p])
  return segs


def apply_privacy(segs: list[list[TPoint]], pf: PrivacyFilter) -> tuple[list[list[TPoint]], dict[str, int]]:
  """Delete points; a deletion inside a segment splits it, so no line is drawn across a protected area."""
  counts = {'trim_start': 0, 'trim_end': 0, 'exclude_zone': 0, 'exclude_last_gps': 0}
  out: list[list[TPoint]] = []
  for seg in segs:
    cur: list[TPoint] = []
    for p in seg:
      r = pf.reason(p.fix.lat, p.fix.lon, p.cum_m)
      if r is None:
        cur.append(p)
        continue
      counts[r] += 1
      if cur:
        out.append(cur)
      cur = []
    if cur:
      out.append(cur)
  return out, counts


def long_stops(points: list[TPoint], min_s: float = LONG_STOP_S, speed: float = STOP_SPEED_MPS) -> list[tuple[float, float, float]]:
  """(lat, lon, duration_s) of every run of speed < `speed` lasting more than min_s."""
  out = []
  run: list[TPoint] = []

  def flush():
    if len(run) >= 2 and run[-1].fix.mono_s - run[0].fix.mono_s > min_s:
      out.append((float(np.mean([p.fix.lat for p in run])), float(np.mean([p.fix.lon for p in run])),
                  run[-1].fix.mono_s - run[0].fix.mono_s))

  for p in points:
    if p.fix.speed < speed:
      run.append(p)
    else:
      flush()
      run = []
  flush()
  return out


def acc_class(h_acc: float | None) -> str:
  if h_acc is None:
    return 'neutral'
  if h_acc <= ACC_GOOD_M:
    return 'good'
  if h_acc <= ACC_WARN_M:
    return 'warn'
  return 'bad'


def acc_runs(seg: list[TPoint]) -> list[tuple[str, list[TPoint]]]:
  """Consecutive runs of one accuracy class; each run also takes the next run's first point so the line stays continuous."""
  runs: list[tuple[str, list[TPoint]]] = []
  for p in seg:
    c = acc_class(p.fix.h_acc_m)
    if runs and runs[-1][0] == c:
      runs[-1][1].append(p)
    else:
      if runs:
        runs[-1][1].append(p)
      runs.append((c, [p]))
  return [r for r in runs if len(r[1]) >= 2]


def _tp(p: TPoint) -> export.TrackPoint:
  f = p.fix
  # NaN would be written as 'nan' (invalid GPX/KML, and JSON refuses it): unknown values are omitted instead
  return export.TrackPoint(f.lat, f.lon, _finite(f.alt_ellipsoid_m), p.utc_s, _finite(f.speed), _finite(f.course_deg), _finite(f.h_acc_m), f.source)


def _last_gps(args, ctx: Context) -> tuple[float, float] | None:
  if not args.exclude_last_gps:
    return None
  last = gnss.decode_last_gps(ctx.drive.init.params) if ctx.drive.init is not None else None
  if last is None:
    _warn('--exclude-last-gps: no LastGPSPosition in the logs; nothing excluded for it (use --exclude LAT,LON,R)')
  return last


def merge_bookmarks(monos_ns: list[int], window_s: float) -> list[int]:
  """Merge presses within window_s of the first press of a cluster (keep the first)."""
  out: list[int] = []
  for m in sorted(monos_ns):
    if out and (m - out[-1]) / 1e9 <= window_s:
      continue
    out.append(m)
  return out


def _thresholds() -> dict:
  return {'SEG_GAP_S': SEG_GAP_S, 'SEG_JUMP_M': SEG_JUMP_M, 'LONG_STOP_S': LONG_STOP_S, 'STOP_SPEED_MPS': STOP_SPEED_MPS,
          'ACC_GOOD_M': ACC_GOOD_M, 'ACC_WARN_M': ACC_WARN_M, 'INTERP_MAX_GAP_S': INTERP_MAX_GAP_S, 'MAX_JUMP_MPS': gnss.MAX_JUMP_MPS}


def cmd_track(args) -> int:
  fmts = {x.strip().lower() for x in args.format.split(',') if x.strip()}
  bad = fmts - {'gpx', 'kml', 'geojson'}
  if bad or not fmts:
    print(f'error: unknown --format {",".join(sorted(bad)) or "(empty)"}; use gpx,kml,geojson', file=sys.stderr)
    return EXIT_NO_DATA
  ctx = load_context(args, {'bookmarks'}, max_h_acc=args.max_h_acc)
  tb = ctx.tb
  print(f'GPS: {len(ctx.drive.gps)} fixes from {ctx.drive.gps_service or "none"}, kept {len(ctx.fixes)}; dropped ' +
        ', '.join(f'{k}={v}' for k, v in ctx.drops.items()))
  if not ctx.fixes:
    print('error: no usable GPS fixes', file=sys.stderr)
    return EXIT_NO_DATA
  if ctx.drops.get('jump'):
    # a copy of real drive A with its GPS moved 1.1 km after 30 s loses 91 fixes (9 s) here: say so, never hide it
    _warn(f'{ctx.drops["jump"]} fix(es) dropped as position jumps (> {gnss.MAX_JUMP_MPS:g} m/s from the previous fix): a ' +
          'receiver glitch, GNSS spoofing or a spliced log; the track is broken there. Check with consistency.py')
  if tb.source == 'none':
    _warn('no time source (no GNSS UTC): track times are omitted; the KML time slider track is not written')

  cum = geo.cumulative_distance_m([f.lat for f in ctx.fixes], [f.lon for f in ctx.fixes])
  points = [TPoint(f, _utc(tb, f.mono_s), float(c)) for f, c in zip(ctx.fixes, cum, strict=True)]
  last = _last_gps(args, ctx)
  pf = PrivacyFilter(args.trim_start_m, args.trim_end_m, list(args.exclude or []), args.exclude_last_gps, last, float(cum[-1]),
                     (ctx.fixes[0].lat, ctx.fixes[0].lon), (ctx.fixes[-1].lat, ctx.fixes[-1].lon))
  segs, pdrops = apply_privacy(split_segments(points), pf)
  kept_points = [p for s in segs for p in s]
  print('privacy: removed ' + ', '.join(f'{k}={v}' for k, v in pdrops.items()) + f'; {len(kept_points)} points in {len(segs)} segment(s)')
  for lat, lon, dur in long_stops(kept_points):
    # console only: never written to a file
    print(f'warning: long stop ({dur / 60:.0f} min) at {lat:.5f},{lon:.5f} (possible residence/workplace); consider --exclude', file=sys.stderr)
  if not kept_points:
    print('error: no points left after the privacy filters', file=sys.stderr)
    return EXIT_NO_DATA

  # bookmark waypoints, filtered by the same privacy rules
  wpts: list[export.Waypoint] = []
  bm_kml = []
  fix_t = [f.mono_s for f in ctx.fixes]
  # numbered exactly like the bookmarks subcommand (same merge window), so 'bookmark N' here is bNN.jpg there
  for n, m in enumerate(merge_bookmarks(ctx.drive.bookmarks, args.merge_window), start=1):
    f = gnss.interpolate(ctx.fixes, m / 1e9, max_gap_s=INTERP_MAX_GAP_S)
    if f is None:
      continue
    i = min(bisect.bisect_left(fix_t, f.mono_s), len(cum) - 1)
    if pf.reason(f.lat, f.lon, float(cum[i])) is not None:
      continue
    u = _utc(tb, f.mono_s)
    wpts.append(export.Waypoint(f.lat, f.lon, u, f'bookmark {n}', BOOKMARK_CAVEAT))
    bm_kml.append(export.kml_placemark_point(f.lat, f.lon, f'bookmark {n}', BOOKMARK_CAVEAT, u))

  src = ctx.gps_source
  meta = {
    'tool': TOOL, 'version': TOOL_VERSION, 'generated_utc': evidence.utc_now_iso(), 'thresholds': {**_thresholds(), 'max_h_acc_m': args.max_h_acc},
    'privacy': pf.metadata(), 'drops': {'gnss': ctx.drops, 'privacy': pdrops}, 'n_points': len(kept_points), 'n_segments': len(segs),
    'gps_source': src, 'gps': _gps_meta(ctx), 'timebase': _timebase_meta(tb), 'altitude': ALTITUDE_NOTE,
    'h_acc_note': 'null h_acc means unknown (Qualcomm receivers do not report a metric accuracy), never perfect',
    'limitations': LIMITATIONS,
  }
  ids = ctx.identifiers
  written = []
  if 'gpx' in fmts:
    path = f'{args.output}.gpx'
    export.write_gpx(path, [[_tp(p) for p in s] for s in segs], wpts,
                     creator=f'openpilot-osint {TOOL} {TOOL_VERSION} (ele: WGS84 ellipsoidal height)', identifiers=ids)
    written.append(path)
  if 'kml' in fmts:
    path = f'{args.output}.kml'
    children = []
    if tb.source != 'none':
      for k, s in enumerate(segs):
        children.append(export.kml_gx_track([_tp(p) for p in s], f'track {k + 1} (time slider)'))
    for k, s in enumerate(segs):
      for cls, run in acc_runs(s):
        children.append(export.kml_linestring([(p.fix.lat, p.fix.lon) for p in run], f'segment {k + 1} accuracy {cls}', export.COLORS[cls]))
    children.extend(bm_kml)
    export.write_kml(path, children, 'drive track', identifiers=ids)
    written.append(path)
  if 'geojson' in fmts:
    path = f'{args.output}.geojson'
    feats = []
    for k, s in enumerate(segs):
      haccs = [p.fix.h_acc_m for p in s if p.fix.h_acc_m is not None]
      hmed = statistics.median(haccs) if haccs else None
      props = {'segment': k + 1, 'utc_start': _iso(s[0].utc_s), 'utc_end': _iso(s[-1].utc_s), 'n_points': len(s), 'gps_source': src,
               'h_acc_median': _r(hmed, 2)}
      if len(s) >= 2:
        feats.append(export.line_feature([(p.fix.lat, p.fix.lon) for p in s], props, export.COLORS[acc_class(hmed)]))
      else:
        feats.append(export.point_feature(s[0].fix.lat, s[0].fix.lon, props, export.COLORS[acc_class(hmed)]))
    if args.points:
      for p in kept_points:
        f = p.fix
        feats.append(export.point_feature(f.lat, f.lon, {
          'utc': _iso(p.utc_s), 'utc_gnss_raw': f.utc_ms, 'h_acc_m': _r(f.h_acc_m, 2), 'speed_mps': _r(f.speed, 2),
          'course_deg': _r(f.course_deg, 1), 'ele_ellipsoid_m': _r(f.alt_ellipsoid_m, 1), 'gps_source': f.source}))
    for w in wpts:
      feats.append(export.point_feature(w.lat, w.lon, {'name': w.name, 'utc': _iso(w.utc_s), 'note': w.desc}, export.COLORS['info']))
    export.write_geojson(path, export.feature_collection(feats, meta), identifiers=ids)
    written.append(path)
  for p in written:
    print(f'wrote {p}')
  return EXIT_OK


# ---------------------------------------------------------------- bookmarks

def cmd_bookmarks(args) -> int:
  services = {'bookmarks', 'calib', 'camera'}
  if args.camera != 'thumbnail':
    services.add('encode')
  ctx = load_context(args, services)
  tb = ctx.tb
  presses = ctx.drive.bookmarks
  bms = merge_bookmarks(presses, args.merge_window)
  print(f'{len(presses)} bookmark press(es), {len(bms)} after merging presses within {args.merge_window:g} s')
  if not ctx.fixes:
    _warn('no usable GPS fixes: every bookmark has null geometry')
  if tb.source == 'none':
    _warn('no time source (no GNSS UTC): bookmark times are omitted')
  table = frame_table(ctx, args.camera) if args.camera != 'thumbnail' else []
  thumbs: list[Thumb] | None = None
  pf = PrivacyFilter(zones=list(args.exclude or []), last_gps_radius_m=args.exclude_last_gps, last_gps=_last_gps(args, ctx))
  zones_active = bool(pf.zones) or pf.last_gps is not None
  withheld = 0
  os.makedirs(args.output, exist_ok=True)
  feats, rows = [], []
  for n, m in enumerate(bms, start=1):
    mono_s = m / 1e9
    f = gnss.interpolate(ctx.fixes, mono_s, max_gap_s=INTERP_MAX_GAP_S)
    if zones_active and (f is None or pf.reason(f.lat, f.lon, None) is not None):
      # inside a privacy zone, or position unknown (GPS is often lost exactly in a garage or driveway): withhold the
      # whole bookmark, still included, rather than publish a picture of the place the zone protects
      withheld += 1
      _warn(f'bookmark {n}: withheld (' + ('position unknown while privacy zones are set' if f is None else 'inside a privacy zone') + ')')
      continue
    if f is None:
      _warn(f'bookmark {n}: no GPS fix within {INTERP_MAX_GAP_S:g} s; geometry is null')
    u = _utc(tb, mono_s)
    course, _ = gnss.course_at(ctx.fixes, mono_s) if f is not None else (None, 180.0)
    cam_az = None
    if f is not None and course is not None and f.speed >= CAMERA_AZ_MIN_SPEED:
      cam_az = camera.camera_pose(course, _latest(ctx.drive.calib, m))[0]
    fr = frames.frame_at(table, m) if table else None
    props = {'id': n, 'utc_iso': _iso(u), 'uncertainty_s': _r(tb.uncertainty_s) if u is not None else None,
             'seg_num': fr.seg_num if fr else None, 'frame_idx': fr.frame_idx if fr else None,
             'lat': _r(f.lat, 7) if f else None, 'lon': _r(f.lon, 7) if f else None, 'h_acc_m': _r(f.h_acc_m, 2) if f else None,
             'gps_source': f.source if f else None, 'speed_mps': _r(f.speed, 2) if f else None, 'course_deg': _r(course, 2),
             'camera_azimuth_deg': _r(cam_az, 2), 'still': None, 'still_sha256': None, 'video_sha256': None, 'note': '',
             'still_source': None, 'still_offset_s': None}
    if not args.no_stills:
      out = os.path.join(args.output, 'stills', f'b{n:02d}.jpg')
      video = ctx.video_path(args.camera, fr.seg_num) if (fr and args.camera != 'thumbnail') else None
      done = False
      if video is not None:
        try:
          rgb, sha = frames.extract_still(video, fr.frame_idx)
          _write_still(rgb, out, ctx.identifiers)
          props.update(still=os.path.relpath(out, args.output), still_sha256=sha, video_sha256=ctx.video_sha(video), still_source=args.camera,
                       still_offset_s=_r((fr.ts_sof - m) / 1e9))
          done = True
        except (IndexError, RuntimeError) as e:
          _warn(f'bookmark {n}: could not extract still from video ({e}); trying thumbnails')
      if not done:
        if thumbs is None:
          thumbs = load_thumbnails(ctx.route, args.prefer)
        t = nearest_thumb(thumbs, m)
        if t is not None:
          export.write_guarded(out, t.data, ctx.identifiers)
          props.update(still=os.path.relpath(out, args.output), still_sha256=hashlib.sha256(t.data).hexdigest(), still_source='thumbnail',
                       still_offset_s=_r((t.ts_ns - m) / 1e9))
        else:
          _warn(f'bookmark {n}: no video frame or thumbnail near this time; no still')
    rows.append([props[k] for k in BOOKMARK_HEADER])
    if f is not None:
      feats.append(export.point_feature(f.lat, f.lon, props, export.COLORS['info']))
    else:
      feats.append({'type': 'Feature', 'geometry': None, 'properties': props})
  meta = {'tool': TOOL, 'version': TOOL_VERSION, 'generated_utc': evidence.utc_now_iso(), 'caveat': BOOKMARK_CAVEAT,
          'merge_window_s': args.merge_window, 'n_presses': len(presses), 'camera': args.camera, 'timebase': _timebase_meta(tb),
          'privacy': {**pf.metadata(), 'withheld_bookmarks': withheld},
          'still_sha256': 'sha256 of decoded RGB pixels for video stills; of the JPEG bytes for thumbnails',
          'thresholds': {'INTERP_MAX_GAP_S': INTERP_MAX_GAP_S, 'CAMERA_AZ_MIN_SPEED': CAMERA_AZ_MIN_SPEED, 'THUMB_MAX_DT_S': THUMB_MAX_DT_S},
          'limitations': LIMITATIONS}
  export.write_geojson(os.path.join(args.output, 'bookmarks.geojson'), export.feature_collection(feats, meta), identifiers=ctx.identifiers)
  export.write_csv(os.path.join(args.output, 'bookmarks.csv'), BOOKMARK_HEADER, rows, identifiers=ctx.identifiers)
  print(f'wrote {len(feats)} bookmark(s) to {args.output}')
  print(f'note: {BOOKMARK_CAVEAT}')
  return EXIT_OK if ctx.fixes else EXIT_NO_DATA


# ---------------------------------------------------------------- camera geometry for a frame

class Refused(ValueError):
  pass


@dataclass
class FramePose:
  ref: frames.FrameRef | None
  mono_s: float
  utc_s: float | None
  fix: gnss.GpsFix | None
  course: float | None
  course_sigma: float
  cam_az: float | None
  pitch_down: float
  pose_sigma: float
  calibrated: bool
  calib: object
  turning: bool | None
  model: camera.CameraModel | None
  video: str | None
  notes: list[str] = field(default_factory=list)
  turning_source: str | None = None

  @property
  def azimuth_sigma(self) -> float:
    return math.hypot(self.pose_sigma, self.course_sigma)


def check_camera(cam: str, fisheye_ok: bool) -> None:
  if cam == 'dcamera':
    raise Refused('the cabin camera (dcamera) is not supported: it looks at the driver, not the road')
  if cam == 'ecamera' and not fisheye_ok:
    raise Refused('ecamera is a fisheye lens; measurements from it are approximate. Pass --fisheye-approximate to accept that')


def frame_pose(ctx: Context, ref: frames.FrameRef, cam: str) -> FramePose:
  return pose_at(ctx, ref.ts_sof, cam, ctx.video_path(cam, ref.seg_num), ref)


def pose_at(ctx: Context, mono_ns: int, cam: str, video: str | None = None, ref: frames.FrameRef | None = None) -> FramePose:
  """Camera position, azimuth and pitch at a log time (mono_ns): GNSS position and course, calibration and turning state.

  The camera model comes from the device and sensor, or (2018 logs without initData) from the native size of `video`."""
  mono = mono_ns / 1e9
  fix = gnss.interpolate(ctx.fixes, mono, max_gap_s=INTERP_MAX_GAP_S)
  course, csig = gnss.course_at(ctx.fixes, mono) if fix is not None else (None, 180.0)
  calib = _latest(ctx.drive.calib, mono_ns)
  cam_az, pitch, psig, calibrated = (None, 0.0, 4.0, False)
  if course is not None:
    cam_az, pitch, psig, calibrated = camera.camera_pose(course, calib)
  notes = []
  model = None
  try:
    model = camera.camera_model(ctx.drive.device_type or '', ctx.drive.sensor or '', cam, ctx.video_size(video))
  except KeyError as e:
    notes.append(f'no camera model: {e}')
  if model is not None and model.fisheye:
    notes.append(FISHEYE_CAVEAT)
  turning, tsrc = turning_at(ctx.drive.motion, mono, gyro=ctx.drive.gyro)
  if turning:
    notes.append(TURNING_CAVEAT)
  if calib is None or str(calib.status) != 'calibrated':
    notes.append('camera not calibrated: azimuth assumes the camera points along the direction of travel (±4°)')
  return FramePose(ref, mono, _utc(ctx.tb, mono), fix, course, csig, cam_az, pitch, psig, calibrated, calib, turning, model, video,
                   notes, tsrc)


def camera_height(calib) -> float:
  """Camera height above the road from calibration (calibrationd's estimate), else the typical mount height."""
  h = _finite(calib.height_m) if calib is not None else None
  return h if (h is not None and 0.3 <= h <= 5.0) else DEFAULT_CAM_HEIGHT_M


def cone_ring(lat: float, lon: float, az: float, hfov: float, range_m: float, n_arc: int = CONE_ARC_POINTS) -> list[tuple[float, float]]:
  ring = [(lat, lon)]
  for b in np.linspace(az - hfov / 2, az + hfov / 2, n_arc):
    ring.append(geo.destination(lat, lon, float(geo.wrap360(b)), range_m))
  ring.append((lat, lon))
  return ring


def project_direction(model: camera.CameraModel, cam_az: float, pitch_down: float, az: float, el: float) -> tuple[float, float] | None:
  """Pixel (u, v) of the world direction (az, el) for a pinhole camera looking along cam_az, pitched down by pitch_down (roll ignored).

  A full rotation, not u = tan(rel_az), v = tan(el + pitch): that shortcut misplaces anything above or below the horizon that is
  off-axis (v must be tan(el) / cos(rel_az)) and treats the camera pitch as if it were an elevation offset.
  """
  a, e, ac, p = (math.radians(x) for x in (az, el, cam_az, pitch_down))
  d = np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])  # ENU
  fwd = np.array([math.sin(ac) * math.cos(p), math.cos(ac) * math.cos(p), -math.sin(p)])
  right = np.array([math.cos(ac), -math.sin(ac), 0.0])
  up = np.cross(right, fwd)
  z = float(d @ fwd)
  if z <= 1e-9:
    return None
  u = model.cx + model.fx * float(d @ right) / z
  v = model.cy - model.fy * float(d @ up) / z
  if not (0 <= u < model.width and 0 <= v < model.height):
    return None
  return u, v


def sun_info(fp: FramePose) -> dict | None:
  if fp.utc_s is None or fp.fix is None:
    return None
  az, el = solar.sun_position(fp.utc_s, fp.fix.lat, fp.fix.lon)
  saz, ratio = solar.shadow(az, el)
  out = {'az': _r(az, 2), 'el': _r(el, 2), 'rel_az': None, 'in_view': None, 'pixel': None, 'shadow_az': _r(saz, 2),
         'shadow_length_ratio': _r(ratio, 3), 'day_phase': solar.day_phase(el)}
  if fp.cam_az is not None:
    rel_az = float(geo.wrap180(az - fp.cam_az))
    out['rel_az'] = _r(rel_az, 2)
    if fp.model is not None:
      pix = project_direction(fp.model, fp.cam_az, fp.pitch_down, az, el)
      out['in_view'] = pix is not None
      out['pixel'] = None if pix is None else [_r(pix[0], 1), _r(pix[1], 1)]
  return out


def _resolve_frame(ctx: Context, args, table) -> frames.FrameRef | None:
  if args.frame is not None:
    ref = frames.find_frame(table, *args.frame)
    if ref is None:
      print(f'error: {_frame_missing(table, args.camera, *args.frame)}', file=sys.stderr)
    return ref
  t = timebase.parse_iso_utc(args.utc)
  if ctx.tb.source == 'none':
    print('error: --utc needs a time source and this drive has no GNSS UTC', file=sys.stderr)
    return None
  m = mono_for_utc(ctx.tb, t)
  ref = frames.frame_at(table, round(m * 1e9), tol_ns=round(FRAME_UTC_TOL_S * 1e9)) if m is not None else None
  if ref is None:
    print(f'error: no {args.camera} frame within {FRAME_UTC_TOL_S:g} s of {args.utc}', file=sys.stderr)
  return ref


def cmd_frame(args) -> int:
  check_camera(args.camera, args.fisheye_approximate)
  ctx = load_context(args, {'encode', 'calib', 'motion', 'camera', 'imu'})
  ids = ctx.identifiers
  # refuse before anything is written, rather than leave a still without its still.json
  export.assert_no_identifiers((args.caption or '').encode('utf-8'), ids)
  table = frame_table(ctx, args.camera)
  ref = _resolve_frame(ctx, args, table)
  if ref is None:
    return EXIT_NO_DATA
  fp = frame_pose(ctx, ref, args.camera)
  os.makedirs(args.output, exist_ok=True)
  for n in fp.notes:
    _warn(n)

  img_sha = video_sha = None
  if not args.no_still:
    if fp.video is None:
      _warn(f'no {args.camera} video for segment {ref.seg_num}; no still written')
    else:
      try:
        rgb, img_sha = frames.extract_still(fp.video, ref.frame_idx)
        _write_still(rgb, os.path.join(args.output, 'still.jpg'), ids)
        video_sha = ctx.video_sha(fp.video)
      except (IndexError, RuntimeError) as e:
        _warn(f'could not extract still: {e}')

  rc = EXIT_OK
  if fp.fix is None:
    _warn('no GPS position at this frame: no cone or PhotoOverlay written')
    rc = EXIT_NO_DATA
  elif fp.cam_az is None:
    _warn('heading unknown (stopped or no GNSS track): no cone or PhotoOverlay written')
    rc = EXIT_NO_DATA
  elif fp.model is None:
    rc = EXIT_NO_DATA

  sun = sun_info(fp)
  m = fp.model
  # an uncalibrated rpy is not a measurement: do not let it roll the PhotoOverlay
  rpy = fp.calib.rpy if (fp.calib is not None and fp.calibrated) else (0.0, 0.0, 0.0)
  height = camera_height(fp.calib)
  info = {
    'seg_num': ref.seg_num, 'frame_idx': ref.frame_idx, 'frame_id': ref.frame_id, 'utc_iso': _iso(fp.utc_s),
    'uncertainty_s': _r(frame_time_uncertainty(ctx.tb, ref)) if fp.utc_s is not None else None,
    'frame_time_basis': ref.time_basis,
    'lat': _r(fp.fix.lat, 7) if fp.fix else None, 'lon': _r(fp.fix.lon, 7) if fp.fix else None,
    'h_acc_m': _r(fp.fix.h_acc_m, 2) if fp.fix else None, 'gps_source': fp.fix.source if fp.fix else None,
    'course_deg': _r(fp.course, 3), 'camera_azimuth_deg': _r(fp.cam_az, 3),
    'azimuth_sigma_deg': _r(fp.azimuth_sigma, 2) if fp.cam_az is not None else None, 'pitch_down_deg': _r(fp.pitch_down, 3),
    'calibrated': fp.calibrated, 'hfov_deg': _r(m.hfov_deg, 3) if m else None, 'vfov_deg': _r(m.vfov_deg, 3) if m else None,
    'camera': args.camera, 'image_sha256': img_sha, 'video_sha256': video_sha, 'turning': fp.turning, 'turning_source': fp.turning_source,
    'camera_height_m': height, 'sun': sun, 'caption': args.caption or '', 'notes': fp.notes,
    'timebase': _timebase_meta(ctx.tb), 'gps': _gps_meta(ctx), 'tool': TOOL, 'version': TOOL_VERSION,
    'image_sha256_note': 'sha256 of the decoded RGB pixels (JPEG re-encoding changes the file bytes, not this)',
    'limitations': LIMITATIONS,
  }
  _write_json(os.path.join(args.output, 'still.json'), info, ids)

  if rc == EXIT_OK:
    assert fp.fix is not None and fp.cam_az is not None and m is not None
    lat, lon = fp.fix.lat, fp.fix.lon
    ring = cone_ring(lat, lon, fp.cam_az, m.hfov_deg, args.range_m)
    po = export.kml_photo_overlay('still.jpg', lat, lon, height, fp.cam_az, 90.0 - fp.pitch_down, math.degrees(rpy[0]),
                                  m.hfov_deg, m.vfov_deg, name=f'frame {ref.seg_num}:{ref.frame_idx}')
    kids = [po, export.kml_polygon(ring, f'field of view ({args.range_m:g} m)', export.COLORS['info']),
            export.kml_placemark_point(lat, lon, 'camera', f'azimuth {fp.cam_az:.1f}° ± {fp.azimuth_sigma:.1f}°', fp.utc_s)]
    export.write_kml(os.path.join(args.output, 'still.kml'), kids, 'frame geolocation', identifiers=ids)
    feats = [export.polygon_feature(ring, {'name': 'field of view', 'camera_azimuth_deg': _r(fp.cam_az, 3), 'hfov_deg': _r(m.hfov_deg, 3),
                                           'range_m': args.range_m}, export.COLORS['info']),
             export.point_feature(lat, lon, {'name': 'camera', 'utc': _iso(fp.utc_s), 'h_acc_m': info['h_acc_m']}, export.COLORS['neutral'])]
    if sun is not None and sun['el'] is not None and sun['el'] > 0:
      end = geo.destination(lat, lon, sun['az'], SUN_RAY_M)
      feats.append(export.line_feature([(lat, lon), end], {'name': 'toward the sun', 'sun_az': sun['az'], 'sun_el': sun['el']},
                                       export.COLORS['warn']))
    meta = {'tool': TOOL, 'version': TOOL_VERSION, 'generated_utc': evidence.utc_now_iso(), 'notes': fp.notes, 'limitations': LIMITATIONS}
    export.write_geojson(os.path.join(args.output, 'cone.geojson'), export.feature_collection(feats, meta), identifiers=ids)
    print(f'frame {ref.seg_num}:{ref.frame_idx} at {lat:.6f},{lon:.6f} ({_iso(fp.utc_s) or "time unknown"}), ' +
          f'camera azimuth {fp.cam_az:.1f}° ± {fp.azimuth_sigma:.1f}°, hfov {m.hfov_deg:.1f}°')
    if sun is not None:
      print(f'sun az {sun["az"]:.1f}° el {sun["el"]:.1f}° ({sun["day_phase"]}), ' +
            ('in view at pixel ({:.0f}, {:.0f})'.format(*sun['pixel']) if sun['in_view'] else 'not in view'))
  print(f'wrote {args.output}')
  return rc


# ---------------------------------------------------------------- triangulate

def parse_pick(s: str) -> tuple[int, int, float]:
  try:
    a, b, c = s.split(':')
    seg, idx, u = int(a), int(b), float(c)
  except ValueError:
    raise argparse.ArgumentTypeError(f'expected SEG:IDX:U (U = pixel column), got {s!r}') from None
  if not math.isfinite(u):
    raise argparse.ArgumentTypeError(f'U must be a finite pixel column, got {s!r}')
  return seg, idx, u


@dataclass
class LandmarkError:
  cov_en: np.ndarray
  semi_major_m: float
  semi_minor_m: float
  orientation_deg: float
  bearing_semi_major_m: float
  chi2_per_dof: float | None
  common_bias_shift_m: float
  observer_sigma_m: float


def _axes(cov: np.ndarray) -> tuple[float, float, float]:
  w, v = np.linalg.eigh(cov)
  w = np.clip(w, 0.0, None)
  major = v[:, 1]
  return float(math.sqrt(w[1])), float(math.sqrt(w[0])), float(geo.wrap360(math.degrees(math.atan2(major[0], major[1]))))


def landmark_error(obs: list[tuple[float, float, float, float]], tri: geo.Triangulation, common_sigma_deg: float,
                   observer_sigma_m: float) -> LandmarkError:
  """Honest 1-sigma error of a triangulated point. geo.triangulate treats every bearing error as independent, so it cannot see
  a bias shared by all picks. Here:
  - bearing part: the a-priori covariance, scaled up (never down) by chi2/dof;
  - common-mode part: one calibration/course bias shared by every pick (shifts all bearings together; residuals cannot see it),
    measured by re-solving with every bearing turned by common_sigma_deg;
  - observer part: GNSS position error, which moves the observers and so the landmark.
  """
  e, n = geo.to_enu(tri.lat, tri.lon, np.array([o[0] for o in obs]), np.array([o[1] for o in obs]))
  O = np.column_stack([e, n])
  b = np.radians([o[2] for o in obs])
  sig = np.radians([max(o[3], 1e-3) for o in obs])
  A = np.column_stack([np.cos(b), -np.sin(b)])
  d = np.maximum(np.linalg.norm(O, axis=1), 1.0)
  W = 1.0 / (d * sig) ** 2
  prior = np.linalg.inv(A.T @ (A * W[:, None]))
  chi2 = None
  if len(obs) > 2:
    resid = -np.sum(A * O, axis=1)  # A @ p - rhs with p at the estimate (origin)
    chi2 = float(np.sum(W * resid ** 2) / (len(obs) - 2))
  cov_b = prior * max(chi2 or 0.0, 1.0)
  shifts = []
  for sgn in (1.0, -1.0):
    t = geo.triangulate([(la, lo, br + sgn * common_sigma_deg, sg) for la, lo, br, sg in obs])
    if math.isfinite(t.lat):
      shifts.append(np.array(geo.to_enu(tri.lat, tri.lon, t.lat, t.lon)) * sgn)
  s = np.mean(shifts, axis=0) if shifts else np.zeros(2)
  cov = cov_b + np.outer(s, s) + np.eye(2) * observer_sigma_m ** 2
  major, minor, orient = _axes(cov)
  return LandmarkError(cov, major, minor, orient, _axes(cov_b)[0], chi2, float(np.linalg.norm(s)), observer_sigma_m)


def cmd_triangulate(args) -> int:
  check_camera(args.camera, args.fisheye_approximate)
  ctx = load_context(args, {'encode', 'calib', 'motion', 'camera', 'imu'})
  table = frame_table(ctx, args.camera)
  obs, picks, pose_sigmas, haccs = [], [], [], []
  for seg, idx, u in args.pick:
    ref = frames.find_frame(table, seg, idx)
    if ref is None:
      print(f'error: {_frame_missing(table, args.camera, seg, idx)}', file=sys.stderr)
      return EXIT_NO_DATA
    fp = frame_pose(ctx, ref, args.camera)
    if fp.fix is None or fp.cam_az is None:
      print(f'error: pick {seg}:{idx}: ' + ('no GPS position' if fp.fix is None else 'heading unknown (stopped?)'), file=sys.stderr)
      return EXIT_NO_DATA
    m = fp.model
    if m is None:
      print(f'error: pick {seg}:{idx}: {"; ".join(fp.notes)}', file=sys.stderr)
      return EXIT_NO_DATA
    if fp.video is None:
      _warn(f'pick {seg}:{idx}: no video found; assuming U is in the native {m.width}x{m.height} pixel grid')
    if not 0 <= u < m.width:
      print(f'error: pick {seg}:{idx}: U={u:g} is outside the image (width {m.width})', file=sys.stderr)
      return EXIT_NO_DATA
    if u < EDGE_FRAC * m.width or u > (1 - EDGE_FRAC) * m.width:
      _warn(f'pick {seg}:{idx}: U={u:g} is in the outer {EDGE_FRAC:.0%} of the image; lens distortion (ignored) makes this bearing worse')
    for n in fp.notes:
      _warn(f'pick {seg}:{idx}: {n}')
    bearing = float(geo.wrap360(fp.cam_az + m.bearing_offset_deg(u)))
    # independent per-pick error: the pick and the GNSS course. The calibration (pose) error is one bias shared by every
    # pick of the drive: counting it here as well would double it and make chi2/dof meaningless (on comma2k19 9 picks of
    # a real pole gave chi2/dof 0.003 with it); landmark_error adds it once, as a common-mode shift
    sigma = math.hypot(math.degrees(args.pick_px_sigma / m.fx), fp.course_sigma)
    obs.append((fp.fix.lat, fp.fix.lon, bearing, sigma))
    pose_sigmas.append(fp.pose_sigma)
    haccs.append(fp.fix.h_acc_m)
    picks.append({'seg_num': seg, 'frame_idx': idx, 'u': u, 'utc': _iso(fp.utc_s), 'lat': _r(fp.fix.lat, 7), 'lon': _r(fp.fix.lon, 7),
                  'h_acc_m': _r(fp.fix.h_acc_m, 2), 'bearing_deg': _r(bearing, 3), 'sigma_deg': _r(sigma, 3), 'turning': fp.turning})
  tri = geo.triangulate(obs)
  if not tri.ok:
    hint = ''
    if 'parallel' in tri.reason:
      hint = ': move further along the road (pick frames farther apart, or with the landmark more to the side)'
    elif 'behind' in tri.reason:
      hint = ': check that every pick is the same landmark and the camera faced it'
    print(f'triangulation rejected: {tri.reason}{hint}', file=sys.stderr)
    return EXIT_TRIANGULATION
  hacc_known = all(h is not None for h in haccs)
  obs_sigma = math.sqrt(float(np.mean([h ** 2 for h in haccs]))) if hacc_known else ASSUMED_OBSERVER_SIGMA_M
  err = landmark_error(obs, tri, max(pose_sigmas), obs_sigma)
  feats = [export.point_feature(tri.lat, tri.lon, {
    'name': 'landmark estimate', 'semi_major_m': _r(err.semi_major_m, 2), 'semi_minor_m': _r(err.semi_minor_m, 2),
    'orientation_deg': _r(err.orientation_deg, 1), 'n_picks': len(obs), 'residuals_m': [_r(x, 2) for x in tri.residuals_m],
    'min_angle_deg': _r(tri.min_angle_deg, 2), 'error_budget': {
      'bearing_only_semi_major_m': _r(err.bearing_semi_major_m, 2), 'chi2_per_dof': _r(err.chi2_per_dof, 3),
      'common_bias_deg': max(pose_sigmas), 'common_bias_shift_m': _r(err.common_bias_shift_m, 2),
      'observer_sigma_m': _r(obs_sigma, 2), 'observer_sigma_assumed': not hacc_known},
    'note': 'verify the identity of the landmark against imagery by eye'}, export.COLORS['bad'])]
  for p, (lat, lon, b, s) in zip(picks, obs, strict=True):
    d = geo.haversine_m(lat, lon, tri.lat, tri.lon)
    end = geo.destination(lat, lon, b, 1.5 * max(d, 1.0))
    feats.append(export.line_feature([(lat, lon), end], {**p, 'name': f'bearing {p["seg_num"]}:{p["frame_idx"]}', 'sigma_deg': _r(s, 3)},
                                     export.COLORS['info']))
  feats.append(export.polygon_feature(geo.ellipse_polygon(tri.lat, tri.lon, err.cov_en, k=1), {'name': '1-sigma uncertainty ellipse'},
                                      export.COLORS['warn']))
  meta = {'tool': TOOL, 'version': TOOL_VERSION, 'generated_utc': evidence.utc_now_iso(), 'camera': args.camera,
          'pick_px_sigma': args.pick_px_sigma, 'timebase': _timebase_meta(ctx.tb),
          'error_model': '1-sigma ellipse = independent bearing errors (pick pixels and GNSS course; a-priori, scaled up but ' +
                         'never down by chi2/dof) + one ' +
                         'calibration bias shared by all picks + GNSS observer position error; lens distortion and picking a ' +
                         'different feature in different frames are not included',
          'thresholds': {'EDGE_FRAC': EDGE_FRAC, 'MIN_MAX_INTERSECTION_DEG': 10.0}, 'limitations': LIMITATIONS}
  export.write_geojson(args.output, export.feature_collection(feats, meta), identifiers=ctx.identifiers)
  print(f'landmark at {tri.lat:.6f},{tri.lon:.6f} ±{err.semi_major_m:.1f}×{err.semi_minor_m:.1f} m (1σ); verify its identity against imagery by eye')
  if not hacc_known:
    _warn(f'GNSS accuracy unknown (Qualcomm): assumed {ASSUMED_OBSERVER_SIGMA_M:g} m observer position error in the ellipse')
  print(f'wrote {args.output}')
  return EXIT_OK


# ---------------------------------------------------------------- CLI

def _parse_frame(s: str) -> tuple[int, int]:
  try:
    a, b = s.split(':')
    return int(a), int(b)
  except ValueError:
    raise argparse.ArgumentTypeError(f'expected SEG:IDX, got {s!r}') from None


def _float(s: str) -> float:
  # NaN/inf are refused: NaN compares False with everything, so e.g. --trim-start-m nan would silently trim nothing
  try:
    v = float(s)
  except ValueError:
    raise argparse.ArgumentTypeError(f'expected a number, got {s!r}') from None
  if not math.isfinite(v):
    raise argparse.ArgumentTypeError(f'must be a finite number, got {s!r}')
  return v


def _nonneg(s: str) -> float:
  v = _float(s)
  if v < 0:
    raise argparse.ArgumentTypeError('must be >= 0')
  return v


def _pos(s: str) -> float:
  v = _float(s)
  if v <= 0:
    raise argparse.ArgumentTypeError('must be > 0')
  return v


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(prog='geolocate.py', description='Geolocate your own openpilot drive footage: tracks, bookmarks, ' +
                              'per-frame camera cones and landmark triangulation. Does no recognition of people or vehicles.')
  sub = p.add_subparsers(dest='cmd', required=True)

  def common(sp):
    sp.add_argument('route', nargs='+', metavar='ROUTE', help='route root, segment directories or log files')
    sp.add_argument('--prefer', choices=('rlog', 'qlog'), default='rlog')
    sp.add_argument('--timebase', help='timebase.json from chrono.py fit (otherwise fitted now)')

  sp = sub.add_parser('track', help='time-stamped track as GPX, KML and GeoJSON')
  common(sp)
  sp.add_argument('-o', '--output', required=True, metavar='PREFIX', help='writes PREFIX.gpx, PREFIX.kml, PREFIX.geojson')
  sp.add_argument('--format', default='gpx,kml,geojson')
  sp.add_argument('--trim-start-m', type=_nonneg, default=0.0, help='drop points within this distance travelled from the start')
  sp.add_argument('--trim-end-m', type=_nonneg, default=0.0, help='drop points within this distance travelled before the end')
  sp.add_argument('--exclude', type=parse_zone, action='append', metavar='LAT,LON,R', help='drop points within R metres (repeatable)')
  sp.add_argument('--exclude-last-gps', type=_pos, metavar='R', help="drop points within R metres of the device's stored last position")
  sp.add_argument('--max-h-acc', type=_pos, default=gnss.MAX_H_ACC_M)
  sp.add_argument('--points', action='store_true', help='also write every point to the GeoJSON')
  sp.add_argument('--merge-window', type=_nonneg, default=10.0, help='bookmark waypoints: merge presses within this many seconds, ' +
                  'numbered as by the bookmarks subcommand')
  sp.set_defaults(func=cmd_track)

  sp = sub.add_parser('bookmarks', help='bookmark-button field notes with stills')
  common(sp)
  sp.add_argument('-o', '--output', required=True, metavar='OUTDIR')
  sp.add_argument('--camera', choices=('fcamera', 'qcamera', 'thumbnail'), default='fcamera')
  sp.add_argument('--merge-window', type=_nonneg, default=10.0, help='merge presses within this many seconds (keep the first)')
  sp.add_argument('--no-stills', action='store_true')
  sp.add_argument('--exclude', type=parse_zone, action='append', metavar='LAT,LON,R',
                  help='withhold bookmarks (and their stills) within R metres (repeatable)')
  sp.add_argument('--exclude-last-gps', type=_pos, metavar='R', help="withhold bookmarks within R metres of the device's stored last position")
  sp.set_defaults(func=cmd_bookmarks)

  sp = sub.add_parser('frame', help='camera position, heading and field-of-view cone for one frame')
  common(sp)
  g = sp.add_mutually_exclusive_group(required=True)
  g.add_argument('--frame', type=_parse_frame, metavar='SEG:IDX')
  g.add_argument('--utc', metavar='ISO', help='ISO 8601 UTC time; the nearest frame must be within 0.1 s')
  sp.add_argument('-o', '--output', required=True, metavar='OUTDIR')
  sp.add_argument('--camera', choices=('fcamera', 'qcamera', 'ecamera', 'dcamera'), default='fcamera')
  sp.add_argument('--fisheye-approximate', action='store_true', help='accept approximate geometry from the wide fisheye ecamera')
  sp.add_argument('--range-m', type=_pos, default=300.0, help='length of the field-of-view cone')
  sp.add_argument('--no-still', action='store_true')
  sp.add_argument('--caption', help='stored in still.json (nothing is drawn on the image)')
  sp.set_defaults(func=cmd_frame)

  sp = sub.add_parser('triangulate', help='locate a landmark from bearings picked in several frames')
  common(sp)
  sp.add_argument('--pick', type=parse_pick, action='append', required=True, metavar='SEG:IDX:U',
                  help='pixel column U of the landmark in frame SEG:IDX (in the still\'s coordinates); repeat for each frame')
  sp.add_argument('-o', '--output', required=True, metavar='landmark.geojson')
  sp.add_argument('--camera', choices=('fcamera', 'qcamera', 'ecamera', 'dcamera'), default='fcamera')
  sp.add_argument('--fisheye-approximate', action='store_true')
  sp.add_argument('--pick-px-sigma', type=_pos, default=2.0, help='pixel uncertainty of each pick')
  sp.set_defaults(func=cmd_triangulate)
  return p


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  try:
    return args.func(args)
  except Refused as e:
    print(f'refused: {e}', file=sys.stderr)
    return EXIT_NO_DATA
  except export.IdentifierLeak as e:
    print(f'error: {e}', file=sys.stderr)
    return EXIT_NO_DATA
  except (ValueError, FileNotFoundError) as e:
    print(f'error: {e}', file=sys.stderr)
    return EXIT_NO_DATA


if __name__ == '__main__':
  sys.exit(main())
