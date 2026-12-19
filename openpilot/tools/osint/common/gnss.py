"""Per-source GPS normalization.

openpilot logs GPS from several producers:
- ublox (gpsLocationExternal, system/ubloxd): horizontalAccuracy is metres, flags bit 0 is gnssFixOK.
- qcomdiag (gpsLocation, system/qcomgpsd): horizontalAccuracy is often 0 (unknown, NOT perfect),
  verticalAccuracy is a VDOP rather than metres, satelliteCount is not populated, and
  bearingAccuracyDeg >= 180 means "unknown".
- android (gpsLocation on 2018-era EON logs): the phone's location API at 1 Hz, horizontalAccuracy in
  metres, UTC rounded to whole seconds, and flags are Android Location HAS_* bits, not a fix status.
normalize() turns all of them into one GpsFix with None where a value is unknown.

Fix status. Before about 2019 ubloxd logged neither hasFix nor flags (comma2k19, August 2018: 579 u-blox
fixes, every one with hasFix=False and flags=0, at 0.27 m accuracy). A stream that never sets its fix flag
is judged by evidence instead (apply_fix_evidence): a non-zero position, a plausible horizontal and vertical
accuracy, at least 4 satellites when the count is logged, and agreement with neighbouring fixes. Each fix
records which basis was used (fix_basis 'flag' or 'evidence'). A stream that sets the flag even once keeps
the flag: real receivers emit plausible-looking no-fix positions (drive B: 3 satellites, 9-34 m horizontal
accuracy, ~255 m vertical accuracy, hasFix False) that only the flag or the accuracies reveal.
"""
import bisect
from dataclasses import dataclass, replace

from openpilot.tools.osint.common import geo

MAX_H_ACC_M = 50.0
MAX_JUMP_MPS = 90.0
UBLOX_LATENCY_S = 0.2
QCOM_UTC_UNCERTAINTY_S = 1.0
ANDROID_UTC_UNCERTAINTY_S = 1.0  # Android location UTC is rounded to whole seconds
MIN_COURSE_SPEED = 3.0
# evidence of a fix when the receiver's fix flag was not logged (see the module docstring)
EVIDENCE_MAX_H_ACC_M = 100.0   # u-blox reports ~4.3e6 m without a fix; first real fixes are 10-85 m
EVIDENCE_MAX_V_ACC_M = 100.0   # u-blox 2D / no-fix solutions report ~255 m vertical accuracy
EVIDENCE_MIN_SATS = 4          # a 3D fix needs 4 satellites; 0 means the count was not logged
EVIDENCE_NEIGHBOUR_S = 5.0     # neighbours within this time are used for the consistency test
SOURCES_WITHOUT_FIX_FLAG = ('android',)


@dataclass(frozen=True)
class GpsFix:
  mono_s: float
  lat: float
  lon: float
  alt_ellipsoid_m: float
  speed: float
  course_deg: float
  course_acc_deg: float | None
  h_acc_m: float | None
  speed_acc: float | None
  utc_ms: int | None
  source: str
  has_fix: bool
  service: str
  sats: int | None
  v_acc_m: float | None = None
  fix_basis: str = 'flag'   # 'flag': receiver fix flag; 'evidence': flag not logged, judged by apply_fix_evidence


def normalize(service: str, mono_ns: int, g) -> GpsFix:
  """Convert a GpsLocationData reader/builder into a GpsFix (mono_s from the event logMonoTime)."""
  source = str(g.source)
  utc_ms = int(g.unixTimestampMillis)
  utc = utc_ms if utc_ms > 0 else None
  bacc = float(g.bearingAccuracyDeg)
  sacc = float(g.speedAccuracy)
  va = float(g.verticalAccuracy)
  basis = 'flag'
  if source == 'qcomdiag':
    has_fix = bool(g.hasFix)
    h_acc = None
    sats = None
    v_acc = None  # a VDOP, not metres
    course_acc = None if (bacc >= 180.0 or bacc <= 0) else bacc
  else:
    ha = float(g.horizontalAccuracy)
    h_acc = ha if ha > 0 else None
    sc = int(g.satelliteCount)
    sats = sc if sc > 0 else None
    v_acc = va if va > 0 else None
    course_acc = bacc if bacc > 0 else None
    if source in SOURCES_WITHOUT_FIX_FLAG:
      has_fix, basis = False, 'evidence'
    else:
      has_fix = bool(g.hasFix) or bool(int(g.flags) & 1)
  f = GpsFix(
    mono_s=mono_ns / 1e9, lat=float(g.latitude), lon=float(g.longitude), alt_ellipsoid_m=float(g.altitude),
    speed=float(g.speed), course_deg=float(g.bearingDeg) % 360.0, course_acc_deg=course_acc, h_acc_m=h_acc,
    speed_acc=sacc if sacc > 0 else None, utc_ms=utc, source=source, has_fix=has_fix, service=service, sats=sats,
    v_acc_m=v_acc, fix_basis=basis,
  )
  if basis == 'evidence':
    f = replace(f, has_fix=fix_evidence(f))
  return f


def fix_evidence(f: GpsFix) -> bool:
  """Whether a fix looks like a real position fix by its own values alone (used when the fix flag was not logged)."""
  if (f.lat == 0 and f.lon == 0) or not (-90 <= f.lat <= 90 and -180 <= f.lon <= 180):
    return False
  if f.h_acc_m is None or f.h_acc_m > EVIDENCE_MAX_H_ACC_M:
    return False
  if f.v_acc_m is not None and f.v_acc_m > EVIDENCE_MAX_V_ACC_M:
    return False
  return f.sats is None or f.sats >= EVIDENCE_MIN_SATS


def fix_flag_logged(fixes) -> bool:
  """True if the stream ever sets its receiver fix flag (then the flag, not evidence, decides)."""
  return any(f.has_fix for f in fixes if f.fix_basis == 'flag')


def apply_fix_evidence(fixes: list[GpsFix], max_jump_mps: float = MAX_JUMP_MPS) -> list[GpsFix]:
  """Fixes of ONE stream (one service, sorted by mono_s), with has_fix decided by evidence if the stream never logged
  its fix flag; returned unchanged otherwise. qcomdiag always logs hasFix and is never re-judged.

  Evidence: fix_evidence() on the fix itself, then agreement with neighbours: a candidate whose every candidate
  neighbour within EVIDENCE_NEIGHBOUR_S implies a speed above max_jump_mps is rejected."""
  if not fixes or fix_flag_logged(fixes) or all(f.source == 'qcomdiag' for f in fixes):
    return list(fixes)
  cand = [fix_evidence(f) for f in fixes]
  idx = [i for i, ok in enumerate(cand) if ok]
  out = [replace(f, has_fix=False, fix_basis='evidence') for f in fixes]
  for k, i in enumerate(idx):
    f = fixes[i]
    nbrs = [fixes[j] for j in (idx[k - 1] if k > 0 else None, idx[k + 1] if k + 1 < len(idx) else None)
            if j is not None and abs(fixes[j].mono_s - f.mono_s) <= EVIDENCE_NEIGHBOUR_S]
    if not nbrs or any(_agrees(n, f, max_jump_mps) for n in nbrs):
      out[i] = replace(out[i], has_fix=True)
  return out


def _agrees(a: GpsFix, b: GpsFix, max_jump_mps: float) -> bool:
  dt = abs(a.mono_s - b.mono_s)
  return dt < 0.05 or geo.haversine_m(a.lat, a.lon, b.lat, b.lon) / dt <= max_jump_mps


def choose_service(by_service: dict[str, list[GpsFix]]) -> str | None:
  """The GPS service with the most fixes judged as fixes (after apply_fix_evidence); ties go to gpsLocationExternal."""
  best, best_n = None, -1
  for svc in ('gpsLocationExternal', 'gpsLocation'):
    fx = by_service.get(svc) or []
    n = sum(1 for f in fx if f.has_fix)
    if fx and n > best_n:
      best, best_n = svc, n
  return best


def usable(f: GpsFix, max_h_acc: float = MAX_H_ACC_M) -> bool:
  return (f.has_fix and not (f.lat == 0 and f.lon == 0) and (f.h_acc_m is None or f.h_acc_m <= max_h_acc)
          and -90 <= f.lat <= 90 and -180 <= f.lon <= 180)


def filter_fixes(fixes, max_h_acc: float = MAX_H_ACC_M, max_jump_mps: float = MAX_JUMP_MPS) -> tuple[list[GpsFix], dict[str, int]]:
  """Keep usable fixes; drop counts by reason 'no_fix', 'zero', 'h_acc', 'jump'."""
  drops = {'no_fix': 0, 'zero': 0, 'h_acc': 0, 'jump': 0}
  kept: list[GpsFix] = []
  for f in fixes:
    if not f.has_fix:
      drops['no_fix'] += 1
      continue
    if (f.lat == 0 and f.lon == 0) or not (-90 <= f.lat <= 90 and -180 <= f.lon <= 180):
      drops['zero'] += 1
      continue
    if f.h_acc_m is not None and f.h_acc_m > max_h_acc:
      drops['h_acc'] += 1
      continue
    if kept:
      p = kept[-1]
      dt = f.mono_s - p.mono_s
      if dt >= 0.05 and geo.haversine_m(p.lat, p.lon, f.lat, f.lon) / dt > max_jump_mps:
        drops['jump'] += 1
        continue
    kept.append(f)
  return kept, drops


def interpolate(fixes: list[GpsFix], mono_s: float, max_gap_s: float = 2.0) -> GpsFix | None:
  """Interpolate a fix at mono_s (fixes sorted by mono_s). None outside range or across a gap > max_gap_s."""
  if not fixes:
    return None
  ts = [f.mono_s for f in fixes]
  i = bisect.bisect_left(ts, mono_s)
  if i < len(ts) and ts[i] == mono_s:
    return fixes[i]
  if i == 0 or i >= len(ts):
    return None
  a, b = fixes[i - 1], fixes[i]
  dt = b.mono_s - a.mono_s
  if dt > max_gap_s or dt <= 0:
    return None
  frac = (mono_s - a.mono_s) / dt
  near = a if frac < 0.5 else b
  return replace(near, mono_s=mono_s, lat=a.lat + (b.lat - a.lat) * frac, lon=a.lon + geo.wrap180(b.lon - a.lon) * frac,
                 speed=a.speed + (b.speed - a.speed) * frac, course_deg=geo.circular_interp(a.course_deg, b.course_deg, frac))


def course_at(fixes, mono_s: float, min_speed: float = MIN_COURSE_SPEED, chord_m: float = 15.0) -> tuple[float | None, float]:
  """(course_deg, sigma_deg) at mono_s: GNSS course when moving, else the bearing of a ~chord_m track chord, else (None, 180)."""
  f = interpolate(fixes, mono_s)
  if f is None:
    return None, 180.0
  if f.speed >= min_speed:
    return f.course_deg, (f.course_acc_deg if f.course_acc_deg is not None else 2.0)
  ts = [x.mono_s for x in fixes]
  i = bisect.bisect_left(ts, mono_s)
  half = chord_m / 2.0
  # walk back
  j, dist = i - 1, 0.0
  prev = (f.lat, f.lon)
  while j >= 0:
    dist += geo.haversine_m(prev[0], prev[1], fixes[j].lat, fixes[j].lon)
    prev = (fixes[j].lat, fixes[j].lon)
    if dist >= half:
      break
    j -= 1
  k, dist2 = i, 0.0
  prev = (f.lat, f.lon)
  while k < len(fixes):
    dist2 += geo.haversine_m(prev[0], prev[1], fixes[k].lat, fixes[k].lon)
    prev = (fixes[k].lat, fixes[k].lon)
    if dist2 >= half:
      break
    k += 1
  if j >= 0 and k < len(fixes) and dist >= half and dist2 >= half:
    return geo.initial_bearing_deg(fixes[j].lat, fixes[j].lon, fixes[k].lat, fixes[k].lon), 5.0
  return None, 180.0


def decode_last_gps(params: dict[str, bytes]) -> tuple[float, float] | None:
  """Decode params['LastGPSPosition'] (a serialized Event written by ubloxd) to (lat, lon); None on any failure."""
  try:
    from openpilot.cereal import log
    raw = params.get('LastGPSPosition')
    if not raw:
      return None
    if bytes(raw).lstrip().startswith(b'{'):  # older releases stored JSON
      import json
      d = json.loads(bytes(raw))
      lat, lon = float(d['latitude']), float(d['longitude'])
      return None if (lat == 0 and lon == 0) else (lat, lon)
    with log.Event.from_bytes(bytes(raw)) as evt:
      w = evt.which()
      if w not in ('gpsLocationExternal', 'gpsLocation'):
        return None
      g = getattr(evt, w)
      lat, lon = float(g.latitude), float(g.longitude)
    if lat == 0 and lon == 0:
      return None
    return lat, lon
  except Exception:
    return None
