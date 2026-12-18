"""Per-source GPS normalization.

openpilot logs GPS from two very different producers:
- ublox (gpsLocationExternal, system/ubloxd): horizontalAccuracy is metres, flags bit 0 is gnssFixOK.
- qcomdiag (gpsLocation, system/qcomgpsd): horizontalAccuracy is often 0 (unknown, NOT perfect),
  verticalAccuracy is a VDOP rather than metres, satelliteCount is not populated, and
  bearingAccuracyDeg >= 180 means "unknown".
normalize() turns both into one GpsFix with None where a value is unknown.
"""
import bisect
from dataclasses import dataclass, replace

from openpilot.tools.osint.common import geo

MAX_H_ACC_M = 50.0
MAX_JUMP_MPS = 90.0
UBLOX_LATENCY_S = 0.2
QCOM_UTC_UNCERTAINTY_S = 1.0
MIN_COURSE_SPEED = 3.0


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


def normalize(service: str, mono_ns: int, g) -> GpsFix:
  """Convert a GpsLocationData reader/builder into a GpsFix (mono_s from the event logMonoTime)."""
  source = str(g.source)
  utc_ms = int(g.unixTimestampMillis)
  utc = utc_ms if utc_ms > 0 else None
  bacc = float(g.bearingAccuracyDeg)
  sacc = float(g.speedAccuracy)
  if source == 'qcomdiag':
    has_fix = bool(g.hasFix)
    h_acc = None
    sats = None
    course_acc = None if (bacc >= 180.0 or bacc <= 0) else bacc
  else:
    has_fix = bool(g.hasFix) or bool(int(g.flags) & 1)
    ha = float(g.horizontalAccuracy)
    h_acc = ha if ha > 0 else None
    sats = int(g.satelliteCount)
    course_acc = bacc if bacc > 0 else None
  return GpsFix(
    mono_s=mono_ns / 1e9, lat=float(g.latitude), lon=float(g.longitude), alt_ellipsoid_m=float(g.altitude),
    speed=float(g.speed), course_deg=float(g.bearingDeg) % 360.0, course_acc_deg=course_acc, h_acc_m=h_acc,
    speed_acc=sacc if sacc > 0 else None, utc_ms=utc, source=source, has_fix=has_fix, service=service, sats=sats,
  )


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
