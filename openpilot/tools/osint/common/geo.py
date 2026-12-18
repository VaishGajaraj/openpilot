"""Spherical geodesy helpers (scalar and numpy) and bearing triangulation.

Bearings are degrees clockwise from true north. The local ENU helpers use an
equirectangular approximation about (lat0, lon0): east = R*cos(lat0)*dlon,
north = R*dlat. Within 20 km of the origin the error is under 0.1%. For higher
precision use openpilot.common.transformations.coordinates.LocalCoord.
"""
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

EARTH_RADIUS_M = 6371008.8


def haversine_m(lat1, lon1, lat2, lon2):
  """Great-circle distance in metres. Accepts floats or broadcastable numpy arrays."""
  p1, p2 = np.radians(lat1), np.radians(lat2)
  dp = p2 - p1
  dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
  a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
  d = 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
  return float(d) if np.ndim(d) == 0 else d


def initial_bearing_deg(lat1, lon1, lat2, lon2):
  """Initial great-circle bearing from point 1 to point 2, in [0, 360)."""
  p1, p2 = np.radians(lat1), np.radians(lat2)
  dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
  y = np.sin(dl) * np.cos(p2)
  x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
  b = np.degrees(np.arctan2(y, x)) % 360.0
  return float(b) if np.ndim(b) == 0 else b


def destination(lat, lon, bearing_deg, dist_m):
  """Spherical direct problem: point reached from (lat, lon) along bearing for dist_m. Returns (lat, lon)."""
  p1, l1 = np.radians(lat), np.radians(lon)
  b = np.radians(bearing_deg)
  d = np.asarray(dist_m) / EARTH_RADIUS_M
  p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(b))
  l2 = l1 + np.arctan2(np.sin(b) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
  la, lo = np.degrees(p2), (np.degrees(l2) + 540.0) % 360.0 - 180.0
  if np.ndim(la) == 0:
    return float(la), float(lo)
  return la, lo


def wrap180(deg):
  """Wrap to [-180, 180)."""
  r = (np.asarray(deg, dtype=float) + 180.0) % 360.0 - 180.0
  return float(r) if np.ndim(r) == 0 else r


def wrap360(deg):
  """Wrap to [0, 360)."""
  r = np.asarray(deg, dtype=float) % 360.0
  return float(r) if np.ndim(r) == 0 else r


def circular_interp(a_deg, b_deg, frac):
  """Interpolate angles a->b along the shortest arc; result in [0, 360)."""
  return wrap360(np.asarray(a_deg) + wrap180(np.asarray(b_deg) - np.asarray(a_deg)) * np.asarray(frac))


def unwrap_deg(arr):
  return np.degrees(np.unwrap(np.radians(np.asarray(arr, dtype=float))))


def cumulative_distance_m(lats, lons) -> np.ndarray:
  """Cumulative along-track distance, starting at 0."""
  lats = np.asarray(lats, dtype=float)
  lons = np.asarray(lons, dtype=float)
  if lats.size == 0:
    return np.zeros(0)
  if lats.size == 1:
    return np.zeros(1)
  d = haversine_m(lats[:-1], lons[:-1], lats[1:], lons[1:])
  return np.concatenate([[0.0], np.cumsum(d)])


def to_enu(lat0, lon0, lats, lons):
  """Local equirectangular (east, north) metres about (lat0, lon0). Error < 0.1% within 20 km."""
  c = math.cos(math.radians(lat0))
  dlon = wrap180(np.asarray(lons, dtype=float) - lon0)
  east = EARTH_RADIUS_M * c * np.radians(dlon)
  north = EARTH_RADIUS_M * np.radians(np.asarray(lats, dtype=float) - lat0)
  if np.ndim(east) == 0:
    return float(east), float(north)
  return east, north


def from_enu(lat0, lon0, east, north):
  """Inverse of to_enu. Returns (lat, lon)."""
  c = math.cos(math.radians(lat0))
  lat = lat0 + np.degrees(np.asarray(north, dtype=float) / EARTH_RADIUS_M)
  lon = wrap180(lon0 + np.degrees(np.asarray(east, dtype=float) / (EARTH_RADIUS_M * c)))
  if np.ndim(lat) == 0:
    return float(lat), float(lon)
  return lat, lon


def in_any_zone(lat, lon, zones) -> bool:
  """True if (lat, lon) is within any zone (lat, lon, radius_m)."""
  return any(haversine_m(lat, lon, zl, zo) <= r for zl, zo, r in zones)


def ellipse_polygon(lat, lon, cov_en, k: float = 1.0, n: int = 36) -> list[tuple[float, float]]:
  """Closed ring of the k-sigma ellipse of a 2x2 ENU covariance (m^2) centred on (lat, lon)."""
  cov = np.asarray(cov_en, dtype=float)
  w, v = np.linalg.eigh(cov)
  w = np.clip(w, 0.0, None)
  t = np.linspace(0, 2 * np.pi, n, endpoint=False)
  pts = (v @ np.diag(np.sqrt(w) * k)) @ np.vstack([np.cos(t), np.sin(t)])
  la, lo = from_enu(lat, lon, pts[0], pts[1])
  ring = [(float(a), float(b)) for a, b in zip(la, lo, strict=True)]
  ring.append(ring[0])
  return ring


@dataclass
class Triangulation:
  lat: float
  lon: float
  cov_en: np.ndarray
  semi_major_m: float
  semi_minor_m: float
  orientation_deg: float
  residuals_m: list[float] = field(default_factory=list)
  min_angle_deg: float = 0.0  # smallest pairwise intersection angle (ok requires the largest >= 10 deg)
  ok: bool = False
  reason: str = ''


def _nan_tri(reason: str, min_angle: float = 0.0) -> Triangulation:
  return Triangulation(float('nan'), float('nan'), np.full((2, 2), np.nan), float('nan'), float('nan'), float('nan'), [], min_angle, False, reason)


def triangulate(observations) -> Triangulation:
  """Weighted least-squares intersection of bearing lines.

  observations: list of (lat, lon, bearing_deg, sigma_deg). Lines are solved in ENU about the mean
  observer; each line has normal n=(cos b, -sin b) and weight 1/(d*sigma_rad)^2, with d the distance
  from observer to solution (two iterations starting at d=100 m).
  """
  obs = [tuple(map(float, o)) for o in observations]
  if len(obs) < 2:
    return _nan_tri('need at least 2 observations')
  # max pairwise intersection angle (lines, so 0..90)
  angs = []
  for (_, _, b1, _), (_, _, b2, _) in itertools.combinations(obs, 2):
    d = abs(wrap180(b1 - b2)) % 180.0
    angs.append(min(d, 180.0 - d))
  max_ang, min_ang = max(angs), min(angs)
  if max_ang < 10.0:
    return _nan_tri(f'bearings nearly parallel (max intersection angle {max_ang:.1f} deg < 10 deg)', min_ang)

  lat0 = float(np.mean([o[0] for o in obs]))
  lon0 = float(np.mean([o[1] for o in obs]))
  e, nn = to_enu(lat0, lon0, np.array([o[0] for o in obs]), np.array([o[1] for o in obs]))
  O = np.column_stack([e, nn])
  b = np.radians([o[2] for o in obs])
  sig = np.radians([max(o[3], 1e-3) for o in obs])
  A = np.column_stack([np.cos(b), -np.sin(b)])
  rhs = np.sum(A * O, axis=1)
  d = np.full(len(obs), 100.0)
  p = np.zeros(2)
  cov = np.full((2, 2), np.nan)
  for _ in range(3):  # initial solve + two re-weightings
    W = 1.0 / (d * sig) ** 2
    N = A.T @ (A * W[:, None])
    try:
      cov = np.linalg.inv(N)
    except np.linalg.LinAlgError:
      return _nan_tri('singular geometry', min_ang)
    p = cov @ (A.T @ (W * rhs))
    d = np.maximum(np.linalg.norm(p - O, axis=1), 1.0)
  resid = A @ p - rhs
  if len(obs) > 2:
    W = 1.0 / (d * sig) ** 2
    chi2 = float(np.sum(W * resid ** 2) / (len(obs) - 2))
    # scale up when the residuals show the sigmas were optimistic, never down: with few lines a small chi2 is luck,
    # not evidence of better-than-stated bearings
    cov = cov * max(chi2, 1.0)
  dirs = np.column_stack([np.sin(b), np.cos(b)])
  behind = np.sum((p - O) * dirs, axis=1) < 0
  w, v = np.linalg.eigh(cov)
  w = np.clip(w, 0.0, None)
  major = v[:, 1]
  orient = wrap360(math.degrees(math.atan2(major[0], major[1])))
  lat, lon = from_enu(lat0, lon0, p[0], p[1])
  ok, reason = True, ''
  if np.any(behind):
    ok, reason = False, f'solution lies behind observer(s) {list(np.nonzero(behind)[0].tolist())}'
  return Triangulation(lat, lon, cov, float(math.sqrt(w[1])), float(math.sqrt(w[0])), orient,
                       [float(r) for r in resid], min_ang, ok, reason)
