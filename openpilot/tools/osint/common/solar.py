"""Sun position from the NOAA Solar Calculator equations (after Meeus, Astronomical
Algorithms, 2nd ed.). Accuracy is about 0.01 deg for years 1800-2100, far finer
than a shadow can be measured in dashcam footage.
"""
from datetime import datetime, UTC

import numpy as np

from openpilot.tools.osint.common.geo import wrap180, wrap360


def _refraction_deg(el):
  """NOAA piecewise atmospheric refraction correction (degrees) for true elevation el (degrees)."""
  el = np.asarray(el, dtype=float)
  te = np.tan(np.radians(el))
  with np.errstate(divide='ignore', invalid='ignore'):
    r_hi = 58.1 / te - 0.07 / te ** 3 + 0.000086 / te ** 5
  r_mid = 1735.0 + el * (-518.2 + el * (103.4 + el * (-12.79 + el * 0.711)))
  r_lo = -20.772 / np.where(te == 0, 1e-12, te)
  r = np.where(el > 85.0, 0.0, np.where(el > 5.0, r_hi, np.where(el > -0.575, r_mid, r_lo)))
  return r / 3600.0


def sun_position(utc_s, lat_deg, lon_deg, refraction: bool = True):
  """(azimuth_deg clockwise from north, elevation_deg) of the sun; vectorized over utc_s."""
  t = np.asarray(utc_s, dtype=float)
  jd = t / 86400.0 + 2440587.5
  T = (jd - 2451545.0) / 36525.0
  L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360.0
  M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
  e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
  Mr = np.radians(M)
  C = np.sin(Mr) * (1.914602 - T * (0.004817 + 0.000014 * T)) + np.sin(2 * Mr) * (0.019993 - 0.000101 * T) + np.sin(3 * Mr) * 0.000289
  true_long = L0 + C
  omega = 125.04 - 1934.136 * T
  app_long = true_long - 0.00569 - 0.00478 * np.sin(np.radians(omega))
  seconds = 21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))
  eps0 = 23.0 + (26.0 + seconds / 60.0) / 60.0
  eps = eps0 + 0.00256 * np.cos(np.radians(omega))
  decl = np.degrees(np.arcsin(np.sin(np.radians(eps)) * np.sin(np.radians(app_long))))
  y = np.tan(np.radians(eps / 2.0)) ** 2
  L0r = np.radians(L0)
  eq_time = 4.0 * np.degrees(y * np.sin(2 * L0r) - 2 * e * np.sin(Mr) + 4 * e * y * np.sin(Mr) * np.cos(2 * L0r)
                             - 0.5 * y * y * np.sin(4 * L0r) - 1.25 * e * e * np.sin(2 * Mr))
  minutes_utc = (t % 86400.0) / 60.0
  tst = (minutes_utc + eq_time + 4.0 * np.asarray(lon_deg, dtype=float)) % 1440.0
  ha = np.where(tst / 4.0 < 0, tst / 4.0 + 180.0, tst / 4.0 - 180.0)
  latr, decr, har = np.radians(lat_deg), np.radians(decl), np.radians(ha)
  cos_z = np.clip(np.sin(latr) * np.sin(decr) + np.cos(latr) * np.cos(decr) * np.cos(har), -1.0, 1.0)
  zen = np.degrees(np.arccos(cos_z))
  el = 90.0 - zen
  # azimuth clockwise from north
  az = np.degrees(np.arctan2(np.sin(har), np.cos(har) * np.sin(latr) - np.tan(decr) * np.cos(latr))) + 180.0
  az = az % 360.0
  if refraction:
    el = el + _refraction_deg(el)
  if np.ndim(az) == 0:
    return float(az), float(el)
  return az, el


def day_phase(el_deg) -> str:
  el = float(el_deg)
  if el > -0.833:
    return 'day'
  if el > -6:
    return 'civil twilight'
  if el > -12:
    return 'nautical twilight'
  if el > -18:
    return 'astronomical twilight'
  return 'night'


def shadow(az_deg, el_deg) -> tuple[float, float | None]:
  """(shadow azimuth deg, shadow length / object height). Ratio is None when the sun is at or below 0.5 deg."""
  ratio = None if el_deg <= 0.5 else float(1.0 / np.tan(np.radians(el_deg)))
  return wrap360(az_deg + 180.0), ratio


def solve_shadow_azimuth(lat, lon, day_utc: str, shadow_az_deg: float, tol_deg: float, step_s: float = 30.0) -> list[tuple[float, float]]:
  """UTC windows (start_s, end_s) on day_utc (YYYY-MM-DD) when the shadow azimuth is within tol_deg of shadow_az_deg."""
  d0 = datetime.fromisoformat(day_utc[:10]).replace(tzinfo=UTC).timestamp()

  def ok(t):
    az, el = sun_position(t, lat, lon)
    saz = np.asarray(az) + 180.0
    return (np.asarray(el) > 0.5) & (np.abs(wrap180(saz - shadow_az_deg)) <= tol_deg)

  ts = np.arange(d0, d0 + 86400.0 + 1e-9, step_s)
  good = ok(ts)

  def edge(a, b, a_good):
    # bisection between a and b where ok() changes; returns the boundary time
    while b - a > 1.0:
      mid = (a + b) / 2.0
      if bool(ok(mid)) == a_good:
        a = mid
      else:
        b = mid
    return (a + b) / 2.0

  wins = []
  i = 0
  n = len(ts)
  while i < n:
    if not good[i]:
      i += 1
      continue
    j = i
    while j + 1 < n and good[j + 1]:
      j += 1
    start = ts[i] if i == 0 else edge(ts[i - 1], ts[i], False)
    end = ts[j] if j == n - 1 else edge(ts[j], ts[j + 1], True)
    wins.append((float(start), float(end)))
    i = j + 1
  return wins
