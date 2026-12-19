"""Monotonic-to-UTC timebase with a stated uncertainty.

GNSS time (GpsLocationData.unixTimestampMillis) is the independent reference; the
device's own wall clock (clocks.wallTimeNanos) is controlled by the device owner
and is only compared against it.

Clock domains: C++ publishers (EncodeIdx, camera states) stamp logMonoTime from
CLOCK_BOOTTIME and Python publishers (GPS, clocks) from CLOCK_MONOTONIC. They are
equal unless the device suspended during the recording; a suspend shows up as a
TIMEBASE_BREAK between two fitted pieces.
"""
import itertools
from dataclasses import asdict, dataclass, field
from datetime import datetime, UTC

import numpy as np

from openpilot.tools.osint.common.gnss import ANDROID_UTC_UNCERTAINTY_S, QCOM_UTC_UNCERTAINTY_S, UBLOX_LATENCY_S, GpsFix

MIN_PAIRS = 10
SLOPE_TOL_PPM = 200
BREAK_STEP_S = 0.5
BREAK_PERSIST = 3
OUTLIER_K = 5.0
MAX_EXTRAPOLATE_S = 120.0
MAD_SCALE = 1.4826
_BREAK_WINDOW = 15
_MAX_PAIRS = 20000


@dataclass
class Piece:
  mono_start_s: float
  mono_end_s: float
  offset_s: float
  slope: float
  n_pairs: int
  mad_s: float
  max_abs_resid_s: float

  def utc(self, mono_s: float) -> float:
    return self.offset_s + self.slope * mono_s


@dataclass
class Timebase:
  source: str
  pieces: list[Piece] = field(default_factory=list)
  uncertainty_s: float = float('inf')
  drift_ppm: float = 0.0
  flags: list[str] = field(default_factory=list)
  n_rejected: int = 0
  notes: list[str] = field(default_factory=list)

  def utc(self, mono_s: float) -> float | None:
    """UTC seconds for a monotonic time (s). Extrapolates at most 120 s outside a fitted piece, else None."""
    if not self.pieces:
      return None
    best, best_d = None, float('inf')
    for p in self.pieces:
      if p.mono_start_s <= mono_s <= p.mono_end_s:
        return p.utc(mono_s)
      d = p.mono_start_s - mono_s if mono_s < p.mono_start_s else mono_s - p.mono_end_s
      if d < best_d:
        best, best_d = p, d
    if best is None or best_d > MAX_EXTRAPOLATE_S:
      return None
    return best.utc(mono_s)

  def to_json(self) -> dict:
    d = asdict(self)
    d['uncertainty_s'] = None if not np.isfinite(self.uncertainty_s) else self.uncertainty_s
    d['thresholds'] = {'MIN_PAIRS': MIN_PAIRS, 'SLOPE_TOL_PPM': SLOPE_TOL_PPM, 'BREAK_STEP_S': BREAK_STEP_S,
                       'BREAK_PERSIST': BREAK_PERSIST, 'OUTLIER_K': OUTLIER_K, 'MAX_EXTRAPOLATE_S': MAX_EXTRAPOLATE_S}
    return d

  @staticmethod
  def from_json(d) -> 'Timebase':
    unc = d.get('uncertainty_s')
    return Timebase(source=d['source'], pieces=[Piece(**p) for p in d.get('pieces', [])],
                    uncertainty_s=float('inf') if unc is None else float(unc), drift_ppm=float(d.get('drift_ppm', 0.0)),
                    flags=list(d.get('flags', [])), n_rejected=int(d.get('n_rejected', 0)), notes=list(d.get('notes', [])))


def _theil_sen(m: np.ndarray, u: np.ndarray) -> tuple[float, float]:
  n = len(m)
  if n < 2:
    return float(np.median(u - m)) if n else 0.0, 1.0
  rng = np.random.default_rng(0)
  if n * (n - 1) // 2 <= _MAX_PAIRS:
    i, j = np.triu_indices(n, 1)
  else:
    i = rng.integers(0, n, _MAX_PAIRS)
    j = rng.integers(0, n, _MAX_PAIRS)
  dm = m[j] - m[i]
  ok = np.abs(dm) > 1.0
  if np.any(ok):
    b = float(np.median((u[j][ok] - u[i][ok]) / dm[ok]))
  else:
    b = 1.0
  a = float(np.median(u - b * m))
  return a, b


def _fit_piece(m: np.ndarray, u: np.ndarray) -> tuple[Piece, int]:
  a, b = _theil_sen(m, u)
  r = u - (a + b * m)
  mad = float(np.median(np.abs(r - np.median(r))))
  thr = max(OUTLIER_K * MAD_SCALE * mad, 0.05)
  keep = np.abs(r) <= thr
  n_rej = int(np.sum(~keep))
  if n_rej and np.sum(keep) >= 2:
    m2, u2 = m[keep], u[keep]
    a, b = _theil_sen(m2, u2)
  else:
    m2, u2 = m, u
  r = u2 - (a + b * m2)
  mad = float(np.median(np.abs(r - np.median(r)))) if len(r) else 0.0
  return Piece(float(m.min()), float(m.max()), a, b, int(len(m2)), mad, float(np.max(np.abs(r))) if len(r) else 0.0), n_rej


def _find_breaks(m: np.ndarray, u: np.ndarray) -> list[int]:
  """Indices where a persistent step in (utc - mono) starts. Uses the offset about a unit-slope clock so a biased global slope cannot fake a step."""
  off = u - m
  breaks: list[int] = []
  start = 0
  i = 1
  while i < len(off):
    win = off[max(start, i - _BREAK_WINDOW):i]
    med = float(np.median(win))
    if abs(off[i] - med) > BREAK_STEP_S:
      run = off[i:i + BREAK_PERSIST]
      if len(run) == BREAK_PERSIST and np.all(np.abs(run - med) > BREAK_STEP_S) and np.ptp(run) <= BREAK_STEP_S:
        breaks.append(i)
        start = i
        i += BREAK_PERSIST
        continue
    i += 1
  return breaks


def fit_timebase(fixes: list[GpsFix], clocks=None, allow_system_clock: bool = False) -> Timebase:
  """Fit UTC = offset + slope*mono (piecewise) from GNSS fixes; optionally fall back to the device clock."""
  pairs = sorted((f.mono_s, f.utc_ms / 1000.0, f.source) for f in fixes
                 if f.has_fix and f.utc_ms is not None and not (f.lat == 0 and f.lon == 0))
  if len(pairs) < 2:
    if allow_system_clock and clocks:
      cs = sorted((c.mono / 1e9, c.wall_ns / 1e9) for c in clocks if c.valid and c.wall_ns > 0)
      if cs:
        m = np.array([c[0] for c in cs])
        u = np.array([c[1] for c in cs])
        p, n_rej = _fit_piece(m, u)
        return Timebase('system-clock', [p], 10.0, (p.slope - 1.0) * 1e6, ['SYSTEM_CLOCK_ONLY'], n_rej,
                        ['no usable GNSS time; using the device wall clock', 'the device owner controls this clock'])
    return Timebase('none', [], float('inf'), 0.0, ['NO_TIME_SOURCE'], 0, ['no usable GNSS time pairs'])

  sources = {p[2] for p in pairs}
  if sources == {'ublox'}:
    source, lat_bound = 'gnss-ublox', UBLOX_LATENCY_S
  elif sources == {'qcomdiag'}:
    source, lat_bound = 'gnss-qcomdiag', QCOM_UTC_UNCERTAINTY_S
  elif sources == {'android'}:
    source, lat_bound = 'gnss-android', ANDROID_UTC_UNCERTAINTY_S
  else:
    source, lat_bound = 'gnss-other', QCOM_UTC_UNCERTAINTY_S
  m = np.array([p[0] for p in pairs])
  u = np.array([p[1] for p in pairs])
  flags: list[str] = []
  notes: list[str] = []
  bks = _find_breaks(m, u)
  bounds = [0, *bks, len(m)]
  pieces: list[Piece] = []
  n_rej = 0
  for s, e in itertools.pairwise(bounds):
    if e - s < 1:
      continue
    p, r = _fit_piece(m[s:e], u[s:e])
    pieces.append(p)
    n_rej += r
  for b in bks:
    step = (u[b] - m[b]) - float(np.median((u - m)[max(0, b - _BREAK_WINDOW):b]))
    notes.append(f'TIMEBASE_BREAK at mono {m[b]:.3f} s (step {step:+.3f} s)')
  if bks:
    flags.append('TIMEBASE_BREAK')
  longest = max(pieces, key=lambda p: p.mono_end_s - p.mono_start_s)
  drift = (longest.slope - 1.0) * 1e6
  mad = max(p.mad_s for p in pieces)
  unc = max(3 * MAD_SCALE * mad, lat_bound)
  if source == 'gnss-android':
    notes.append('Android location (2018 EON) UTC is whole seconds at 1 Hz; on comma2k19 it agrees with the u-blox fit to 0.06 s')
  if source == 'gnss-qcomdiag':
    flags.append('QCOM_LEAP_HARDCODED')
    notes.append('qcomdiag UTC uses a leap-second count hardcoded in openpilot; a stale value shifts all times by whole seconds')
  if any(abs(p.slope - 1.0) * 1e6 > SLOPE_TOL_PPM for p in pieces):
    flags.append('SLOPE_OUT_OF_RANGE')
  if len(pairs) < MIN_PAIRS:
    flags.append('FEW_PAIRS')
  return Timebase(source, pieces, float(unc), float(drift), flags, n_rej, notes)


def compare_clocks(tb: Timebase, clocks, step_s: float = 2.0) -> dict:
  """Compare device wall clock samples to the timebase: delta = wall - utc(mono)."""
  deltas = []
  invalid = 0
  for c in sorted(clocks, key=lambda c: c.mono):
    if not c.valid:
      invalid += 1
    t = tb.utc(c.mono / 1e9)
    if t is None:
      continue
    deltas.append([c.mono / 1e9, c.wall_ns / 1e9 - t, bool(c.valid)])
  steps = []
  for a, b in itertools.pairwise(deltas):
    if abs(b[1] - a[1]) > step_s:
      steps.append({'mono_s': b[0], 'delta_before_s': a[1], 'delta_after_s': b[1]})
  vals = [d[1] for d in deltas if d[2]]
  return {
    'n': len(deltas),
    'median_delta_s': float(np.median(vals)) if vals else None,
    'max_abs_delta_s': float(np.max(np.abs(vals))) if vals else None,
    'invalid_count': invalid,
    'steps': steps,
    'deltas': deltas,
  }


def iso_utc(t: float, ms: bool = True) -> str:
  """UTC seconds -> ISO 8601 string with 'Z'."""
  dt = datetime.fromtimestamp(t, UTC)
  s = dt.isoformat(timespec='milliseconds' if ms else 'seconds')
  return s.replace('+00:00', 'Z')


def parse_iso_utc(s: str) -> float:
  """ISO 8601 (Z or offset; naive means UTC) -> UTC seconds."""
  s = s.strip()
  if s.endswith(('Z', 'z')):
    s = s[:-1] + '+00:00'
  dt = datetime.fromisoformat(s)
  if dt.tzinfo is None:
    dt = dt.replace(tzinfo=UTC)
  return dt.timestamp()
