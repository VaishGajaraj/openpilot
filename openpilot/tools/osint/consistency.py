#!/usr/bin/env python3
"""consistency: does the GNSS track agree with sensors that do not depend on GNSS?

Before relying on the GPS "where" and "when" of your own openpilot drive, this
tool compares the GNSS track with wheel speed (carState), visual odometry from
the road camera (cameraOdometry), the gyro and the receiver's own health
telemetry. Disagreement points to GNSS jamming or spoofing, spliced or reordered
logs, or log and video from different drives. Agreement is reported as
"no indicators found"; it never establishes that a recording is genuine.

Checks: SPEED_WHEEL (GNSS vs wheel speed), GNSS_WHEEL_LAG (time offset between the
two speed profiles: re-timed or spliced GPS), TELEPORT (impossible steps, and wheel
speed + gyro dead reckoning across GPS gaps), SPEED_VO, YAW_RATE, YAW_RATE_VO,
STANDSTILL_MOTION, GNSS_HEALTH (jamming indicator, AGC, antenna) and
GNSS_SPOOF_HEURISTICS (signal strengths, time steps, jumps at AGC changes).

  consistency.py ROUTE... [-o consistency.json] [--geojson flags.geojson] [--csv timeline.csv]
                 [--prefer rlog|qlog] [--grid-hz 10] [--threshold NAME=VALUE ...]

Exit codes: 0 every check that ran passed, 1 a WARN, 2 a FAIL, 3 insufficient
data (no usable GPS, or no logs found).

This tool analyses only the owner's own vehicle telemetry. It must not be used
to track other people or vehicles.
"""
import argparse
import dataclasses
import itertools
import json
import math
import sys
from dataclasses import dataclass, field

import numpy as np

from openpilot.tools.osint.common import TOOLKIT_VERSION, evidence, export, geo, gnss, logio, privacy, segments, timebase
from openpilot.tools.osint.common.report import Check, Report, Status

TOOL = 'consistency'
TOOL_VERSION = f'{TOOLKIT_VERSION}+consistency.1'
EXIT_INSUFFICIENT = 3
MAX_GRID_HZ = 100.0  # the gyro logs at ~104 Hz; a finer grid adds nothing

# Defaults checked against real recordings (comma2k19 2018 segment, CI drives A and B of January 2021; the measured
# values are quoted below and asserted in tests/test_consistency.py). Every value is written to the output; cite it.
THRESHOLDS: dict[str, float] = {
  'min_valid_s': 30.0,              # a check with less valid data is SKIP
  'gps_max_gap_s': 2.0,             # GPS is never interpolated across a longer gap
  'stream_max_gap_s': 1.0,          # other streams: max(this, 2.5 x their median sample interval)
  'min_interval_s': 3.0,            # A, C, E: a disagreement must persist this long
  'warn_frac': 0.05,                # A, C, D: flagged time below this fraction of valid time is WARN, above is FAIL
  # A SPEED_WHEEL. Real wheel speed reads 0.8% (comma2k19) and 1.2% (drive A) below GNSS; tread wear moves it ~2%, and
  # opendbc corrects known per-model wheel-speed errors of up to 3.5% (CarParams.wheelSpeedFactor), which older logs and
  # uncorrected models still carry. 8% leaves room for both; ~8% total disagreement FAILs on the real drives.
  'speed_abs_mps': 1.0,
  'speed_rel': 0.08,
  'speed_acc_k': 3.0,
  'speed_acc_unknown_mps': 1.5,     # fixes without speedAccuracy: the real 2018 Android stream is off by 1.4 m/s rms, 4.6 max
  # A2 GNSS_WHEEL_LAG. Real u-blox speed lags wheel speed by 0.15 s (comma2k19, drive A) and 0.25 s (drive B).
  'lag_search_s': 5.0,              # offsets searched, +-
  'lag_step_s': 0.05,
  'lag_min_s': -0.3,                # plausible receiver latency; outside it the GNSS and wheel streams are offset in time
  'lag_max_s': 0.8,
  'lag_window_s': 120.0,
  'lag_min_speed_std_mps': 0.3,     # a steadier speed cannot resolve an offset
  'lag_min_contrast': 1.3,          # rms 0.5 s away from the best offset / rms at the best offset (real drives: 1.6-8)
  # B TELEPORT
  'teleport_max_mps': 70.0,
  'teleport_hacc_k': 3.0,
  'teleport_default_hacc_m': 10.0,
  'teleport_margin_m': 5.0,
  'teleport_max_accel_mps2': 12.0,
  'teleport_min_dt_s': 0.05,
  # B2 dead reckoning across GPS gaps longer than gps_max_gap_s: wheel speed and gyro from the GNSS course at the gap start
  'dr_rel': 0.05,                   # allowed error as a fraction of the wheel distance across the gap
  'dr_min_speed_mps': 3.0,          # below this the GNSS course at the gap start is not usable
  'dr_max_gap_s': 60.0,             # longer gaps are not dead reckoned: real error grows with the gap (gyro bias), from
                                    # <= 1.7% of the distance over 20 s to 2.5% over 50 s (comma2k19); not measured beyond
  # C SPEED_VO
  'vo_min_speed_mps': 2.0,
  'vo_abs_mps': 1.5,
  'vo_std_k': 3.0,
  # D YAW_RATE / YAW_RATE_VO
  'yaw_min_speed_mps': 5.0,
  'yaw_smooth_s': 1.0,
  'yaw_window_s': 30.0,
  'yaw_turn_dps': 3.0,
  'yaw_min_r': 0.8,
  'yaw_min_std_dps': 0.5,           # below this the Pearson r is not meaningful (steady turn); only RMS is used
  'yaw_max_rms_dps': 3.0,
  'heading_span_s': 10.0,
  'heading_max_diff_deg': 10.0,
  'gyro_bias_min_s': 3.0,           # stationary time needed to estimate the gyro bias
  # E STANDSTILL_MOTION
  'standstill_v_ego_mps': 0.2,
  'standstill_v_gps_mps': 3.0,
  # F GNSS_HEALTH. Real jamInd: 4-13 (drive A), 14-50 (drive B, receiver cold start).
  'jam_ind_max': 100.0,             # u-blox MON-HW jamInd, 0-255
  'agc_drop_frac': 0.30,
  'health_min_s': 5.0,
  # G GNSS_SPOOF_HEURISTICS. Real u-blox C/N0 spread per epoch (std, 5th percentile): 3.7 dB-Hz (comma2k19), 4.7 (A),
  # 1.6 (B: 4-7 satellites at cold start; its longest run below 2 dB-Hz lasts 1.4 s). Real max C/N0: 52 dB-Hz.
  'cno_min_svs': 6.0,
  'cno_min_std_dbhz': 2.0,
  'cno_max_dbhz': 55.0,
  'agc_change_frac': 0.30,
  'step_agc_window_s': 10.0,
  'time_step_s': 1.0,
}

LIMITATIONS = [
  'These are indicators, not a verdict: agreement means no indicators were found, not that the recording is genuine.',
  'A careful spoofer, or a log regenerated in full with consistent sensors, can pass every check.',
  'Tunnels, urban canyons, multipath, wheel slip, tyre wear and gyro bias cause real disagreements; ' +
  'read the h_acc and the scene before drawing conclusions.',
  'Thresholds were checked on three real drives only (one from 2018, two from 2021); cite the values written in this output.',
  'Qualcomm carrier-to-noise units are unverified (on a real 2018 log they read ~24 dB below the u-blox receiver), so the ' +
  'strong-signal rule is not applied to them and the other spoofing heuristics are less certain on Qualcomm devices.',
  'A time offset between GNSS and wheel speed can also come from a device suspend (CLOCK_BOOTTIME vs CLOCK_MONOTONIC ' +
  'publishers); chrono.py reports those as TIMEBASE_BREAK.',
  'Outputs contain exact positions and times of the drive (possibly your home); fuzz or crop them (redact.py) before publishing.',
  'UTC labels come from the GNSS-derived timebase; if the GNSS time itself is in question, rely on mono_s.',
  'This tool analyses only your own vehicle telemetry and must not be used to track other people or vehicles.',
]

CHECK_ORDER = ('SPEED_WHEEL', 'GNSS_WHEEL_LAG', 'TELEPORT', 'SPEED_VO', 'YAW_RATE', 'YAW_RATE_VO', 'STANDSTILL_MOTION', 'GNSS_HEALTH',
               'GNSS_SPOOF_HEURISTICS')

CSV_HEADER = ['mono_s', 'utc_iso', 'v_gps', 'v_ego', 'v_vo', 'yaw_gnss_dps', 'yaw_gyro_dps', 'yaw_vo_dps', 'jam_ind', 'cno_std', 'flags']


# ---------------------------------------------------------------- resampling helpers

def interp_gapped(ts, vs, grid: np.ndarray, max_gap: float) -> np.ndarray:
  """np.interp onto grid; NaN outside [ts[0], ts[-1]] and between samples more than max_gap apart."""
  ts = np.asarray(ts, dtype=float)
  vs = np.asarray(vs, dtype=float)
  ok = np.isfinite(ts) & np.isfinite(vs)
  ts, vs = ts[ok], vs[ok]
  out = np.full(grid.shape, np.nan)
  if len(ts) == 0 or len(grid) == 0:
    return out
  order = np.argsort(ts, kind='stable')
  ts, vs = ts[order], vs[order]
  out = np.interp(grid, ts, vs)
  idx = np.searchsorted(ts, grid, side='right')
  lo = np.clip(idx - 1, 0, len(ts) - 1)
  hi = np.clip(idx, 0, len(ts) - 1)
  exact = ts[lo] == grid
  bad = (grid < ts[0]) | (grid > ts[-1]) | ((ts[hi] - ts[lo] > max_gap) & ~exact)
  out[bad] = np.nan
  return out


def stream_gap(ts, base: float) -> float:
  """Gap limit for a sensor stream: base, widened for streams that are sparse by design (qlog decimation)."""
  if len(ts) < 2:
    return base
  d = np.diff(np.sort(np.asarray(ts, dtype=float)))
  d = d[d > 0]
  return max(base, 2.5 * float(np.median(d))) if len(d) else base


def moving_mean(x: np.ndarray, k: int) -> np.ndarray:
  """Centered moving mean over k samples; NaN where the window holds a NaN or runs off the ends."""
  k = max(1, int(k))
  n = len(x)
  out = np.full(n, np.nan)
  if k == 1:
    return x.astype(float).copy()
  if n < k:
    return out
  bad = ~np.isfinite(x)
  cs = np.concatenate([[0.0], np.cumsum(np.where(bad, 0.0, x))])
  cb = np.concatenate([[0], np.cumsum(bad)])
  half = k // 2
  for_i = np.arange(half, n - (k - 1 - half))
  s = cs[for_i - half + k] - cs[for_i - half]
  b = cb[for_i - half + k] - cb[for_i - half]
  out[for_i] = np.where(b == 0, s / k, np.nan)
  return out


def runs(mask: np.ndarray, t: np.ndarray, dt: float, min_dur: float) -> list[tuple[int, int]]:
  """Index ranges [i0, i1] of consecutive True whose duration (t[i1] - t[i0] + dt) is at least min_dur."""
  out = []
  n = len(mask)
  i = 0
  while i < n:
    if not mask[i]:
      i += 1
      continue
    j = i
    while j + 1 < n and mask[j + 1]:
      j += 1
    if t[j] - t[i] + dt >= min_dur - 1e-9:
      out.append((i, j))
    i = j + 1
  return out


def merge_spans(spans: list[tuple[float, float]], join_s: float = 0.0) -> list[tuple[float, float]]:
  out: list[list[float]] = []
  for a, b in sorted(spans):
    if out and a <= out[-1][1] + join_s:
      out[-1][1] = max(out[-1][1], b)
    else:
      out.append([a, b])
  return [(a, b) for a, b in out]


def unwrap_finite_deg(arr) -> np.ndarray:
  """Unwrap degrees over the finite values only; a NaN stays NaN and does not poison the values after it."""
  a = np.asarray(arr, dtype=float)
  out = np.full(a.shape, np.nan)
  ok = np.isfinite(a)
  if ok.any():
    out[ok] = geo.unwrap_deg(a[ok])
  return out


def _fin(x, default: float = 0.0) -> float:
  return float(x) if x is not None and math.isfinite(x) else default


def _f(x) -> float | None:
  if x is None:
    return None
  x = float(x)
  return x if math.isfinite(x) else None


# ---------------------------------------------------------------- data on the grid

@dataclass
class Series:
  grid_hz: float
  t: np.ndarray
  lat: np.ndarray
  lon: np.ndarray
  v_gps: np.ndarray
  speed_acc: np.ndarray
  course_unwrapped: np.ndarray
  v_ego: np.ndarray
  standstill: np.ndarray
  v_vo: np.ndarray
  v_vo_std: np.ndarray
  yaw_gnss: np.ndarray
  yaw_gyro: np.ndarray
  yaw_gyro_raw: np.ndarray
  yaw_vo: np.ndarray
  yaw_vo_raw: np.ndarray
  jam_ind: np.ndarray
  cno_std: np.ndarray
  gyro_source: str | None = None
  gyro_bias_dps: float | None = None
  gnss_lag_s: float = 0.0
  fix_interval_s: float = 0.1       # median GPS fix interval

  def min_run_s(self, th: dict) -> float:
    """A disagreement must last min_interval_s and span at least two fixes (one bad 0.5 Hz fix spoils 4 s of grid)."""
    return max(th['min_interval_s'], 2 * self.fix_interval_s + self.dt)

  @property
  def dt(self) -> float:
    return 1.0 / self.grid_hz


@dataclass
class Interval:
  check_id: str
  mono_start: float
  mono_end: float
  magnitude: float
  detail: str
  severity: str = 'warn'  # 'warn' or 'bad'
  utc_start: str | None = None
  utc_end: str | None = None
  lat: float | None = None
  lon: float | None = None


@dataclass
class Result:
  check: Check
  intervals: list[Interval] = field(default_factory=list)
  stats: dict = field(default_factory=dict)


def _dur(sec: float) -> str:
  return f'{sec:.0f} s' if sec < 90 else f'{sec / 60:.1f} min'


def usable_fixes(fixes) -> list[gnss.GpsFix]:
  """Usable fixes with no jump filter (a jump is exactly what TELEPORT must see).

  A stream that never logged its fix flag (2018 u-blox, Android) was judged by gnss.apply_fix_evidence, which also
  rejects a fix whose neighbours imply an impossible speed; that is a jump filter, so here such fixes are judged by
  their own values only (gnss.fix_evidence). On the real comma2k19 segment, one fix moved 1.1 km was otherwise dropped
  silently and TELEPORT passed."""
  fixes = [dataclasses.replace(f, has_fix=gnss.fix_evidence(f)) if f.fix_basis == 'evidence' else f for f in fixes]
  kept, _ = gnss.filter_fixes(fixes, max_jump_mps=float('inf'))
  out = []
  for f in kept:
    if out and f.mono_s <= out[-1].mono_s:
      continue
    out.append(f)
  return out


def gps_gap_limit(fixes: list[gnss.GpsFix], th: dict) -> float:
  """Longest GPS step that is not a gap: gps_max_gap_s, widened to 1.25 x the median fix interval for streams sparse by
  design (the real 2018 Android stream logs a fix every 2.00 +- 0.03 s, which a flat 2 s limit splits at random)."""
  if len(fixes) < 2:
    return th['gps_max_gap_s']
  d = np.diff([f.mono_s for f in fixes])
  d = d[d > 0]
  return max(th['gps_max_gap_s'], 1.25 * float(np.median(d))) if len(d) else th['gps_max_gap_s']


def cno_epochs(drive: logio.Drive, min_svs: int) -> list[tuple[float, float, float, str]]:
  """(mono_s, std, max, source) per raw GNSS epoch with at least min_svs tracked satellites, sorted by (source, time).

  Each receiver is its own series: comma2k19 logs the u-blox receiver at 10 Hz and the phone's Qualcomm receiver at
  ~1 Hz, the latter as several reports with the same logMonoTime, which are merged into one epoch here."""
  per: dict[tuple[str, int], list[float]] = {}
  for h in drive.gnss_health:
    if h.cno:
      per.setdefault((h.source, h.mono), []).extend(x for x in h.cno if x > 0)
  out = []
  for (src, mono), cs in sorted(per.items()):
    if len(cs) >= min_svs:
      c = np.array(cs, dtype=float)
      out.append((mono / 1e9, float(np.std(c)), float(np.max(c)), src))
  return out


def hw_status(drive: logio.Drive) -> list[logio.GnssHealth]:
  return [h for h in drive.gnss_health if h.jam_ind is not None or h.agc_cnt is not None or h.a_status is not None]


def agc_reported(hs: list[logio.GnssHealth]) -> bool:
  """False when every AGC count is 0 or missing: drive B's receiver logs agcCnt 0 on all 60 MON-HW messages (cold
  start, flags 0) while drive A's logs 234; a constant 0 is an unreported value, not a measurement."""
  return any(h.agc_cnt for h in hs)


def build_series(drive: logio.Drive, fixes: list[gnss.GpsFix], grid_hz: float, th: dict, lag_s: float = 0.0) -> Series:
  """Every stream on one grid over the GNSS span. lag_s is the receiver latency (GNSS_WHEEL_LAG): GNSS speed and
  course are moved back by it so they line up with the other sensors; positions are not moved."""
  t0, t1 = fixes[0].mono_s, fixes[-1].mono_s
  n = int(math.floor((t1 - t0) * grid_hz + 1e-9)) + 1
  t = t0 + np.arange(n) / grid_hz
  gt = np.array([f.mono_s for f in fixes])
  gg = th['gps_max_gap_s']

  def gps(vals, shift=0.0):
    return interp_gapped(gt - shift, vals, t, gg)

  lat = gps([f.lat for f in fixes])
  lon = gps(np.unwrap(np.array([f.lon for f in fixes]), period=360.0))
  lon = (lon + 180.0) % 360.0 - 180.0
  v_gps = gps([f.speed for f in fixes], lag_s)
  sacc = gps([f.speed_acc if f.speed_acc is not None else th['speed_acc_unknown_mps'] for f in fixes], lag_s)
  course = gps(unwrap_finite_deg([f.course_deg for f in fixes]), lag_s)

  base = th['stream_max_gap_s']

  def stream(ts_ns, vals):
    ts = np.asarray(ts_ns, dtype=float) / 1e9
    return interp_gapped(ts, vals, t, stream_gap(ts, base))

  car = drive.car
  v_ego = stream([c.mono for c in car], [c.v_ego for c in car])
  standstill = stream([c.mono for c in car], [1.0 if c.standstill else 0.0 for c in car])
  vo = drive.vo
  v_vo = stream([s.mono for s in vo], [s.trans_x for s in vo])
  v_vo_std = stream([s.mono for s in vo], [s.trans_x_std for s in vo])
  yaw_vo_raw = stream([s.mono for s in vo], [math.degrees(s.rot_z) for s in vo])

  gyro_src = None
  if drive.gyro:
    yaw_gyro_raw = stream([g.mono for g in drive.gyro], [math.degrees(g.z) for g in drive.gyro])
    gyro_src = 'gyroscope'
  else:
    mot = [m for m in drive.motion if m.valid]
    yaw_gyro_raw = stream([m.mono for m in mot], [math.degrees(m.yaw_rate) for m in mot])
    gyro_src = 'deviceMotion' if mot else None

  # gyroUncalibrated has a bias; estimate it only where wheels AND GNSS agree the car is stopped
  stopped = np.isfinite(yaw_gyro_raw) & np.isfinite(v_gps) & (v_gps < 0.5)
  if np.isfinite(v_ego).any():
    stopped &= np.isfinite(v_ego) & (v_ego < 0.1)
  bias = None
  if stopped.sum() / grid_hz >= th['gyro_bias_min_s']:
    bias = float(np.median(yaw_gyro_raw[stopped]))
    yaw_gyro_raw = yaw_gyro_raw - bias

  k = max(1, round(th['yaw_smooth_s'] * grid_hz))
  yaw_gnss = moving_mean(np.gradient(course, 1.0 / grid_hz) if n >= 2 else np.full(n, np.nan), k)
  if n >= 2:
    # np.gradient spreads a NaN only one sample; make sure differences never span a gap
    yaw_gnss[~(np.isfinite(np.roll(course, 1)) & np.isfinite(np.roll(course, -1)))] = np.nan
  hs = hw_status(drive)
  jam = stream([h.mono for h in hs if h.jam_ind is not None], [h.jam_ind for h in hs if h.jam_ind is not None])
  ce = cno_epochs(drive, int(th['cno_min_svs']))
  if ce:  # the timeline shows one receiver: the one with the most epochs (u-blox when both are logged)
    main_src = max({c[3] for c in ce}, key=lambda src: (sum(1 for c in ce if c[3] == src), src == 'ublox'))
    ce = [c for c in ce if c[3] == main_src]
  cno_std = interp_gapped([c[0] for c in ce], [c[1] for c in ce], t, stream_gap([c[0] for c in ce], base))
  return Series(grid_hz, t, lat, lon, v_gps, sacc, course, v_ego, standstill, v_vo, v_vo_std, yaw_gnss,
                moving_mean(yaw_gyro_raw, k), yaw_gyro_raw, moving_mean(yaw_vo_raw, k), yaw_vo_raw, jam, cno_std,
                gyro_src, bias, lag_s, float(np.median(np.diff(gt))) if n >= 2 and len(gt) >= 2 else 0.1)


# ---------------------------------------------------------------- checks

def _skip(check_id: str, reason: str, th: dict, keys=()) -> Result:
  return Result(Check(check_id, Status.SKIP, f'not checked: {reason}', thresholds={k: th[k] for k in keys}),
                stats={'coverage_s': 0.0, 'skip_reason': reason})


def _rate_status(flagged_s: float, coverage_s: float, n: int, th: dict) -> Status:
  if n == 0:
    return Status.PASS
  return Status.WARN if flagged_s < th['warn_frac'] * coverage_s else Status.FAIL


def _set_severity(res: Result) -> None:
  for iv in res.intervals:
    iv.severity = 'bad' if res.check.status == Status.FAIL else 'warn'


def _residual_check(check_id: str, s: Series, valid, resid, limit, th: dict, keys, caveat: str, what: str) -> Result:
  coverage = float(valid.sum()) * s.dt
  if coverage < th['min_valid_s']:
    return None
  r = resid[valid]
  rms, bias = float(np.sqrt(np.mean(r ** 2))), float(np.mean(r))
  bad = valid & (np.abs(resid) > limit)
  ivs = []
  for i0, i1 in runs(bad, s.t, s.dt, s.min_run_s(th)):
    seg = resid[i0:i1 + 1]
    j = int(np.nanargmax(np.abs(seg)))
    ivs.append(Interval(check_id, float(s.t[i0]), float(s.t[i1]), float(seg[j]),
                        f'{what} differs by {seg[j]:+.2f} m/s (mean {np.nanmean(seg):+.2f}) for {s.t[i1] - s.t[i0] + s.dt:.1f} s'))
  flagged = sum(iv.mono_end - iv.mono_start + s.dt for iv in ivs)
  st = _rate_status(flagged, coverage, len(ivs), th)
  if st == Status.PASS:
    summ = f'{what} agrees over {_dur(coverage)} (rms {rms:.2f} m/s, bias {bias:+.2f} m/s); no indicators found'
  else:
    summ = f'{len(ivs)} interval(s), {flagged:.0f} s of {coverage:.0f} s, where {what} disagrees (rms {rms:.2f} m/s, bias {bias:+.2f} m/s)'
  res = Result(Check(check_id, st, summ, evidence={'rms_mps': rms, 'bias_mps': bias, 'coverage_s': coverage,
                                                   'flagged_s': flagged, 'n_intervals': len(ivs)},
                     thresholds={k: th[k] for k in keys}, caveat=caveat), ivs,
               {'rms': rms, 'bias': bias, 'r': None, 'coverage_s': coverage, 'flagged_s': flagged, 'n_intervals': len(ivs)})
  _set_severity(res)
  return res


def check_speed_wheel(s: Series, drive: logio.Drive, th: dict) -> Result:
  keys = ('speed_abs_mps', 'speed_rel', 'speed_acc_k', 'speed_acc_unknown_mps', 'min_interval_s', 'warn_frac', 'min_valid_s')
  if not drive.car:
    return _skip('SPEED_WHEEL', 'no carState in log', th, keys)
  valid = np.isfinite(s.v_gps) & np.isfinite(s.v_ego) & np.isfinite(s.standstill) & (s.standstill < 0.5)
  limit = np.maximum.reduce([np.full_like(s.v_ego, th['speed_abs_mps']), th['speed_rel'] * np.nan_to_num(s.v_ego),
                             th['speed_acc_k'] * np.nan_to_num(s.speed_acc)])
  res = _residual_check('SPEED_WHEEL', s, valid, s.v_gps - s.v_ego, limit, th, keys,
                        'tyre size, wear and wheel slip bias carState vEgo by a few percent', 'GNSS speed vs wheel speed')
  return res or _skip('SPEED_WHEEL', f'fewer than {th["min_valid_s"]:.0f} s with both GNSS and wheel speed', th, keys)


LAG_GRID_S = 0.1


def _lag_windows(t0: float, t1: float, w: float) -> list[tuple[float, float]]:
  n = max(1, int(round((t1 - t0) / w)))
  edges = np.linspace(t0, t1, n + 1)
  return list(itertools.pairwise(edges.tolist()))


def check_gnss_lag(drive: logio.Drive, fixes: list[gnss.GpsFix], th: dict) -> tuple[Result, float]:
  """Time offset between GNSS speed and wheel speed, per window. Returns the result and the lag to compensate (s).

  The offset that best lines up the two speed profiles is the receiver latency (real u-blox: 0.15-0.25 s). An offset
  far outside the plausible latency means the GNSS and wheel streams were not recorded together in time: a log whose
  GPS was re-timed, or GPS spliced in from another recording. Wheel-speed bias does not move the offset."""
  keys = ('lag_search_s', 'lag_step_s', 'lag_min_s', 'lag_max_s', 'lag_window_s', 'lag_min_speed_std_mps', 'lag_min_contrast',
          'gps_max_gap_s', 'stream_max_gap_s', 'min_valid_s')
  if not drive.car:
    return _skip('GNSS_WHEEL_LAG', 'no carState in log', th, keys), 0.0
  gt = np.array([f.mono_s for f in fixes])
  gv = np.array([f.speed for f in fixes])
  ct = np.array([c.mono for c in drive.car], dtype=float) / 1e9
  cv = np.array([c.v_ego for c in drive.car])
  step = th['lag_step_s'] if th['lag_step_s'] > 0 else THRESHOLDS['lag_step_s']
  lags = np.arange(-round(th['lag_search_s'] / step), round(th['lag_search_s'] / step) + 1) * step
  half = max(1, int(round(0.5 / step)))
  plaus = (lags >= th['lag_min_s'] - 1e-9) & (lags <= th['lag_max_s'] + 1e-9)
  g_gap = stream_gap(gt, th['gps_max_gap_s'])  # 1 Hz and 0.5 Hz streams (qlog, 2018 Android) are sparse by design
  t0, t1 = max(gt[0], ct[0]), min(gt[-1], ct[-1])
  wins = []
  coverage = 0.0
  for a, b in _lag_windows(t0, t1, th['lag_window_s']) if t1 > t0 else []:
    tw = np.arange(a, b, LAG_GRID_S)
    ve = interp_gapped(ct, cv, tw, stream_gap(ct, th['stream_max_gap_s']))
    vg = np.array([interp_gapped(gt, gv, tw + L, g_gap) for L in lags])
    ok = np.isfinite(ve) & np.isfinite(vg).all(axis=0)
    cov = float(ok.sum()) * LAG_GRID_S
    if cov < th['min_valid_s']:
      continue
    coverage += cov
    r = vg[:, ok] - ve[ok]
    rms = np.std(r, axis=1)
    i = int(np.argmin(rms))
    near = [rms[j] for j in (i - half, i + half) if 0 <= j < len(lags)]
    contrast = float(min(near) / max(rms[i], 1e-6))
    v_std = float(np.std(ve[ok]))
    w = {'mono_start': float(a), 'mono_end': float(b), 'lag_s': float(lags[i]), 'rms_mps': float(rms[i]),
         'rms_plausible_mps': float(np.min(rms[plaus])) if plaus.any() else None, 'contrast': contrast, 'speed_std_mps': v_std}
    if v_std < th['lag_min_speed_std_mps']:
      w['state'] = 'unresolved'
      w['why'] = 'wheel speed too steady'
    elif contrast < th['lag_min_contrast']:
      w['state'] = 'unresolved'
      w['why'] = 'no single offset lines the speed profiles up (GNSS too sparse, or the profiles do not match)'
    elif plaus[i]:
      w['state'] = 'ok'
    elif w['rms_plausible_mps'] is None or w['rms_plausible_mps'] >= th['lag_min_contrast'] * rms[i]:
      w['state'] = 'offset'
    else:
      w['state'] = 'unresolved'
      w['why'] = 'the best offset is outside the receiver latency but not clearly better than one inside it'
    wins.append(w)
  stats = {'rms': None, 'bias': None, 'r': None, 'coverage_s': coverage, 'windows': wins}
  if not wins:
    res = _skip('GNSS_WHEEL_LAG', f'fewer than {th["min_valid_s"]:.0f} s with both GNSS and wheel speed', th, keys)
    return res, 0.0
  ok_lags = [w['lag_s'] for w in wins if w['state'] == 'ok']
  lag = float(np.median(ok_lags)) if ok_lags else 0.0
  ivs = [Interval('GNSS_WHEEL_LAG', w['mono_start'], w['mono_end'], w['lag_s'],
                  f'GNSS speed matches wheel speed best when moved by {w["lag_s"]:+.2f} s (rms {w["rms_mps"]:.2f} m/s, ' +
                  f'vs {w["rms_plausible_mps"]:.2f} m/s within the receiver latency {th["lag_min_s"]:+.1f}..{th["lag_max_s"]:+.1f} s): ' +
                  'GNSS and wheel streams are offset in time', 'bad') for w in wins if w['state'] == 'offset']
  stats['n_intervals'] = len(ivs)
  ev = {'lag_s': lag if ok_lags else None, 'n_windows': len(wins), 'n_offset': len(ivs), 'coverage_s': coverage,
        'window_lags_s': [w['lag_s'] for w in wins], 'window_states': [w['state'] for w in wins]}
  if ivs:
    st = Status.FAIL
    summ = f'GNSS and wheel speed are offset by {ivs[0].magnitude:+.2f} s in {len(ivs)} of {len(wins)} window(s), ' + \
           'beyond any receiver latency'
  elif ok_lags:
    st = Status.PASS
    summ = f'GNSS speed lags wheel speed by {lag:.2f} s (receiver latency; compensated in the other checks); no indicators found'
  else:
    why = sorted({w['why'] for w in wins})
    res = _skip('GNSS_WHEEL_LAG', 'time offset between GNSS and wheel speed not resolvable: ' + '; '.join(why), th, keys)
    res.stats['windows'] = wins
    return res, 0.0
  return Result(Check('GNSS_WHEEL_LAG', st, summ, evidence=ev, thresholds={k: th[k] for k in keys},
                      caveat='a device suspend offsets BOOTTIME from MONOTONIC publishers; check chrono.py for TIMEBASE_BREAK'),
                ivs, stats), lag


def check_speed_vo(s: Series, drive: logio.Drive, th: dict) -> Result:
  keys = ('vo_min_speed_mps', 'vo_abs_mps', 'vo_std_k', 'min_interval_s', 'warn_frac', 'min_valid_s')
  if not drive.vo:
    return _skip('SPEED_VO', 'no cameraOdometry in log (driving model did not run)', th, keys)
  valid = np.isfinite(s.v_gps) & np.isfinite(s.v_vo) & np.isfinite(s.v_vo_std) & (s.v_gps > th['vo_min_speed_mps'])
  limit = np.maximum(th['vo_abs_mps'], th['vo_std_k'] * np.nan_to_num(s.v_vo_std))
  res = _residual_check('SPEED_VO', s, valid, s.v_gps - s.v_vo, limit, th, keys,
                        'cameraOdometry exists only if the driving model ran on the device; values are in the calibrated frame',
                        'GNSS speed vs camera visual odometry')
  return res or _skip('SPEED_VO', f'fewer than {th["min_valid_s"]:.0f} s with GNSS above {th["vo_min_speed_mps"]} m/s and odometry', th, keys)


def dead_reckon(a: gnss.GpsFix, b: gnss.GpsFix, s: Series, th: dict) -> tuple[float, float, float] | None:
  """(error m, allowed m, wheel distance m) of the position reached from fix a by wheel speed and gyro, heading from the
  GNSS course at a, compared with fix b. None if a is too slow for a course or the wheel or gyro stream has a gap."""
  if a.speed is None or not math.isfinite(a.speed) or a.speed < th['dr_min_speed_mps'] or not math.isfinite(a.course_deg):
    return None
  i0 = int(math.ceil((a.mono_s - s.t[0]) * s.grid_hz - 1e-9))
  i1 = int(math.floor((b.mono_s - s.t[0]) * s.grid_hz + 1e-9))
  if i0 < 0 or i1 >= len(s.t) or i1 - i0 < 2:
    return None
  v = s.v_ego[i0:i1 + 1]
  w = s.yaw_gyro_raw[i0:i1 + 1]
  if not (np.isfinite(v).all() and np.isfinite(w).all()):
    return None
  # heading at each grid sample: GNSS course at a, then the integrated gyro (deg/s, clockwise positive like course)
  hdg = np.radians(a.course_deg + np.concatenate([[0.0], np.cumsum(w[:-1])]) * s.dt + w[0] * (s.t[i0] - a.mono_s))
  ds = v * s.dt
  ds[0] = v[0] * (s.t[i0] - a.mono_s + s.dt)  # partial first and last steps
  ds[-1] = v[-1] * (b.mono_s - s.t[i1])
  e_dr, n_dr = float(np.sum(ds * np.sin(hdg))), float(np.sum(ds * np.cos(hdg)))
  e_b, n_b = geo.to_enu(a.lat, a.lon, b.lat, b.lon)
  dist = float(np.sum(np.abs(ds)))
  hacc = max(a.h_acc_m or th['teleport_default_hacc_m'], b.h_acc_m or th['teleport_default_hacc_m'])
  allowed = th['teleport_hacc_k'] * hacc + th['dr_rel'] * dist + th['teleport_margin_m']
  return float(math.hypot(float(e_b) - e_dr, float(n_b) - n_dr)), allowed, dist


def check_teleport(fixes: list[gnss.GpsFix], s: Series, th: dict) -> tuple[Result, list[tuple[float, float, float]]]:
  """Returns the result and the raw position steps (mono_a, mono_b, metres) used by the spoof heuristics."""
  keys = ('teleport_max_mps', 'teleport_hacc_k', 'teleport_default_hacc_m', 'teleport_margin_m', 'teleport_max_accel_mps2',
          'teleport_min_dt_s', 'gps_max_gap_s', 'dr_rel', 'dr_min_speed_mps', 'dr_max_gap_s', 'min_valid_s')
  ts = np.array([f.mono_s for f in fixes])
  gaps = np.diff(ts)
  coverage = float(np.sum(gaps[gaps <= th['gps_max_gap_s']]))
  if coverage < th['min_valid_s']:
    return _skip('TELEPORT', f'fewer than {th["min_valid_s"]:.0f} s of continuous GNSS', th, keys), []
  v_ego_at = s.v_ego
  ivs: list[Interval] = []
  steps = []
  n_dr, n_dr_long, dr_errs = 0, 0, []
  for a, b in itertools.pairwise(fixes):
    dt = b.mono_s - a.mono_s
    if dt < th['teleport_min_dt_s']:
      continue
    d = float(geo.haversine_m(a.lat, a.lon, b.lat, b.lon))
    implied = d / dt
    ia = min(len(s.t) - 1, max(0, int(math.floor((a.mono_s - s.t[0]) * s.grid_hz))))
    ib = min(len(s.t) - 1, max(ia, int(math.ceil((b.mono_s - s.t[0]) * s.grid_hz))))
    ve_seg = v_ego_at[ia:ib + 1]
    ve_ok = np.isfinite(ve_seg)
    # the wheels keep measuring through a GNSS outage (tunnel): the car may have driven faster than either end fix says
    ve = float(np.max(ve_seg[ve_ok])) if ve_ok.any() else 0.0
    wheel_m = 0.0
    if ve_ok.all() and len(ve_seg) >= 2:
      wheel_m = (1.0 + th['speed_rel']) * float(np.sum(ve_seg)) * s.dt
    hacc = max(a.h_acc_m or th['teleport_default_hacc_m'], b.h_acc_m or th['teleport_default_hacc_m'])
    va, vb = _fin(a.speed), _fin(b.speed)
    allowed = th['teleport_hacc_k'] * hacc + max(max(va, vb, ve) * dt, wheel_m) + th['teleport_margin_m']
    accel = abs(vb - va) / dt
    why = []
    if implied > th['teleport_max_mps']:
      why.append(f'implied speed {implied:.0f} m/s')
    if d > allowed:
      why.append(f'jump {d:.0f} m in {dt:.2f} s (allowed {allowed:.0f} m)')
    if dt <= th['gps_max_gap_s'] and accel > th['teleport_max_accel_mps2']:
      why.append(f'implied acceleration {accel:.1f} m/s^2')
    if dt > th['dr_max_gap_s']:
      n_dr_long += 1
    elif dt > th['gps_max_gap_s']:
      dr = dead_reckon(a, b, s, th)
      if dr is not None:
        n_dr += 1
        err, allowed_dr, dist = dr
        dr_errs.append(err)
        if err > allowed_dr:
          why.append(f'wheel speed and gyro across the {dt:.1f} s gap ({dist:.0f} m) end {err:.0f} m from the next fix ' +
                     f'(allowed {allowed_dr:.0f} m)')
    if why:
      steps.append((a.mono_s, b.mono_s, d))
      ivs.append(Interval('TELEPORT', a.mono_s, b.mono_s, d, '; '.join(why) + f' (h_acc {a.h_acc_m}, {b.h_acc_m} m)', 'bad'))
  if ivs:
    worst = max(iv.magnitude for iv in ivs)
    st, summ = Status.FAIL, f'{len(ivs)} position step(s) the vehicle could not have driven (largest {worst:.0f} m)'
  else:
    dr_txt = f'; {n_dr} GPS gap(s) bridged by wheel speed and gyro' if n_dr else ''
    if n_dr_long:
      dr_txt += f'; {n_dr_long} gap(s) longer than {th["dr_max_gap_s"]:.0f} s checked by distance only'
    st, summ = Status.PASS, f'no impossible position or speed steps over {_dur(coverage)} of GNSS{dr_txt}; no indicators found'
  ev = {'coverage_s': coverage, 'n_intervals': len(ivs), 'n_fixes': len(fixes), 'n_gaps_dead_reckoned': n_dr,
        'n_gaps_too_long_to_dead_reckon': n_dr_long, 'max_dead_reckoning_error_m': max(dr_errs) if dr_errs else None}
  return Result(Check('TELEPORT', st, summ, evidence=ev,
                      thresholds={k: th[k] for k in keys}, caveat='urban canyons and tunnel exits cause real jumps; check h_acc'),
                ivs, {'rms': None, 'bias': None, 'r': None, 'coverage_s': coverage, 'n_intervals': len(ivs)}), steps


def _yaw_compare(check_id: str, s: Series, other_smooth: np.ndarray, other_raw: np.ndarray, label: str, th: dict, caveat: str) -> Result:
  keys = ('yaw_min_speed_mps', 'yaw_smooth_s', 'yaw_window_s', 'yaw_turn_dps', 'yaw_min_r', 'yaw_min_std_dps', 'yaw_max_rms_dps',
          'heading_span_s', 'heading_max_diff_deg', 'warn_frac', 'min_valid_s')
  moving = np.isfinite(s.v_gps) & (s.v_gps > th['yaw_min_speed_mps'])
  valid = moving & np.isfinite(s.yaw_gnss) & np.isfinite(other_smooth)
  coverage = float(valid.sum()) * s.dt
  if coverage < th['min_valid_s']:
    return _skip(check_id, f'fewer than {th["min_valid_s"]:.0f} s above {th["yaw_min_speed_mps"]} m/s with GNSS course and {label}', th, keys)
  spans: list[tuple[float, float, float, str]] = []
  rs, n_windows, n_turn = [], 0, 0
  w = th['yaw_window_s']
  t0 = s.t[0]
  nwin = int(math.ceil((s.t[-1] - t0 + s.dt) / w))
  for k in range(nwin):
    m = valid & (s.t >= t0 + k * w) & (s.t < t0 + (k + 1) * w)
    if m.sum() * s.dt < w / 3:
      continue
    n_windows += 1
    a, b = s.yaw_gnss[m], other_smooth[m]
    if max(np.max(np.abs(a)), np.max(np.abs(b))) <= th['yaw_turn_dps']:
      continue
    n_turn += 1
    rms = float(np.sqrt(np.mean((a - b) ** 2)))
    r = None
    if np.std(a) >= th['yaw_min_std_dps'] and np.std(b) >= th['yaw_min_std_dps']:
      r = float(np.corrcoef(a, b)[0, 1])
      rs.append(r)
    if (r is not None and r < th['yaw_min_r']) or rms > th['yaw_max_rms_dps']:
      tt = s.t[m]
      rtxt = f'r {r:.2f}, ' if r is not None else ''
      spans.append((float(tt[0]), float(tt[-1]), rms, f'GNSS turn rate vs {label}: {rtxt}rms {rms:.1f} deg/s'))
  # integrated heading change over heading_span_s vs GNSS course change
  span_n = max(1, round(th['heading_span_s'] * s.grid_hz))
  step = max(1, span_n // 2)
  okc = moving & np.isfinite(s.course_unwrapped) & np.isfinite(other_raw)
  cum_ok = np.concatenate([[0], np.cumsum(okc)])
  integ = np.concatenate([[0.0], np.cumsum(np.where(okc, other_raw, 0.0) * s.dt)])
  max_hd = 0.0
  for i in range(0, len(s.t) - span_n, step):
    j = i + span_n
    if cum_ok[j + 1] - cum_ok[i] != span_n + 1:
      continue
    d_gnss = float(s.course_unwrapped[j] - s.course_unwrapped[i])
    d_other = float(integ[j] - integ[i])
    diff = abs(d_gnss - d_other)
    max_hd = max(max_hd, diff)
    if diff > th['heading_max_diff_deg']:
      spans.append((float(s.t[i]), float(s.t[j]), diff,
                    f'heading change over {th["heading_span_s"]:.0f} s: GNSS {d_gnss:+.0f} deg, {label} {d_other:+.0f} deg'))
  merged = merge_spans([(a, b) for a, b, _, _ in spans])
  ivs = []
  for a, b in merged:
    inside = [x for x in spans if x[0] >= a and x[1] <= b]
    worst = max(inside, key=lambda x: x[2])
    ivs.append(Interval(check_id, a, b, worst[2], worst[3] + (f' (+{len(inside) - 1} more)' if len(inside) > 1 else '')))
  flagged = sum(b - a + s.dt for a, b in merged)
  st = _rate_status(flagged, coverage, len(ivs), th)
  res_all = (s.yaw_gnss - other_smooth)[valid]
  rms = float(np.sqrt(np.mean(res_all ** 2)))
  bias = float(np.mean(res_all))
  r_med = float(np.median(rs)) if rs else None
  if st == Status.PASS:
    summ = f'GNSS turn rate agrees with {label} over {_dur(coverage)} ({n_turn} turning windows, rms {rms:.2f} deg/s); no indicators found'
  else:
    summ = f'{len(ivs)} interval(s), {flagged:.0f} s of {coverage:.0f} s, where GNSS turns disagree with {label} (rms {rms:.2f} deg/s)'
  res = Result(Check(check_id, st, summ, evidence={'rms_dps': rms, 'bias_dps': bias, 'median_r': r_med, 'coverage_s': coverage,
                                                   'flagged_s': flagged, 'n_windows': n_windows, 'n_turn_windows': n_turn,
                                                   'max_heading_diff_deg': max_hd, 'n_intervals': len(ivs)},
                     thresholds={k: th[k] for k in keys}, caveat=caveat), ivs,
               {'rms': rms, 'bias': bias, 'r': r_med, 'coverage_s': coverage, 'flagged_s': flagged, 'n_intervals': len(ivs)})
  _set_severity(res)
  return res


def check_yaw(s: Series, th: dict) -> Result:
  if s.gyro_source is None:
    return _skip('YAW_RATE', 'no gyroscope or deviceMotion in log', th)
  bias = f'; gyro bias {s.gyro_bias_dps:+.2f} deg/s removed' if s.gyro_bias_dps is not None else '; gyro bias not estimated (no stop)'
  res = _yaw_compare('YAW_RATE', s, s.yaw_gyro, s.yaw_gyro_raw, f'gyro ({s.gyro_source})', th,
                     'GNSS course lags 0.1-0.2 s; an uncalibrated gyro has a small bias' + bias)
  res.stats['gyro_source'] = s.gyro_source
  res.stats['gyro_bias_dps'] = s.gyro_bias_dps
  return res


def check_yaw_vo(s: Series, drive: logio.Drive, th: dict) -> Result:
  if not drive.vo:
    return _skip('YAW_RATE_VO', 'no cameraOdometry in log (driving model did not run)', th)
  return _yaw_compare('YAW_RATE_VO', s, s.yaw_vo, s.yaw_vo_raw, 'visual odometry', th,
                      'cameraOdometry rotation is in the calibrated camera frame; a miscalibrated device biases it')


def check_standstill(s: Series, drive: logio.Drive, th: dict) -> Result:
  keys = ('standstill_v_ego_mps', 'standstill_v_gps_mps', 'min_interval_s', 'min_valid_s')
  if not drive.car:
    return _skip('STANDSTILL_MOTION', 'no carState in log', th, keys)
  valid = np.isfinite(s.v_gps) & np.isfinite(s.v_ego)
  coverage = float(valid.sum()) * s.dt
  if coverage < th['min_valid_s']:
    return _skip('STANDSTILL_MOTION', f'fewer than {th["min_valid_s"]:.0f} s with both GNSS and wheel speed', th, keys)
  stopped = (np.nan_to_num(s.standstill) >= 0.5) | (s.v_ego < th['standstill_v_ego_mps'])
  bad = valid & stopped & (s.v_gps > th['standstill_v_gps_mps'])
  ivs = []
  for i0, i1 in runs(bad, s.t, s.dt, s.min_run_s(th)):
    vmax = float(np.nanmax(s.v_gps[i0:i1 + 1]))
    ivs.append(Interval('STANDSTILL_MOTION', float(s.t[i0]), float(s.t[i1]), vmax,
                        f'GNSS reports motion (up to {vmax:.1f} m/s) while wheels are stopped for {s.t[i1] - s.t[i0] + s.dt:.1f} s', 'bad'))
  flagged = sum(iv.mono_end - iv.mono_start + s.dt for iv in ivs)
  if ivs:
    st, summ = Status.FAIL, f'GNSS reports motion while wheels are stopped in {len(ivs)} interval(s), {flagged:.0f} s total'
  else:
    st, summ = Status.PASS, f'no GNSS motion while wheels were stopped over {_dur(coverage)}; no indicators found'
  return Result(Check('STANDSTILL_MOTION', st, summ, evidence={'coverage_s': coverage, 'flagged_s': flagged, 'n_intervals': len(ivs)},
                      thresholds={k: th[k] for k in keys}, caveat='a car on a ferry, train or tow truck moves with its wheels stopped'),
                ivs, {'rms': None, 'bias': None, 'r': None, 'coverage_s': coverage, 'flagged_s': flagged, 'n_intervals': len(ivs)})


def _sample_runs(ts: np.ndarray, mask: np.ndarray, min_dur: float) -> list[tuple[int, int]]:
  """Runs over irregular samples; duration counts one median sample period."""
  per = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
  # a gap longer than 2.5 periods breaks a run
  out = []
  i, n = 0, len(ts)
  while i < n:
    if not mask[i]:
      i += 1
      continue
    j = i
    while j + 1 < n and mask[j + 1] and ts[j + 1] - ts[j] <= 2.5 * per:
      j += 1
    if ts[j] - ts[i] + per >= min_dur - 1e-9:
      out.append((i, j))
    i = j + 1
  return out


def _no_raw_reason(drive: logio.Drive) -> str:
  if drive.log_kinds == {'qlog'}:
    return 'raw GNSS not in qlog'
  return 'no raw GNSS telemetry (ubloxGnss / qcomGnss) in log'


def check_health(drive: logio.Drive, th: dict) -> Result:
  keys = ('jam_ind_max', 'agc_drop_frac', 'health_min_s', 'min_valid_s')
  hs = hw_status(drive)
  if not hs:
    reason = _no_raw_reason(drive) if not drive.gnss_health else 'no receiver hardware status (u-blox MON-HW) in log'
    return _skip('GNSS_HEALTH', reason, th, keys)
  ts = np.array([h.mono / 1e9 for h in hs])
  coverage = float(ts[-1] - ts[0]) + (float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0)
  if coverage < th['min_valid_s']:
    return _skip('GNSS_HEALTH', f'fewer than {th["min_valid_s"]:.0f} s of receiver hardware status', th, keys)
  ivs = []
  jam = np.array([h.jam_ind if h.jam_ind is not None else np.nan for h in hs], dtype=float)
  for i0, i1 in _sample_runs(ts, np.nan_to_num(jam) > th['jam_ind_max'], th['health_min_s']):
    m = float(np.nanmax(jam[i0:i1 + 1]))
    ivs.append(Interval('GNSS_HEALTH', float(ts[i0]), float(ts[i1]), m, f'jamming indicator up to {m:.0f}/255 (interference)'))
  agc_ok = agc_reported(hs)
  agc = np.array([h.agc_cnt if h.agc_cnt is not None else np.nan for h in hs], dtype=float)
  # reference: the 90th percentile, not the median, so an interferer present for most of the drive still shows
  agc_ref = float(np.nanpercentile(agc, 90)) if agc_ok else None
  if agc_ref:
    low = np.nan_to_num(agc, nan=agc_ref) < (1 - th['agc_drop_frac']) * agc_ref
    for i0, i1 in _sample_runs(ts, low, th['health_min_s']):
      m = float(np.nanmin(agc[i0:i1 + 1]))
      ivs.append(Interval('GNSS_HEALTH', float(ts[i0]), float(ts[i1]), m,
                          f'AGC count {m:.0f} is {100 * (1 - m / agc_ref):.0f}% below its normal level {agc_ref:.0f} (strong RF input)'))
  ant_bad = np.array([h.a_status in ('short', 'open') for h in hs])
  for i0, i1 in _sample_runs(ts, ant_bad, 0.0):
    ivs.append(Interval('GNSS_HEALTH', float(ts[i0]), float(ts[i1]), 1.0, f'antenna status {hs[i0].a_status}'))
  ivs.sort(key=lambda x: x.mono_start)
  jmax = float(np.nanmax(jam)) if np.isfinite(jam).any() else None
  ev = {'coverage_s': coverage, 'n_samples': len(hs), 'jam_ind_max': jmax, 'agc_reference': agc_ref, 'agc_reported': agc_ok,
        'n_intervals': len(ivs), 'antenna_states': sorted({str(h.a_status) for h in hs})}
  if ivs:
    st, summ = Status.WARN, f'{len(ivs)} interval(s) of receiver interference or antenna indicators'
  else:
    what = 'jamming indicator' + (', AGC' if agc_ok else '') + ' and antenna'
    summ = f'receiver {what} normal over {_dur(coverage)} (jamInd max {jmax:.0f}/255); no interference indicators found' \
      if jmax is not None else f'receiver {what} normal over {_dur(coverage)}; no interference indicators found'
    if not agc_ok:
      summ += ' (AGC not reported: agcCnt 0 on every message)'
    st = Status.PASS
  return Result(Check('GNSS_HEALTH', st, summ, evidence=ev, thresholds={k: th[k] for k in keys},
                      caveat='jamInd and AGC respond to any strong RF (other electronics, nearby transmitters), not only deliberate jamming'),
                ivs, {'rms': None, 'bias': None, 'r': None, 'coverage_s': coverage, 'n_intervals': len(ivs)})


def check_spoof(drive: logio.Drive, fixes: list[gnss.GpsFix], steps: list[tuple[float, float, float]], th: dict) -> Result:
  keys = ('cno_min_svs', 'cno_min_std_dbhz', 'cno_max_dbhz', 'health_min_s', 'agc_change_frac', 'step_agc_window_s', 'time_step_s',
          'min_valid_s')
  ce = cno_epochs(drive, int(th['cno_min_svs']))
  hs_all = hw_status(drive)
  hs = [h for h in hs_all if h.agc_cnt is not None] if agc_reported(hs_all) else []
  if not ce and not hs:
    reason = _no_raw_reason(drive) if not hs_all else 'no satellite signal strengths and no receiver AGC reported'
    return _skip('GNSS_SPOOF_HEURISTICS', reason, th, keys)
  spans = [(c[0]) for c in ce] + [h.mono / 1e9 for h in hs]
  coverage = float(max(spans) - min(spans))
  if coverage < th['min_valid_s']:
    return _skip('GNSS_SPOOF_HEURISTICS', f'fewer than {th["min_valid_s"]:.0f} s of raw GNSS telemetry', th, keys)
  ivs = []
  sources = sorted({c[3] for c in ce})
  for src in sources:  # one receiver at a time: their epochs interleave and their C/N0 scales differ
    sc = [c for c in ce if c[3] == src]
    ts = np.array([c[0] for c in sc])
    std = np.array([c[1] for c in sc])
    mx = np.array([c[2] for c in sc])
    for i0, i1 in _sample_runs(ts, std < th['cno_min_std_dbhz'], th['health_min_s']):
      m = float(np.min(std[i0:i1 + 1]))
      ivs.append(Interval('GNSS_SPOOF_HEURISTICS', float(ts[i0]), float(ts[i1]), m,
                          f'{src} satellite signal strengths abnormally uniform (std {m:.2f} dB-Hz) for ' +
                          f'{ts[i1] - ts[i0]:.1f} s; one transmitter can look like this'))
    if src == 'qcom':
      continue  # units unverified (see LIMITATIONS): no absolute strength rule
    for i0, i1 in _sample_runs(ts, mx > th['cno_max_dbhz'], th['health_min_s']):
      m = float(np.max(mx[i0:i1 + 1]))
      ivs.append(Interval('GNSS_SPOOF_HEURISTICS', float(ts[i0]), float(ts[i1]), m,
                          f'implausibly strong {src} satellite signal ({m:.1f} dB-Hz)'))
  # position/time step near an AGC change
  agc_changes = []
  for a, b in itertools.pairwise(hs):
    if a.agc_cnt and abs(b.agc_cnt - a.agc_cnt) / a.agc_cnt > th['agc_change_frac']:
      agc_changes.append((b.mono / 1e9, a.agc_cnt, b.agc_cnt))
  time_steps = []
  for a, b in itertools.pairwise(fixes):
    if a.utc_ms is None or b.utc_ms is None:
      continue
    jump = (b.utc_ms / 1000.0 - b.mono_s) - (a.utc_ms / 1000.0 - a.mono_s)
    if abs(jump) > th['time_step_s']:
      time_steps.append((a.mono_s, b.mono_s, jump))
  n_bad = 0
  win = th['step_agc_window_s']
  for kind, items in (('position', steps), ('time', time_steps)):
    for ma, mb, mag in items:
      near = [c for c in agc_changes if ma - win <= c[0] <= mb + win]
      unit = 'm' if kind == 'position' else 's'
      if near:
        c = near[0]
        n_bad += 1
        ivs.append(Interval('GNSS_SPOOF_HEURISTICS', min(ma, c[0]), max(mb, c[0]), mag,
                            f'GNSS {kind} step of {mag:+.1f} {unit} within {win:.0f} s of an AGC change {c[1]} -> {c[2]} ' +
                            '(receiver input changed when the solution jumped)', 'bad'))
      elif kind == 'time':
        ivs.append(Interval('GNSS_SPOOF_HEURISTICS', ma, mb, mag,
                            f'GNSS time jumped {mag:+.1f} s against the device clock between consecutive fixes ' +
                            '(spoofed time, spliced logs, or a receiver time correction)'))
  ivs.sort(key=lambda x: x.mono_start)
  ev = {'coverage_s': coverage, 'n_epochs': len(ce), 'sources': sources, 'n_agc_changes': len(agc_changes),
        'n_time_steps': len(time_steps), 'agc_rule_ran': bool(hs), 'cno_rules_ran': bool(ce), 'n_intervals': len(ivs),
        'median_cno_std': {src: float(np.median([c[1] for c in ce if c[3] == src])) for src in sources},
        'max_cno': {src: float(np.max([c[2] for c in ce if c[3] == src])) for src in sources}}
  if n_bad:
    st, summ = Status.FAIL, f'{n_bad} GNSS jump(s) coincide with a receiver AGC change; {len(ivs)} interval(s) need explanation'
  elif ivs:
    st, summ = Status.WARN, f'{len(ivs)} interval(s) with signal-strength or time patterns seen in spoofing'
  else:
    ran = (['satellite signal strengths'] if ce else []) + (['GNSS steps vs receiver AGC'] if hs else [])
    st, summ = Status.PASS, f'no spoofing indicators in {" or ".join(ran)} over {_dur(coverage)}'
    if not ce:
      summ += ' (no satellite signal strengths in log; uniform/strong-signal rules not run)'
    if not hs:
      summ += ' (no receiver AGC in log; step-vs-AGC rule not run)'
  caveat = 'heuristics only; a careful spoofer imitates realistic signal strengths'
  if 'qcom' in sources:
    caveat += '; Qualcomm carrierNoise units are unverified, so the strong-signal rule is not applied to them'
  return Result(Check('GNSS_SPOOF_HEURISTICS', st, summ, evidence=ev, thresholds={k: th[k] for k in keys}, caveat=caveat),
                ivs, {'rms': None, 'bias': None, 'r': None, 'coverage_s': coverage, 'n_intervals': len(ivs)})


def summary_check(results: dict[str, Result], s: Series | None) -> Check:
  ran = [k for k in CHECK_ORDER if k in results and results[k].check.status != Status.SKIP]
  skipped = {k: results[k].stats.get('skip_reason', '') for k in CHECK_ORDER if k in results and results[k].check.status == Status.SKIP}
  n_iv = sum(len(results[k].intervals) for k in results)
  valid_s = {k: results[k].stats.get('coverage_s', 0.0) for k in results}
  span = _dur(s.t[-1] - s.t[0] + s.dt) if s is not None and len(s.t) else '0 s'
  if n_iv == 0 and ran:
    sensors = [name for name, ks in (('wheel speed', ('SPEED_WHEEL', 'GNSS_WHEEL_LAG', 'STANDSTILL_MOTION')), ('visual odometry', ('SPEED_VO', 'YAW_RATE_VO')),
                                     ('gyro', ('YAW_RATE',))) if any(k in ran for k in ks)]
    tail = ('no interference indicators found' if {'GNSS_HEALTH', 'GNSS_SPOOF_HEURISTICS'} & set(ran)
            else 'receiver interference telemetry not available')
    if sensors:
      sensor_txt = ', '.join(sensors[:-1]) + ' and ' + sensors[-1] if len(sensors) > 1 else sensors[0]
      summ = f'GNSS track is consistent with {sensor_txt} over {span}; {tail}'
    elif 'TELEPORT' in ran:
      summ = (f'GNSS track has no impossible steps over {span}, but no independent sensor (wheel speed, ' +
              f'visual odometry, gyro) could be compared with it; {tail}')
    else:
      summ = f'GNSS track not checked: no comparison had enough GNSS data; receiver telemetry only: {tail}'
  elif not ran:
    summ = 'no check could run'
  else:
    summ = f'{n_iv} intervals need explanation'
  return Check('SUMMARY', Status.INFO, summ, evidence={'ran': ran, 'skipped': skipped, 'valid_s': valid_s, 'n_intervals': n_iv})


# ---------------------------------------------------------------- outputs

def _redact(o, identifiers):
  if isinstance(o, dict):
    return {_redact(k, identifiers): _redact(v, identifiers) for k, v in o.items()}
  if isinstance(o, list):
    return [_redact(v, identifiers) for v in o]
  if isinstance(o, str):
    for ident in identifiers:
      if len(ident) >= privacy.MIN_IDENTIFIER_LEN:
        idx = o.lower().find(ident.lower())
        while idx >= 0:
          o = o[:idx] + '[redacted]' + o[idx + len(ident):]
          idx = o.lower().find(ident.lower())
  return o


def _position(fixes: list[gnss.GpsFix], mono_s: float) -> tuple[float | None, float | None]:
  if not fixes:
    return None, None
  f = gnss.interpolate(fixes, mono_s)
  if f is None:
    ts = [x.mono_s for x in fixes]
    i = int(np.argmin(np.abs(np.array(ts) - mono_s)))
    f = fixes[i]
  return f.lat, f.lon


def _finish_intervals(ivs: list[Interval], tb: timebase.Timebase, fixes) -> None:
  for iv in ivs:
    u0, u1 = tb.utc(iv.mono_start), tb.utc(iv.mono_end)
    iv.utc_start = timebase.iso_utc(u0) if u0 is not None else None
    iv.utc_end = timebase.iso_utc(u1) if u1 is not None else None
    iv.lat, iv.lon = _position(fixes, iv.mono_start if iv.check_id == 'TELEPORT' else (iv.mono_start + iv.mono_end) / 2)


def write_geojson(path: str, fixes, ivs: list[Interval], identifiers, meta: dict) -> None:
  feats = []
  track = []
  last = -1e9
  for f in fixes:
    if f.mono_s - last >= 1.0:
      track.append((f.lat, f.lon))
      last = f.mono_s
  if fixes and track[-1] != (fixes[-1].lat, fixes[-1].lon):
    track.append((fixes[-1].lat, fixes[-1].lon))
  if len(track) >= 2:
    feats.append(export.line_feature(track, {'role': 'track'}, export.COLORS['neutral']))
  ts = np.array([f.mono_s for f in fixes])
  for iv in ivs:
    i0 = int(np.searchsorted(ts, iv.mono_start, side='left'))
    i1 = int(np.searchsorted(ts, iv.mono_end, side='right'))
    pts = fixes[max(0, i0 - (1 if i1 - i0 < 2 else 0)):min(len(fixes), max(i1, i0 + 2))]
    props = {'role': 'flag', 'check_id': iv.check_id, 'utc_start': iv.utc_start, 'utc_end': iv.utc_end,
             'mono_start': round(iv.mono_start, 3), 'mono_end': round(iv.mono_end, 3), 'detail': iv.detail}
    color = export.COLORS[iv.severity]
    if len(pts) >= 2:
      feats.append(export.line_feature([(p.lat, p.lon) for p in pts], props, color))
    elif iv.lat is not None:
      feats.append(export.point_feature(iv.lat, iv.lon, props, color))
  export.write_geojson(path, export.feature_collection(feats, meta), identifiers=identifiers)


def write_timeline(path: str, s: Series, ivs: list[Interval], tb: timebase.Timebase, identifiers) -> None:
  def num(x, nd=3):
    return '' if not np.isfinite(x) else f'{x:.{nd}f}'
  flags: list[set[str]] = [set() for _ in range(len(s.t))]
  for iv in ivs:
    i0 = int(np.searchsorted(s.t, iv.mono_start - 1e-6, side='left'))
    i1 = int(np.searchsorted(s.t, iv.mono_end + 1e-6, side='right'))
    for i in range(i0, i1):
      flags[i].add(iv.check_id)
  rows = []
  for i, t in enumerate(s.t):
    u = tb.utc(float(t))
    fl = sorted(flags[i])
    rows.append([f'{t:.3f}', timebase.iso_utc(u) if u is not None else '', num(s.v_gps[i]), num(s.v_ego[i]), num(s.v_vo[i]),
                 num(s.yaw_gnss[i]), num(s.yaw_gyro[i]), num(s.yaw_vo[i]), num(s.jam_ind[i], 0), num(s.cno_std[i], 2), ';'.join(fl)])
  export.write_csv(path, CSV_HEADER, rows, identifiers=identifiers)


def _inputs(drive: logio.Drive) -> list[dict]:
  out = []
  for sd in drive.segments:
    try:
      h = evidence.sha256_file(sd.log_path)
    except OSError:
      h = None
    out.append({'path': sd.log_path, 'sha256': h, 'seg_num': sd.seg_num, 'kind': sd.log_kind, 'truncated': sd.read.truncated})
  return out


# ---------------------------------------------------------------- driver

def analyse(drive: logio.Drive, grid_hz: float, th: dict) -> tuple[dict[str, Result], Series | None, list[gnss.GpsFix], timebase.Timebase]:
  tb = timebase.fit_timebase(drive.gps, drive.clocks)
  fixes = usable_fixes(drive.gps)
  results: dict[str, Result] = {}
  span = fixes[-1].mono_s - fixes[0].mono_s if len(fixes) >= 2 else 0.0
  if len(fixes) < 2 or span <= 0:
    for k in CHECK_ORDER:
      results[k] = _skip(k, 'no usable GPS', th)
    return results, None, fixes, tb
  th = {**th, 'gps_max_gap_s': gps_gap_limit(fixes, th)}
  results['GNSS_WHEEL_LAG'], lag = check_gnss_lag(drive, fixes, th)
  s = build_series(drive, fixes, grid_hz, th, lag)
  results['SPEED_WHEEL'] = check_speed_wheel(s, drive, th)
  results['TELEPORT'], steps = check_teleport(fixes, s, th)
  results['SPEED_VO'] = check_speed_vo(s, drive, th)
  results['YAW_RATE'] = check_yaw(s, th)
  results['YAW_RATE_VO'] = check_yaw_vo(s, drive, th)
  results['STANDSTILL_MOTION'] = check_standstill(s, drive, th)
  results['GNSS_HEALTH'] = check_health(drive, th)
  results['GNSS_SPOOF_HEURISTICS'] = check_spoof(drive, fixes, steps, th)
  for r in results.values():
    _finish_intervals(r.intervals, tb, fixes)
  return results, s, fixes, tb


def _parse_threshold(s: str) -> tuple[str, float]:
  if '=' not in s:
    raise argparse.ArgumentTypeError(f'expected NAME=VALUE, got {s!r}')
  k, v = s.split('=', 1)
  k = k.strip()
  if k not in THRESHOLDS:
    raise argparse.ArgumentTypeError(f'unknown threshold {k!r}; known: {", ".join(sorted(THRESHOLDS))}')
  try:
    x = float(v)
  except ValueError:
    raise argparse.ArgumentTypeError(f'threshold {k} needs a number, got {v!r}') from None
  if not math.isfinite(x) or (x < 0 and THRESHOLDS[k] >= 0):
    # a NaN threshold makes every comparison False and silently disables a check; only thresholds whose default is
    # negative (lag_min_s: GNSS may lead wheel speed) take negative values
    raise argparse.ArgumentTypeError(f'threshold {k} must be a finite non-negative number, got {v!r}')
  return k, x


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(prog='consistency.py', description=__doc__.split('\n\n')[0],
                              formatter_class=argparse.RawDescriptionHelpFormatter,
                              epilog='exit codes: 0 all checks that ran passed, 1 WARN, 2 FAIL, 3 insufficient data (no usable GPS)')
  p.add_argument('route', nargs='+', help='route root, segment directories or log files')
  p.add_argument('-o', '--output', default='consistency.json', help='JSON report (default consistency.json)')
  p.add_argument('--geojson', help='write the track and flagged intervals as GeoJSON')
  p.add_argument('--csv', help='write the resampled timeline as CSV')
  p.add_argument('--prefer', choices=('rlog', 'qlog'), default='rlog')
  p.add_argument('--grid-hz', type=float, default=10.0, help='resampling rate (forced to 1 when only qlogs exist)')
  p.add_argument('--threshold', action='append', type=_parse_threshold, default=[], metavar='NAME=VALUE',
                 help='override a threshold (repeatable); names are listed in the JSON output')
  return p


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  th = dict(THRESHOLDS)
  th.update(dict(args.threshold))
  if not (math.isfinite(args.grid_hz) and 0 < args.grid_hz <= MAX_GRID_HZ):
    print(f'error: --grid-hz must be a number in (0, {MAX_GRID_HZ:.0f}]', file=sys.stderr)
    return EXIT_INSUFFICIENT
  try:
    route = segments.resolve_inputs(args.route)
    drive = logio.load_drive(route, prefer=args.prefer)
  except (ValueError, FileNotFoundError) as e:
    print(f'error: {e}', file=sys.stderr)
    return EXIT_INSUFFICIENT

  log_kind = 'qlog' if drive.log_kinds == {'qlog'} else ('rlog' if drive.log_kinds == {'rlog'} else 'mixed' if drive.log_kinds else 'none')
  grid_hz = 1.0 if log_kind == 'qlog' else float(args.grid_hz)
  results, s, fixes, tb = analyse(drive, grid_hz, th)
  identifiers = privacy.collect_identifiers(drive.init, drive.car_vin, route=route)

  checks = [results[k].check for k in CHECK_ORDER]
  checks.append(summary_check(results, s))
  ivs = sorted([iv for k in CHECK_ORDER for iv in results[k].intervals], key=lambda x: (x.mono_start, x.check_id))
  gps_cov = 0.0
  if len(fixes) >= 2:
    g = np.diff([f.mono_s for f in fixes])
    gps_cov = float(np.sum(g[g <= gps_gap_limit(fixes, th)]))
  insufficient = gps_cov < th['min_valid_s']

  extra = {
    'intervals': [{'check_id': iv.check_id, 'mono_start': iv.mono_start, 'mono_end': iv.mono_end, 'utc_start': iv.utc_start,
                   'utc_end': iv.utc_end, 'lat': iv.lat, 'lon': iv.lon, 'magnitude': iv.magnitude, 'detail': iv.detail,
                   'severity': iv.severity} for iv in ivs],
    'stats': {k: results[k].stats for k in CHECK_ORDER},
    'thresholds': th,
    'grid_hz': grid_hz,
    'log_kind': log_kind,
    'gps_service': drive.gps_service,
    'gps_usable_fixes': len(fixes),
    'gps_coverage_s': gps_cov,
    'gps_gap_s_effective': gps_gap_limit(fixes, th),
    'gyro_source': s.gyro_source if s is not None else None,
    'gnss_lag_s': s.gnss_lag_s if s is not None else None,
    'gps_fix_basis': drive.gps_fix_basis,
    'data_notes': list(drive.notes),
    'timebase': {'source': tb.source, 'uncertainty_s': _f(tb.uncertainty_s), 'flags': list(tb.flags)},
    'utc_labels': tb.source != 'none',
    'insufficient_data': insufficient,
  }
  params = {'route': list(args.route), 'prefer': args.prefer, 'grid_hz_requested': args.grid_hz, 'threshold_overrides': dict(args.threshold)}
  rep = Report(TOOL, TOOL_VERSION, params, _inputs(drive), checks, list(LIMITATIONS), evidence.utc_now_iso(), extra)

  data = _redact(rep.to_dict(), identifiers)
  try:
    export.write_guarded(args.output, json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                                 default=str).encode('utf-8') + b'\n', identifiers)
    meta = {'tool': TOOL, 'tool_version': TOOL_VERSION, 'generated_utc': rep.generated_utc,
            'note': 'neutral line = GNSS track; coloured lines = intervals that need explanation (red FAIL, amber WARN)'}
    if args.geojson and fixes:
      write_geojson(args.geojson, fixes, ivs, identifiers, meta)
    if args.csv and s is not None:
      write_timeline(args.csv, s, ivs, tb, identifiers)
  except export.IdentifierLeak as e:
    print(f'error: {e}', file=sys.stderr)
    return 2

  print(rep.to_console())
  if insufficient:
    print(f'\ninsufficient data: {gps_cov:.1f} s of usable GPS (need {th["min_valid_s"]:.0f} s)', file=sys.stderr)
    return EXIT_INSUFFICIENT
  return rep.exit_code()


if __name__ == '__main__':
  sys.exit(main())
