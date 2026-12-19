#!/usr/bin/env python3
"""chrono: chronolocation of your own openpilot drives.

When, in UTC and with a stated uncertainty, was each event and video frame
recorded? GNSS time is the independent reference. The device's own clocks are
checked against it, and time claims can be tested against the sun (Bellingcat
style shadow chronolocation).

  chrono.py fit ROUTE... -o timebase.json [--frames frames.csv] [--camera fcamera]
  chrono.py when ROUTE... (--frame SEG:IDX | --mono SECONDS | --bookmark N) [--timebase timebase.json]
  chrono.py sun (--lat L --lon L --utc ISO | ROUTE... --frame SEG:IDX) [--json OUT]
  chrono.py shadow-solve --lat L --lon L --date YYYY-MM-DD --shadow-az DEG [--tol 3] [--json OUT]
  chrono.py exposure ROUTE... [--csv OUT.csv] [--night-el -6] [--day-el 10]

Outputs are worded as "consistent with" / "needs explanation"; nothing here
declares a recording authentic or fake.

Exit codes: 0 every check passed (shadow-solve: a window was found); 1 a check
needs a look (WARN), or shadow-solve found no window; 2 a check needs
explanation (FAIL), or bad input, or the frame, bookmark or time was not found;
3 no usable GNSS time (and --allow-system-clock not given).

Receiver time. Besides the decoded GPS fixes (gpsLocationExternal), u-blox
rlogs carry the receiver's own time messages: NAV-PVT inside ubloxRaw (UTC to
the nanosecond, validity bits, GPS time of week) and RXM-RAWX decoded into
ubloxGnss.measurementReport (GPS week, receiver time of week, leap seconds and
whether the receiver has confirmed them). fit compares their UTC with the
fitted timebase (GNSS_RAW_TIME) and their GPS-UTC leap seconds with the IERS
value for the date (GNSS_LEAP_SECONDS). On the real recordings the raw epochs
agree with the fit to within 0.03-0.08 s (comma2k19 2018 and both 2021 CI
drives), so an edit of the decoded GPS time alone stands out.

Legacy (2018) logs: no initData, and frame times come from the camera state's
end-of-frame time (FrameRef.time_basis 'camera_eof', +0.05 s uncertainty, added
to the timebase uncertainty in every per-frame output).
"""
import argparse
import bisect
import calendar
import itertools
import json
import math
import os
import re
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from openpilot.tools.osint.common import TOOLKIT_VERSION, camera, evidence, export, frames, geo, gnss, logio, privacy, segments, solar, timebase
from openpilot.tools.osint.common.report import Check, Report, Status

TOOL = 'chrono'
TOOL_VERSION = f'{TOOLKIT_VERSION}+chrono.2'

EXIT_NO_TIME = 3
NO_TIME_MSG = ('no usable GNSS time; refusing to fall back to the device clock ' +
               '(use --allow-system-clock to accept an owner-controlled clock with 10 s uncertainty)')

# thresholds
CLOCK_AGREE_S = 2.0
CLOCK_STEP_S = 2.0
EARLY_STEP_WINDOW_S = 120.0
INITDATA_MIN_TOL_S = 2.0
GNSS_JUMP_S = 1.0
GNSS_CONTINUOUS_GAP_S = 2.0
SLOPE_WARN_PPM = 200.0
NAV_PVT_VALID_MIN = 0.90
BREAK_NEAR_S = 15.0
SLOPE_K_SIGMA = 3.0
# raw receiver epochs vs the fit of decoded fixes: real drives agree within 0.03-0.08 s (max 0.082 s on comma2k19,
# 0.075 s on CI drive A, 0.037 s on CI drive B); 0.5 s is far outside that and half the smallest whole-second edit
RAW_TIME_TOL_S = 0.5
RAW_TIME_MIN_OVER = 3  # epochs past RAW_TIME_TOL_S that make GNSS_RAW_TIME FAIL (0.3 s of 10 Hz NAV-PVT)
GPS_EPOCH_UNIX = 315964800  # 1980-01-06T00:00:00Z
GPS_WEEK_S = 604800
# GPS-UTC (leap seconds) from IERS Bulletin C: TAI-UTC minus 19 s. No leap second has been inserted since
# 2016-12-31; IERS Bulletin C 69 (January 2025) announced none at the end of June 2025, so the table is
# known to be complete up to LEAP_TABLE_VALID_UNTIL.
GPS_UTC_LEAP = (('2009-01-01', 15), ('2012-07-01', 16), ('2015-07-01', 17), ('2017-01-01', 18))
LEAP_TABLE_VALID_UNTIL = '2025-12-31'
# GNSS UTC outside this range is receiver garbage (e.g. unresolved time after a cold start), not a time claim
PLAUSIBLE_UTC_MS = (1_262_304_000_000, 4_102_444_800_000)  # 2010-01-01 .. 2100-01-01
# rough, sensor-dependent absolute exposure levels (log2 grey / (integ_lines * gain))
NIGHT_LIKE_PROXY = -14.0
DAY_LIKE_PROXY = -10.0
RELATIVE_STOPS = 1.0

LIMITATIONS = [
  'logMonoTime is publish time; GNSS fixes are published 50-200 ms after measurement, so absolute accuracy is no better than ' +
  'about ±0.2 s (u-blox) or ±1 s (Qualcomm, which uses a hard-coded 18 s leap-second offset).',
  'If GNSS was spoofed, the reference time is spoofed too; read alongside consistency.py.',
  'Without GNSS the only clock belongs to the device owner.',
  'Sun geometry assumes a calibrated narrow road camera; wide/fisheye cameras are approximate.',
  'openpilot\'s timed sets the system clock from GNSS when they differ by 10 s or more, so system-clock agreement is not ' +
  'independent corroboration of GNSS time.',
]
SHADOW_NOTES = [
  'a shadow azimuth is generally matched twice a day (morning and afternoon); use shadow length, ' +
  'other clues or the scene to choose between windows',
  'sloped ground and non-vertical objects bias a measured shadow azimuth; widen --tol when unsure',
]
# real example: the comma2k19 San Francisco segment (2018-08-02, 09:15 PDT) is under marine fog, with no shadows at all
DIRECT_SUN_NOTE = 'shadow directions apply only in direct sunlight: check the frame for overcast or fog before measuring shadows'
EXPOSURE_CAVEAT = 'tunnels, parking structures, headlights and street lighting cause this; heuristic prompt to look, not evidence'


# ---------------------------------------------------------------- UBX framing

UBX_SYNC = b'\xb5\x62'
NAV_PVT = (0x01, 0x07)
_MAX_UBX_PAYLOAD = 8192


def ubx_checksum(data: bytes) -> tuple[int, int]:
  """8-bit Fletcher checksum over class..payload."""
  a = b = 0
  for x in data:
    a = (a + x) & 0xFF
    b = (b + a) & 0xFF
  return a, b


class UbxFramer:
  """Incremental UBX framer. Feed raw bytes (messages may be split across ubloxRaw events)."""

  def __init__(self):
    self.buf = bytearray()
    self.bad_checksum = 0
    self.skipped_bytes = 0

  def feed(self, data: bytes) -> list[tuple[int, int, bytes]]:
    self.buf += data
    out = []
    while True:
      i = self.buf.find(UBX_SYNC)
      if i < 0:
        keep = 1 if self.buf.endswith(UBX_SYNC[:1]) else 0
        self.skipped_bytes += len(self.buf) - keep
        del self.buf[:len(self.buf) - keep]
        break
      if i:
        self.skipped_bytes += i
        del self.buf[:i]
      if len(self.buf) < 6:
        break
      length = struct.unpack_from('<H', self.buf, 4)[0]
      if length > _MAX_UBX_PAYLOAD:
        self.skipped_bytes += 1
        del self.buf[:1]
        continue
      total = 6 + length + 2
      if len(self.buf) < total:
        break
      body = bytes(self.buf[2:6 + length])
      if ubx_checksum(body) == (self.buf[6 + length], self.buf[7 + length]):
        out.append((body[0], body[1], body[4:]))
        del self.buf[:total]
      else:
        self.bad_checksum += 1
        self.skipped_bytes += 1
        del self.buf[:1]
    return out


@dataclass
class NavPvtEpoch:
  valid: int
  t_acc_ns: int
  flags2: int
  utc: str | None
  itow_ms: int = 0
  nano: int = 0
  fix_type: int = 0
  flags: int = 0
  num_sv: int = 0
  utc_s: float | None = None  # UTC with the nanosecond field, None if the date/time fields are unusable


def decode_nav_pvt(payload: bytes) -> NavPvtEpoch | None:
  """Decode the time and fix fields of a NAV-PVT payload (u-blox M8 receiver description, UBX-NAV-PVT):
  iTOW U4 @0, year U2 @4, month..sec U1 @6..10, valid X1 @11, tAcc U4 @12, nano I4 @16, fixType U1 @20,
  flags X1 @21, flags2 X1 @22, numSV U1 @23."""
  if len(payload) < 24:
    return None
  itow, year, month, day, hour, minute, sec, valid, t_acc, nano, fix_type, flags, flags2, num_sv = \
    struct.unpack_from('<IHBBBBBBIiBBBB', payload, 0)
  utc = f'{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}Z'
  utc_s = None
  if 1980 <= year <= 2200 and 1 <= month <= 12 and 1 <= day <= 31 and hour < 24 and minute < 60 and sec <= 60:
    utc_s = calendar.timegm((year, month, day, hour, minute, sec)) + nano * 1e-9
  return NavPvtEpoch(valid, t_acc, flags2, utc, itow, nano, fix_type, flags, num_sv, utc_s)


@dataclass
class RawEpoch:
  """One receiver time epoch from the raw u-blox messages."""
  mono_s: float
  kind: str               # 'nav-pvt' or 'rawx'
  utc_s: float | None     # UTC the receiver reported for this epoch
  confirmed: bool         # NAV-PVT: validDate & validTime & fullyResolved; RAWX: leapSecValid
  leap_s: int | None      # GPS-UTC the receiver used


def published_leap_s(utc_s: float) -> int | None:
  """GPS-UTC in seconds from IERS Bulletin C for a UTC time, None outside 2009-01-01..LEAP_TABLE_VALID_UNTIL."""
  if utc_s > timebase.parse_iso_utc(LEAP_TABLE_VALID_UNTIL + 'T23:59:59Z'):
    return None
  out = None
  for day, n in GPS_UTC_LEAP:
    if utc_s >= timebase.parse_iso_utc(day + 'T00:00:00Z'):
      out = n
  return out


def _nav_pvt_leap(ep: NavPvtEpoch) -> int | None:
  """GPS-UTC implied by NAV-PVT: GPS time of week (iTOW) minus the UTC time of week."""
  if ep.utc_s is None or (ep.valid & 0x07) != 0x07:
    return None
  utc_tow = (ep.utc_s - GPS_EPOCH_UNIX) % GPS_WEEK_S
  d = (ep.itow_ms / 1000.0 - utc_tow + GPS_WEEK_S / 2) % GPS_WEEK_S - GPS_WEEK_S / 2
  return round(d)


def receiver_epochs(drive: logio.Drive) -> tuple[list[RawEpoch], dict | None]:
  """Re-read the segments that contain ubloxRaw or ubloxGnss and return (raw epochs, NAV-PVT statistics or None)."""
  segs = [s for s in drive.segments if s.service_counts.get('ubloxRaw') or s.service_counts.get('ubloxGnss')]
  framer = UbxFramer()
  out: list[RawEpoch] = []
  pvts: list[NavPvtEpoch] = []
  for s in segs:
    rr = logio.read_log(s.log_path)
    for mono, w, inner in logio.iter_timed(rr.events):
      if w == 'ubloxRaw':
        for cls, mid, payload in framer.feed(bytes(inner)):
          if (cls, mid) != NAV_PVT:
            continue
          ep = decode_nav_pvt(payload)
          if ep is None:
            continue
          pvts.append(ep)
          out.append(RawEpoch(mono / 1e9, 'nav-pvt', ep.utc_s, (ep.valid & 0x07) == 0x07, _nav_pvt_leap(ep)))
      elif w == 'ubloxGnss' and inner.which() == 'measurementReport':
        mr = inner.measurementReport
        week, tow, leap = int(mr.gpsWeek), float(mr.rcvTow), int(mr.leapSeconds)
        utc = GPS_EPOCH_UNIX + week * GPS_WEEK_S + tow - leap if week > 0 else None
        out.append(RawEpoch(mono / 1e9, 'rawx', utc, bool(mr.receiverStatus.leapSecValid), leap if week > 0 else None))
  nav = None
  if any(s.service_counts.get('ubloxRaw') for s in segs):
    n = len(pvts)
    n_valid = sum(1 for e in pvts if (e.valid & 0x07) == 0x07)
    nav = {
      'n_epochs': n,
      'n_valid': n_valid,
      'valid_fraction': (n_valid / n) if n else None,
      'median_t_acc_ns': float(np.median([e.t_acc_ns for e in pvts])) if n else None,
      'n_confirmed_date_time': sum(1 for e in pvts if (e.flags2 & 0xC0) == 0xC0),
      'n_gnss_fix_ok': sum(1 for e in pvts if e.flags & 0x01),
      'fix_types': {str(k): v for k, v in sorted(Counter(e.fix_type for e in pvts).items())},
      'bad_checksums': framer.bad_checksum,
      'skipped_bytes': framer.skipped_bytes,
      'valid_definition': 'valid bits validDate & validTime & fullyResolved (0x07)',
    }
  return out, nav


def nav_pvt_stats(drive: logio.Drive) -> dict | None:
  """Summary of NAV-PVT time validity; None if there is no ubloxRaw."""
  return receiver_epochs(drive)[1]


def raw_time_stats(epochs: list[RawEpoch], tb: timebase.Timebase) -> dict:
  """Per message kind: residuals of the receiver's UTC against the fitted timebase, confirmation and leap seconds."""
  out = {}
  for kind in ('nav-pvt', 'rawx'):
    eps = [e for e in epochs if e.kind == kind]
    if not eps:
      continue
    res = []
    for e in eps:
      t = tb.utc(e.mono_s) if e.utc_s is not None else None
      if t is not None and extrapolation_s(tb, e.mono_s) <= GNSS_CONTINUOUS_GAP_S:
        res.append(e.utc_s - t)
    r = np.array(res)
    leaps = Counter(e.leap_s for e in eps if e.leap_s is not None)
    out[kind] = {
      'n_epochs': len(eps),
      'n_confirmed': sum(1 for e in eps if e.confirmed),
      'n_compared': len(res),
      'median_residual_s': float(np.median(r)) if len(r) else None,
      'max_abs_residual_s': float(np.max(np.abs(r))) if len(r) else None,
      'p95_abs_residual_s': float(np.percentile(np.abs(r), 95)) if len(r) else None,
      'n_over_tol': int(np.sum(np.abs(r) > RAW_TIME_TOL_S)) if len(r) else 0,
      'leap_seconds': {str(k): v for k, v in sorted(leaps.items())},
      'first_utc': timebase.iso_utc(next(e.utc_s for e in eps if e.utc_s is not None)) if any(e.utc_s for e in eps) else None,
    }
  return out


# ---------------------------------------------------------------- shared helpers

def _load(route_args: list[str], prefer: str, services: set[str]) -> logio.Drive:
  route = segments.resolve_inputs(route_args)
  return logio.load_drive(route, prefer=prefer, services=services)


def _route_start_mono_s(drive: logio.Drive) -> float | None:
  if drive.segments and drive.segments[0].first_mono is not None:
    return drive.segments[0].first_mono / 1e9
  if drive.gps:
    return drive.gps[0].mono_s
  return None


def frame_table(drive: logio.Drive, cam: str) -> list[frames.FrameRef]:
  """The camera's frame table: its own EncodeIdx service, or the single 2018 EncodeIdx service filtered to the
  encoder type that wrote this camera's video (frames.camera_entries)."""
  return frames.build_frame_table(frames.camera_entries(drive.encode, cam), cam)


def segment_ranges(drive: logio.Drive) -> dict[int, tuple[float, float]]:
  """{seg_num: (mono_start_s, mono_end_s)}.

  initData is written once at logger start and repeated in every segment, so a
  segment's first logMonoTime can be far earlier than its content. The video
  frame times (frame tables of every camera, tagged with their segment) give the
  real span when present; 2018 logs mix several encoders in one EncodeIdx
  service, so raw EncodeIdx entries are not used directly.
  """
  enc: dict[int, list[int]] = {}
  for cam in frames.CAMERA_ENCODE_SERVICE:
    for f in frame_table(drive, cam):
      enc.setdefault(f.seg_num, []).append(f.ts_sof)
  out: dict[int, tuple[float, float]] = {}
  prev_end = None
  for s in drive.segments:
    if s.seg_num in enc:
      a, b = min(enc[s.seg_num]) / 1e9, max(enc[s.seg_num]) / 1e9
    elif s.first_mono is not None and s.last_mono is not None:
      a, b = s.first_mono / 1e9, s.last_mono / 1e9
      if prev_end is not None:
        a = max(a, prev_end)
    else:
      continue
    out[s.seg_num] = (a, b)
    prev_end = b
  return out


def plausible_fixes(fixes: list[gnss.GpsFix]) -> tuple[list[gnss.GpsFix], int]:
  """Drop fixes whose GNSS UTC is outside 2010..2100 (receiver garbage); returns (kept, n_dropped)."""
  lo, hi = PLAUSIBLE_UTC_MS
  kept = [f for f in fixes if f.utc_ms is None or lo <= f.utc_ms < hi]
  return kept, len(fixes) - len(kept)


def _fit(drive: logio.Drive, allow_system_clock: bool) -> timebase.Timebase:
  fixes, _ = plausible_fixes(drive.gps)
  return timebase.fit_timebase(fixes, drive.clocks, allow_system_clock=allow_system_clock)


def _load_timebase(path: str, drive: logio.Drive | None = None) -> timebase.Timebase:
  """Load timebase.json (from fit) or a bare timebase dict. Warns when it was fitted on different logs than `drive`."""
  try:
    with open(path, encoding='utf-8') as f:
      d = json.load(f)
    tb = timebase.Timebase.from_json(d.get('timebase', d))
  except (KeyError, TypeError, AttributeError) as e:
    raise ValueError(f'{path} is not a chrono timebase.json ({type(e).__name__}: {e})') from None
  inputs = (d.get('report') or {}).get('inputs') or []
  if drive is not None and inputs:
    tb_hashes = {i.get('sha256') for i in inputs} - {None}
    tb_dirs = {os.path.basename(os.path.dirname(i.get('path') or '')) for i in inputs} - {''}
    cur = _inputs(drive)
    if not ({i['sha256'] for i in cur} & tb_hashes) and not ({os.path.basename(os.path.dirname(i['path'])) for i in cur} & tb_dirs):
      print(f'warning: {path} was fitted on different log files than this route (no matching hash or segment directory); ' +
            'its times only apply to the drive it was fitted on', file=sys.stderr)
  return tb


def _check_lat_lon(lat: float, lon: float) -> None:
  if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
    raise ValueError(f'invalid position lat={lat} lon={lon} (need -90..90, -180..180)')


def _n_pairs(tb: timebase.Timebase) -> int:
  return sum(p.n_pairs for p in tb.pieces)


def _parse_frame(s: str) -> tuple[int, int]:
  try:
    a, b = s.split(':')
    return int(a), int(b)
  except ValueError:
    raise argparse.ArgumentTypeError(f'expected SEG:IDX, got {s!r}') from None


def _inputs(drive: logio.Drive) -> list[dict]:
  out = []
  for s in drive.segments:
    try:
      h = evidence.sha256_file(s.log_path)
    except OSError:
      h = None
    out.append({'path': s.log_path, 'sha256': h, 'seg_num': s.seg_num, 'kind': s.log_kind, 'truncated': s.read.truncated})
  return out


def _fmt(x, nd=2, unit=''):
  return 'n/a' if x is None else f'{x:.{nd}f}{unit}'


# ---------------------------------------------------------------- fit

_BREAK_RE = re.compile(r'TIMEBASE_BREAK at mono ([-+0-9.eE]+) s \(step ([-+0-9.eE]+) s\)')


def timebase_breaks(tb: timebase.Timebase) -> list[tuple[float, float]]:
  """[(mono_s, step_s)] of every TIMEBASE_BREAK; step is the change of (utc - mono)."""
  out = []
  for n in tb.notes:
    m = _BREAK_RE.match(n)
    if m:
      out.append((float(m.group(1)), float(m.group(2))))
  return out


def clock_check(tb: timebase.Timebase, cmp: dict, route_start_s: float | None, n_clocks: int | None = None) -> list[Check]:
  """CLOCK_AGREEMENT: device wall clock vs GNSS timebase. n_clocks: clocks samples in the logs (None: unknown)."""
  th = {'agree_s': CLOCK_AGREE_S, 'step_s': CLOCK_STEP_S, 'early_window_s': EARLY_STEP_WINDOW_S}
  if n_clocks == 0:
    return [Check('CLOCK_AGREEMENT', Status.SKIP, 'no clocks service in the logs: the device wall clock cannot be compared', thresholds=th)]
  if tb.source == 'system-clock':
    # the timebase is the wall clock itself: comparing them would always "agree" (GNSS_RAW_TIME compares it to the receiver)
    return [Check('CLOCK_AGREEMENT', Status.SKIP, 'the timebase is the device wall clock itself; nothing independent to compare',
                  thresholds=th)]
  if not cmp['n']:
    return [Check('CLOCK_AGREEMENT', Status.SKIP, 'no clocks samples overlap the timebase', thresholds=th)]
  checks: list[Check] = []
  t0 = route_start_s if route_start_s is not None else cmp['deltas'][0][0]
  late, early_ok, early_bad = [], [], []
  breaks = timebase_breaks(tb)
  for st in cmp['steps']:
    rel = st['mono_s'] - t0
    d_step = st['delta_after_s'] - st['delta_before_s']
    # a step in (wall - utc) that mirrors a TIMEBASE_BREAK: the GNSS reference stepped and the wall clock did not
    mirror = next((b for b in breaks if abs(st['mono_s'] - b[0]) <= BREAK_NEAR_S and abs(d_step + b[1]) <= GNSS_JUMP_S), None)
    if mirror is not None:
      checks.append(Check('CLOCK_AGREEMENT', Status.INFO, f'clock delta step at mono={st["mono_s"]:.1f} s ({d_step:+.1f} s) mirrors the ' +
                          f'TIMEBASE_BREAK at mono {mirror[0]:.1f} s: the GNSS time stepped, the device wall clock did not ' +
                          '(a device suspend would move both)', evidence=st, thresholds=th))
      continue
    if rel <= EARLY_STEP_WINDOW_S and abs(st['delta_after_s']) <= CLOCK_AGREE_S:
      early_ok.append(st)
    elif rel <= EARLY_STEP_WINDOW_S:
      early_bad.append(st)
    else:
      late.append(st)
  # after a correcting early step, judge agreement on the corrected samples only
  after = max((s['mono_s'] for s in early_ok), default=-math.inf)
  vals = [d[1] for d in cmp['deltas'] if d[2] and d[0] >= after]
  median = float(np.median(vals)) if vals else cmp['median_delta_s']
  ev = {'n': cmp['n'], 'median_delta_s': median, 'max_abs_delta_s': cmp['max_abs_delta_s'],
        'invalid_count': cmp['invalid_count'], 'steps': cmp['steps']}
  for st in early_ok:
    checks.append(Check('CLOCK_AGREEMENT', Status.INFO, f'timed/NTP set the clock after boot (step at mono={st["mono_s"]:.1f} s, ' +
                        f'{st["delta_before_s"]:+.1f} s -> {st["delta_after_s"]:+.1f} s)', evidence=st, thresholds=th))
  bad = early_bad + late
  inv = f'; {cmp["invalid_count"]} clocks samples marked invalid' if cmp['invalid_count'] else ''
  not_indep = 'timed sets the system clock from GNSS, so agreement is not independent corroboration'
  if bad:
    where = ', '.join(f'mono={s["mono_s"]:.1f} s ({s["delta_after_s"] - s["delta_before_s"]:+.1f} s)' for s in bad)
    checks.append(Check('CLOCK_AGREEMENT', Status.WARN, f'SYSTEM_CLOCK_STEP at {where}{inv}', evidence=ev, thresholds=th,
                        caveat='the device owner controls the wall clock; a step during a drive means it was set or changed ' +
                        '(timed also sets it from GNSS when the first fix arrives late, e.g. after a cold start)'))
  elif median is None:
    checks.append(Check('CLOCK_AGREEMENT', Status.WARN, f'no valid clocks samples{inv}', evidence=ev, thresholds=th))
  elif abs(median) <= CLOCK_AGREE_S:
    checks.append(Check('CLOCK_AGREEMENT', Status.PASS, f'system clock agreed with GNSS within {abs(median):.1f} s{inv}',
                        evidence=ev, thresholds=th, caveat=not_indep))
  else:
    checks.append(Check('CLOCK_AGREEMENT', Status.WARN, f'system clock differs from GNSS by {median:+.1f} s{inv}', evidence=ev,
                        thresholds=th, caveat='the device owner controls the wall clock; it may simply never have been synced'))
  return checks


def initdata_check(tb: timebase.Timebase, drive: logio.Drive) -> tuple[Check, float | None]:
  th = {'min_tol_s': INITDATA_MIN_TOL_S, 'k_uncertainty': 3}
  caveat = ('initData time is the system clock at logger start, often wrong before the first fix, ' +
            'and is repeated in every segment')
  init = drive.init
  t0 = drive.segments[0].first_mono if drive.segments else None
  if init is None and any(s.legacy for s in drive.segments):
    return Check('INITDATA_WALLTIME', Status.SKIP, 'no initData: 2018-format logs did not repeat it in every segment', thresholds=th), None
  if init is None or t0 is None or init.wall_time_ns <= 0:
    return Check('INITDATA_WALLTIME', Status.SKIP, 'no initData wall time', thresholds=th), None
  ref = tb.utc(t0 / 1e9)
  if ref is None:
    return Check('INITDATA_WALLTIME', Status.SKIP, 'route start is outside the fitted timebase', thresholds=th), None
  delta = init.wall_time_ns / 1e9 - ref
  tol = max(INITDATA_MIN_TOL_S, 3 * tb.uncertainty_s)
  ev = {'initdata_wall_utc': timebase.iso_utc(init.wall_time_ns / 1e9), 'gnss_utc_at_start': timebase.iso_utc(ref), 'delta_s': delta,
        'tolerance_s': tol}
  if abs(delta) <= tol:
    return Check('INITDATA_WALLTIME', Status.PASS, f'initData wall time within {abs(delta):.1f} s of GNSS', evidence=ev, thresholds=th), delta
  return Check('INITDATA_WALLTIME', Status.WARN, f'initData wall time off by {delta:+.0f} s', evidence=ev, thresholds=th,
               caveat=caveat), delta


def gnss_jump_check(tb: timebase.Timebase, fixes: list[gnss.GpsFix]) -> Check:
  """Residuals of raw GNSS time pairs against the fit; a jump with continuous mono and no break needs explanation."""
  th = {'jump_s': GNSS_JUMP_S, 'continuous_gap_s': GNSS_CONTINUOUS_GAP_S}
  fixes, _ = plausible_fixes(fixes)
  pairs = sorted((f.mono_s, f.utc_ms / 1000.0) for f in fixes if f.has_fix and f.utc_ms is not None and not (f.lat == 0 and f.lon == 0))
  res = []
  for m, u in pairs:
    t = tb.utc(m)
    if t is not None:
      res.append((m, u - t))
  if len(res) < 2:
    return Check('GNSS_TIME_JUMP', Status.SKIP, 'too few GNSS time pairs', thresholds=th)
  breaks = timebase_breaks(tb)
  jumps, near_break = [], []
  for (m0, r0), (m1, r1) in itertools.pairwise(res):
    if m1 - m0 <= GNSS_CONTINUOUS_GAP_S and abs(r1 - r0) > GNSS_JUMP_S:
      j = {'mono_s': m1, 'jump_s': r1 - r0}
      (near_break if any(abs(m1 - b[0]) <= GNSS_CONTINUOUS_GAP_S for b in breaks) else jumps).append(j)
  # a suspend stops the monotonic clock while UTC runs on, so it can only make (utc - mono) step forward
  mono = [m for m, _ in pairs]
  backward = []
  for bm, step in breaks:
    i = bisect.bisect_left(mono, bm)
    gap = bm - mono[i - 1] if i > 0 else math.inf
    if step < -GNSS_JUMP_S and gap <= GNSS_CONTINUOUS_GAP_S:
      backward.append({'mono_s': bm, 'jump_s': step, 'mono_gap_s': gap})
  ev = {'n_pairs': len(res), 'max_abs_residual_s': max(abs(r) for _, r in res), 'jumps': jumps[:50], 'n_jumps': len(jumps),
        'jumps_at_breaks': near_break[:50], 'backward_breaks': backward,
        'timebase_breaks': [n for n in tb.notes if n.startswith('TIMEBASE_BREAK')]}
  if jumps or backward:
    first = jumps[0] if jumps else backward[0]
    what = f'{len(jumps)} jump(s)' if jumps else f'{len(backward)} backward TIMEBASE_BREAK(s) that a device suspend cannot cause'
    return Check('GNSS_TIME_JUMP', Status.FAIL, 'GNSS time discontinuity consistent with spoofing or a receiver reset ' +
                 f'({what}, first at mono={first["mono_s"]:.1f} s, {first["jump_s"]:+.2f} s)', evidence=ev, thresholds=th,
                 caveat='a receiver cold start can also briefly report wrong time; segments from different boots combined ' +
                 'into one route also break the time series')
  if near_break:
    return Check('GNSS_TIME_JUMP', Status.WARN, f'{len(near_break)} GNSS time jump(s) at a TIMEBASE_BREAK', evidence=ev, thresholds=th,
                 caveat='device suspend or out-of-order segments')
  return Check('GNSS_TIME_JUMP', Status.PASS, f'no GNSS time jump over {GNSS_JUMP_S:.0f} s in {len(res)} pairs ' +
               f'(max residual {ev["max_abs_residual_s"] * 1000:.0f} ms)', evidence=ev, thresholds=th)


def timebase_checks(tb: timebase.Timebase) -> list[Check]:
  checks = []
  pieces = [{'mono_start_s': p.mono_start_s, 'mono_end_s': p.mono_end_s, 'n_pairs': p.n_pairs} for p in tb.pieces]
  checks.append(Check('TIME_SOURCE', Status.INFO, f'{tb.source}: {_n_pairs(tb)} pairs in {len(tb.pieces)} piece(s), ' +
                      f'uncertainty ±{tb.uncertainty_s:.2f} s', evidence={'flags': tb.flags, 'notes': tb.notes, 'pieces': pieces}))
  for n in tb.notes:
    if n.startswith('TIMEBASE_BREAK'):
      checks.append(Check('TIMEBASE_BREAK', Status.WARN, n, thresholds={'step_s': timebase.BREAK_STEP_S, 'persist': timebase.BREAK_PERSIST},
                          caveat='device suspend or out-of-order segments'))
  th = {'max_ppm': SLOPE_WARN_PPM, 'k_sigma': SLOPE_K_SIGMA}
  sig = drift_sigma_ppm(tb)
  ev = {'drift_ppm': tb.drift_ppm, 'drift_sigma_ppm': sig}
  pm = '' if sig is None else f' ± {sig:.0f}'
  if abs(tb.drift_ppm) - SLOPE_K_SIGMA * (sig or 0.0) > SLOPE_WARN_PPM:
    checks.append(Check('SLOPE', Status.WARN, f'monotonic clock drift {tb.drift_ppm:+.0f}{pm} ppm vs GNSS', evidence=ev,
                        thresholds=th, caveat='crystal drift is normally under 50 ppm; large values suggest a bad fit or edited timestamps'))
  else:
    checks.append(Check('SLOPE', Status.PASS, f'drift {tb.drift_ppm:+.1f}{pm} ppm', evidence=ev, thresholds=th,
                        caveat='' if sig is None or sig < 50 else 'the fitted span is short, so the drift is poorly determined'))
  if 'QCOM_LEAP_HARDCODED' in tb.flags:
    checks.append(Check('QCOM_LEAP_HARDCODED', Status.INFO, 'Qualcomm GNSS UTC uses a hard-coded leap-second count; uncertainty set to ±1 s'))
  if 'FEW_PAIRS' in tb.flags:
    checks.append(Check('FEW_PAIRS', Status.WARN, f'only {_n_pairs(tb)} GNSS time pairs (min {timebase.MIN_PAIRS})'))
  if 'SYSTEM_CLOCK_ONLY' in tb.flags:
    checks.append(Check('SYSTEM_CLOCK_ONLY', Status.WARN, 'no GNSS time; using the device wall clock (±10 s)',
                        caveat='the device owner controls this clock; it is not independent evidence of time'))
  return checks


def drift_sigma_ppm(tb: timebase.Timebase) -> float | None:
  """Approximate 1-sigma of the drift of the longest piece: MAD-scaled residual over the span, sqrt(12 / n) for evenly
  spread pairs (the least-squares slope error; Theil-Sen is close to it for normal residuals)."""
  if not tb.pieces:
    return None
  p = max(tb.pieces, key=lambda p: p.mono_end_s - p.mono_start_s)
  span = p.mono_end_s - p.mono_start_s
  if span <= 0 or p.n_pairs < 3:
    return None
  return float(timebase.MAD_SCALE * max(p.mad_s, 1e-4) * math.sqrt(12.0 / p.n_pairs) / span * 1e6)


def nav_pvt_check(stats: dict | None) -> Check:
  th = {'min_valid_fraction': NAV_PVT_VALID_MIN}
  if stats is None:
    return Check('GNSS_TIME_VALIDITY', Status.SKIP, 'no ubloxRaw in the logs (it is only in rlogs)', thresholds=th)
  if not stats['n_epochs']:
    return Check('GNSS_TIME_VALIDITY', Status.SKIP, 'ubloxRaw present but no NAV-PVT epochs decoded', evidence=stats, thresholds=th)
  frac = stats['valid_fraction']
  t_acc = stats['median_t_acc_ns']
  msg = f'{frac * 100:.0f}% of {stats["n_epochs"]} NAV-PVT epochs have valid, fully resolved UTC (median tAcc {t_acc:.0f} ns)'
  if frac < NAV_PVT_VALID_MIN:
    return Check('GNSS_TIME_VALIDITY', Status.WARN, f'GNSS_TIME_UNCONFIRMED: {msg}', evidence=stats, thresholds=th,
                 caveat='the receiver itself did not vouch for its UTC on these epochs (e.g. just after a cold start)')
  return Check('GNSS_TIME_VALIDITY', Status.PASS, msg, evidence=stats, thresholds=th)


def leap_check(epochs: list[RawEpoch]) -> Check:
  """GNSS_LEAP_SECONDS: the GPS-UTC offset the receiver applied vs the IERS value for the date."""
  th = {'table': [list(x) for x in GPS_UTC_LEAP], 'table_valid_until': LEAP_TABLE_VALID_UNTIL}
  used = [(e.leap_s, e.utc_s) for e in epochs if e.leap_s is not None and e.utc_s is not None]
  if not used:
    return Check('GNSS_LEAP_SECONDS', Status.SKIP, 'no receiver leap-second information (needs ubloxRaw NAV-PVT or ubloxGnss RXM-RAWX)',
                 thresholds=th)
  want = published_leap_s(used[0][1])
  got = Counter(n for n, _ in used)
  ev = {'receiver_leap_s': {str(k): v for k, v in sorted(got.items())}, 'published_leap_s': want,
        'date': timebase.iso_utc(used[0][1])[:10]}
  if want is None:
    return Check('GNSS_LEAP_SECONDS', Status.INFO, f'receiver GPS-UTC {got.most_common(1)[0][0]} s; the date is outside the leap-second ' +
                 f'table (2009-01-01..{LEAP_TABLE_VALID_UNTIL}), not verified', evidence=ev, thresholds=th)
  bad = {k: v for k, v in got.items() if k != want}
  if bad:
    return Check('GNSS_LEAP_SECONDS', Status.WARN, f'receiver applied GPS-UTC {sorted(bad)} s on {sum(bad.values())} epoch(s); the ' +
                 f'IERS value for {ev["date"]} is {want} s, so its UTC is off by whole seconds there', evidence=ev, thresholds=th,
                 caveat='a receiver that has not yet decoded the leap-second count uses its firmware default')
  return Check('GNSS_LEAP_SECONDS', Status.PASS, f'receiver GPS-UTC {want} s on {len(used)} epochs matches IERS Bulletin C for {ev["date"]}',
               evidence=ev, thresholds=th)


def raw_validity_check(nav: dict | None, raw: dict, leap: Check) -> Check:
  """GNSS_TIME_VALIDITY: NAV-PVT validity bits when ubloxRaw is logged, else whether RXM-RAWX had confirmed the leap seconds."""
  if nav is not None or 'rawx' not in raw:
    return nav_pvt_check(nav)
  st = raw['rawx']
  th = {'min_valid_fraction': NAV_PVT_VALID_MIN}
  frac = st['n_confirmed'] / st['n_epochs']
  msg = f'{st["n_confirmed"]} of {st["n_epochs"]} RXM-RAWX epochs had a receiver-confirmed leap-second count (leapSecValid)'
  if frac >= NAV_PVT_VALID_MIN:
    return Check('GNSS_TIME_VALIDITY', Status.PASS, msg, evidence=st, thresholds=th)
  if leap.status == Status.PASS:
    return Check('GNSS_TIME_VALIDITY', Status.INFO, f'{msg}; the count it assumed equals the IERS value for the date ' +
                 '(GNSS_LEAP_SECONDS), so its UTC is not affected', evidence=st, thresholds=th,
                 caveat='typical in the first minutes after a cold start: the leap-second count is broadcast only every 12.5 min')
  return Check('GNSS_TIME_VALIDITY', Status.WARN, f'GNSS_TIME_UNCONFIRMED: {msg}', evidence=st, thresholds=th,
               caveat='without a confirmed leap-second count the receiver UTC can be off by whole seconds')


def fix_basis_check(drive: logio.Drive, nav: dict | None) -> Check | None:
  """GNSS_FIX_BASIS: when the receiver never logged its fix flag (2018 logs), fixes are judged by evidence; the receiver's
  own NAV-PVT gnssFixOK, when logged, corroborates or contradicts that judgement."""
  if drive.gps_fix_basis != 'evidence':
    return None
  n_fix = sum(1 for f in drive.gps if f.has_fix)
  msg = (f'{drive.gps_service} never logged its fix flag; {n_fix} of {len(drive.gps)} fixes judged as fixes by accuracy, satellites ' +
         'and agreement with neighbours')
  ev = {'n_fixes': len(drive.gps), 'n_judged_fix': n_fix}
  if not nav or not nav['n_epochs']:
    return Check('GNSS_FIX_BASIS', Status.INFO, msg, evidence=ev)
  ok = nav['n_gnss_fix_ok'] / nav['n_epochs']
  judged = n_fix / max(len(drive.gps), 1)
  ev.update(nav_pvt_fix_ok=nav['n_gnss_fix_ok'], nav_pvt_epochs=nav['n_epochs'], nav_pvt_fix_types=nav['fix_types'])
  msg += f'; the receiver\'s raw NAV-PVT reports gnssFixOK on {nav["n_gnss_fix_ok"]} of {nav["n_epochs"]} epochs'
  if judged - ok > 0.1:
    return Check('GNSS_FIX_BASIS', Status.WARN, msg, evidence=ev, thresholds={'max_fraction_gap': 0.1},
                 caveat='positions the receiver itself did not mark as fixes were used; see consistency.py')
  return Check('GNSS_FIX_BASIS', Status.INFO, msg, evidence=ev, thresholds={'max_fraction_gap': 0.1})


def raw_time_check(raw: dict, tb: timebase.Timebase | None = None) -> Check:
  """GNSS_RAW_TIME: UTC of the receiver's own time messages vs the timebase fitted to the decoded GPS fixes.

  With a system-clock timebase (no decoded fixes) the raw messages are the only GNSS time left: the check then reports
  how far the wall clock is from the receiver, and that decoded GPS is missing although the receiver was logging."""
  th = {'tol_s': RAW_TIME_TOL_S, 'min_epochs_over_tol': RAW_TIME_MIN_OVER}
  rows = {k: v for k, v in raw.items() if v['n_compared']}
  if not rows:
    return Check('GNSS_RAW_TIME', Status.SKIP, 'no raw receiver time epochs inside the fitted timebase ' +
                 '(needs ubloxRaw NAV-PVT or ubloxGnss RXM-RAWX)', evidence=raw, thresholds=th)
  if tb is not None and tb.source == 'system-clock':
    k, v = next(iter(rows.items()))
    off = -v['median_residual_s']
    # the system-clock timebase claims +-uncertainty_s; a wall clock further than that from the receiver's own UTC
    # contradicts the times chrono would otherwise report (e.g. decoded GPS removed and the wall clock set)
    st = Status.FAIL if abs(off) > tb.uncertainty_s else Status.WARN
    return Check('GNSS_RAW_TIME', st, f'no usable decoded GPS fixes, but the receiver logged {v["n_epochs"]} raw {k} time epochs: ' +
                 f'the device wall clock differs from the receiver UTC by {off:+.2f} s', evidence=raw,
                 thresholds={'system_clock_uncertainty_s': tb.uncertainty_s},
                 caveat='decoded GPS missing while the receiver was running: ubloxd was not running, or the fixes were removed')
  # a single raw epoch off is not enough (no real drive has one past 0.09 s, but one bad message should not FAIL a drive);
  # RAW_TIME_MIN_OVER epochs past the tolerance means part of the fit is off, however short (e.g. an edited tail)
  bad = {k: v for k, v in rows.items() if abs(v['median_residual_s']) > RAW_TIME_TOL_S or v['n_over_tol'] >= RAW_TIME_MIN_OVER}
  desc = ', '.join(f'{k} {v["n_compared"]} epochs median {v["median_residual_s"] * 1000:+.0f} ms' for k, v in rows.items())
  if bad:
    k, v = next(iter(bad.items()))
    return Check('GNSS_RAW_TIME', Status.FAIL, f'decoded GPS time disagrees with the receiver\'s raw {k} time: median ' +
                 f'{v["median_residual_s"]:+.2f} s, {v["n_over_tol"]} of {v["n_compared"]} epochs off by more than {RAW_TIME_TOL_S:.1f} s',
                 evidence=raw, thresholds=th,
                 caveat='the decoded fixes (gpsLocationExternal) were edited without re-encoding the raw receiver messages, logs ' +
                 'from different drives were combined, or ubloxd mis-decoded the time')
  return Check('GNSS_RAW_TIME', Status.PASS, f'raw receiver time agrees with the fit within {RAW_TIME_TOL_S:.1f} s ({desc})', evidence=raw, thresholds=th,
               caveat='raw and decoded time come from the same receiver: this detects edits of the decoded GPS alone, not spoofing')


def cmd_fit(args) -> int:
  drive = _load(args.route, args.prefer, {'gps', 'clocks', 'encode', 'bookmarks'})
  tb = _fit(drive, args.allow_system_clock)
  if tb.source == 'none':
    print(NO_TIME_MSG, file=sys.stderr)
    return EXIT_NO_TIME
  cmp = timebase.compare_clocks(tb, drive.clocks)
  start = _route_start_mono_s(drive)
  checks = timebase_checks(tb)
  _, n_implausible = plausible_fixes(drive.gps)
  if n_implausible:
    checks.append(Check('GNSS_TIME_IMPLAUSIBLE', Status.WARN, f'{n_implausible} GNSS fix(es) with UTC outside 2010..2100 ignored',
                        evidence={'n_dropped': n_implausible}, thresholds={'utc_ms_range': list(PLAUSIBLE_UTC_MS)},
                        caveat='usually unresolved receiver time just after a cold start'))
  for s in drive.segments:
    if s.read.truncated:
      checks.append(Check('LOG_TRUNCATED', Status.WARN, f'segment {s.seg_num} log is truncated: times cover only its readable part',
                          scope=f'segment {s.seg_num}', evidence={'path': s.log_path, 'events_parsed': s.read.events_parsed},
                          caveat='power loss truncates the last segment too; see evidence.py inventory'))
  cchecks = clock_check(tb, cmp, start, len(drive.clocks))
  checks += cchecks
  ic, idelta = initdata_check(tb, drive)
  checks.append(ic)
  checks.append(gnss_jump_check(tb, drive.gps))
  epochs, nav = receiver_epochs(drive)
  raw = raw_time_stats(epochs, tb)
  lc = leap_check(epochs)
  nc = raw_validity_check(nav, raw, lc)
  checks += [nc, lc, raw_time_check(raw, tb)]
  fb = fix_basis_check(drive, nav)
  if fb is not None:
    checks.append(fb)
  if nc.status == Status.WARN and 'GNSS_TIME_UNCONFIRMED' not in tb.flags:
    tb.flags.append('GNSS_TIME_UNCONFIRMED')

  seg_rows = []
  for seg, (a, b) in sorted(segment_ranges(drive).items()):
    ua, ub = tb.utc(a), tb.utc(b)
    seg_rows.append({'seg_num': seg, 'utc_start': timebase.iso_utc(ua) if ua is not None else None,
                     'utc_end': timebase.iso_utc(ub) if ub is not None else None})

  params = {'camera': args.camera, 'allow_system_clock': args.allow_system_clock, 'prefer': args.prefer}
  rep = Report(TOOL, TOOL_VERSION, params, _inputs(drive), checks, list(LIMITATIONS), evidence.utc_now_iso(),
               extra={'gps_service': drive.gps_service})

  n_frames = None
  if args.frames:
    n_frames = write_frames_csv(args.frames, drive, tb, args.camera)

  out = {
    'timebase': tb.to_json(),
    'clock_comparison': cmp,
    'initdata_delta_s': idelta,
    'nav_pvt': nav,
    'receiver_time': raw,
    'segments': seg_rows,
    'report': rep.to_dict(),
    'limitations': list(LIMITATIONS),
  }
  evidence.write_canonical(args.output, out)
  print(rep.to_console())
  print()
  print(fit_summary(tb, cchecks, idelta))
  if n_frames is not None:
    print(f'wrote {n_frames} frame rows to {args.frames}')
  print(f'wrote {args.output}')
  return rep.exit_code()


def fit_summary(tb: timebase.Timebase, clock_checks: list[Check], idelta: float | None) -> str:
  mad = max((p.mad_s for p in tb.pieces), default=0.0)
  src = tb.source.replace('gnss-', '')
  parts = [f'UTC fit from {_n_pairs(tb)} {"GNSS fixes" if tb.source.startswith("gnss") else "clock samples"} ({src}), ' +
           f'residual MAD {mad * 1000:.0f} ms, drift {tb.drift_ppm:.0f} ppm, uncertainty ±{tb.uncertainty_s:.2f} s']
  final = next((c for c in reversed(clock_checks) if c.status != Status.INFO), None)
  med = final.evidence.get('median_delta_s') if final is not None else None
  if final is not None and tb.source != 'system-clock':
    if final.summary.startswith('SYSTEM_CLOCK_STEP'):
      parts.append('system clock stepped during the drive')
    elif med is not None:
      parts.append(f'system clock agreed within {abs(med):.1f} s' if abs(med) <= CLOCK_AGREE_S else f'system clock off by {med:+.1f} s')
  if idelta is not None:
    if abs(idelta) > max(INITDATA_MIN_TOL_S, 3 * tb.uncertainty_s):
      parts.append(f'initData wall time off by {idelta:.0f} s (pre-fix boot)')
    else:
      parts.append(f'initData wall time within {abs(idelta):.1f} s')
  return '; '.join(parts)


FRAME_HEADER = ['camera', 'seg_num', 'frame_idx', 'frame_id', 'keyframe', 'mono_sof_s', 'time_basis', 'utc_iso', 'utc_s', 'uncertainty_s',
                'extrapolated_s']


def frame_uncertainty_s(tb: timebase.Timebase, f: frames.FrameRef) -> float:
  """Timebase uncertainty plus the frame time's own (0 with EncodeIdx timestampSof; up to one frame period or the log
  lag for the 2018 fallbacks)."""
  return tb.uncertainty_s + f.time_unc_s


def frame_rows(drive: logio.Drive, tb: timebase.Timebase, cam: str) -> list[list]:
  """One row per FrameRef. Frame time comes from EncodeIdx timestampSof (or, on 2018 logs, the camera state of the same
  frameId), never from frame index * 1/20 s. keyframe is empty when the encoder did not log keyframe flags."""
  rows = []
  for f in frame_table(drive, cam):
    m = f.ts_sof / 1e9
    u = tb.utc(m)
    ext = extrapolation_s(tb, m)
    rows.append([f.camera, f.seg_num, f.frame_idx, f.frame_id, int(f.keyframe) if f.encoder_meta else '', f'{m:.9f}', f.time_basis,
                 timebase.iso_utc(u) if u is not None else '', f'{u:.3f}' if u is not None else '',
                 f'{frame_uncertainty_s(tb, f):.3f}', f'{ext:.1f}' if math.isfinite(ext) else ''])
  return rows


def write_frames_csv(path: str, drive: logio.Drive, tb: timebase.Timebase, cam: str) -> int:
  rows = frame_rows(drive, tb, cam)
  if not rows:
    print(f'note: no {cam} EncodeIdx in these logs; {path} has a header only', file=sys.stderr)
  export.write_csv(path, FRAME_HEADER, rows, identifiers=privacy.collect_identifiers(drive.init, drive.car_vin, drive.route))
  return len(rows)


# ---------------------------------------------------------------- when

def cmd_when(args) -> int:
  services = {'encode', 'bookmarks'} if args.timebase else {'gps', 'clocks', 'encode', 'bookmarks'}
  drive = _load(args.route, args.prefer, services)
  tb = _load_timebase(args.timebase, drive) if args.timebase else _fit(drive, args.allow_system_clock)
  if tb.source == 'none':
    print(NO_TIME_MSG, file=sys.stderr)
    return EXIT_NO_TIME
  what = ''
  extra_unc = 0.0
  if args.frame is not None:
    seg, idx = args.frame
    table = frame_table(drive, args.camera)
    f = frames.find_frame(table, seg, idx)
    if f is None:
      print(f'frame {seg}:{idx} not found in {args.camera} EncodeIdx', file=sys.stderr)
      return 2
    mono = f.ts_sof / 1e9
    extra_unc = f.time_unc_s
    what = f'{args.camera} {seg}:{idx} (frameId {f.frame_id}, time from {f.time_basis})'
  elif args.bookmark is not None:
    if not 0 <= args.bookmark < len(drive.bookmarks):
      print(f'bookmark {args.bookmark} not found ({len(drive.bookmarks)} bookmarks in route)', file=sys.stderr)
      return 2
    mono = drive.bookmarks[args.bookmark] / 1e9
    what = f'bookmark {args.bookmark}'
  else:
    mono = float(args.mono)
    what = 'logMonoTime'
  u = tb.utc(mono)
  if u is None:
    print(f'{what} at mono {mono:.3f} s is outside the timebase (more than {timebase.MAX_EXTRAPOLATE_S:.0f} s from any fit)',
          file=sys.stderr)
    return 2
  print(f'{timebase.iso_utc(u)} ± {tb.uncertainty_s + extra_unc:.2f} s ({tb.source}, {_n_pairs(tb)} pairs)')
  print(f'  {what}, mono {mono:.9f} s', file=sys.stderr)
  ext = extrapolation_s(tb, mono)
  if ext > 0:
    print(f'  note: extrapolated {ext:.1f} s beyond the GNSS fit (no time pairs around this moment)', file=sys.stderr)
  return 0


def extrapolation_s(tb: timebase.Timebase, mono_s: float) -> float:
  """Distance (s) from mono_s to the nearest fitted piece; 0 inside a piece."""
  if not tb.pieces:
    return math.inf
  return max(0.0, min(max(p.mono_start_s - mono_s, mono_s - p.mono_end_s) for p in tb.pieces))


# ---------------------------------------------------------------- sun

SUN_RADIUS_DEG = 0.833  # refraction-corrected elevation of the upper limb at sunrise/sunset


def shadow_side(shadow_az: float, cam_az: float) -> str:
  x = float(geo.wrap180(shadow_az - cam_az))
  if abs(x) < 45:
    return 'away from the camera'
  if abs(x) > 135:
    return 'toward the camera'
  return 'right' if x > 0 else 'left'


def sun_at(utc_s: float, lat: float, lon: float, unc_s: float = 0.0) -> dict:
  az, el = solar.sun_position(utc_s, lat, lon)
  saz, ratio = solar.shadow(az, el)
  out = {'utc': timebase.iso_utc(utc_s), 'utc_s': utc_s, 'lat': lat, 'lon': lon, 'sun_az_deg': az, 'sun_el_deg': el,
         'refraction': True, 'day_phase': solar.day_phase(el), 'shadow_az_deg': saz, 'shadow_length_ratio': ratio,
         'time_uncertainty_s': unc_s}
  if unc_s > 0 and math.isfinite(unc_s):
    azs, els = solar.sun_position(np.array([utc_s - unc_s, utc_s + unc_s]), lat, lon)
    out['sun_az_spread_deg'] = float(abs(geo.wrap180(azs[1] - azs[0])))
    out['sun_el_spread_deg'] = float(abs(els[1] - els[0]))
  else:
    out['sun_az_spread_deg'] = 0.0
    out['sun_el_spread_deg'] = 0.0
  return out


def camera_offsets(rel_az_deg: float, el_deg: float, pitch_down_deg: float) -> tuple[float, float] | None:
  """Exact pinhole offsets (atan(x/z), atan(y/z)) in degrees of a direction at azimuth rel_az_deg from the camera heading and
  elevation el_deg above the horizon, for a camera pitched down by pitch_down_deg. None if behind the image plane.

  Adding pitch to elevation and using tan(az), tan(el) separately is only right on the optical axis; off axis the row is
  tan(el)/cos(az), which matters for a low sun 20-40 deg off-centre."""
  a, e, p = math.radians(rel_az_deg), math.radians(el_deg), math.radians(pitch_down_deg)
  x, y, z = math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)
  zc = z * math.cos(p) - y * math.sin(p)
  yc = z * math.sin(p) + y * math.cos(p)
  if zc <= 1e-9:
    return None
  return math.degrees(math.atan2(x, zc)), math.degrees(math.atan2(yc, zc))


def _latest_calib(calib: list, mono_ns: int):
  i = bisect.bisect_right([c.mono for c in calib], mono_ns)
  return calib[i - 1] if i > 0 else None


def video_size(drive: logio.Drive, cam: str, seg: int) -> tuple[int, int] | None:
  """(width, height) of the segment's video for this camera, None without the file or ffprobe. The size identifies the
  camera when the logs do not (2018 logs have no initData; 1164x874 is the EON road camera)."""
  sf = drive.route.segment(seg) if drive.route is not None else None
  path = sf.files.get(cam) if sf is not None else None
  if not path:
    return None
  try:
    info = frames.ffprobe_stream(path)
  except RuntimeError:
    return None
  return (int(info['width']), int(info['height'])) if info['width'] and info['height'] else None


def sun_for_frame(drive: logio.Drive, tb: timebase.Timebase, seg: int, idx: int, cam: str) -> dict | None:
  table = frame_table(drive, cam)
  f = frames.find_frame(table, seg, idx)
  if f is None:
    return None
  mono = f.ts_sof / 1e9
  u = tb.utc(mono)
  fixes, _ = gnss.filter_fixes(drive.gps)
  fx = gnss.interpolate(fixes, mono)
  out: dict = {'frame': {'camera': cam, 'seg_num': seg, 'frame_idx': idx, 'frame_id': f.frame_id, 'mono_sof_s': mono,
                         'time_basis': f.time_basis, 'time_uncertainty_s': f.time_unc_s},
               'timebase': {'source': tb.source, 'uncertainty_s': tb.uncertainty_s, 'n_pairs': _n_pairs(tb)}}
  if u is None or fx is None:
    out['error'] = 'no UTC for this frame' if u is None else 'no GNSS position at this frame'
    return out
  out.update(sun_at(u, fx.lat, fx.lon, frame_uncertainty_s(tb, f)))
  out['position_h_acc_m'] = fx.h_acc_m
  course, course_sigma = gnss.course_at(fixes, mono)
  calib = _latest_calib(drive.calib, f.ts_sof)
  out['course_deg'] = course
  out['course_sigma_deg'] = course_sigma
  out['calibration'] = None if calib is None else {'status': calib.status, 'rpy_rad': list(calib.rpy)}
  if course is None:
    out['camera'] = None
    out['note'] = 'vehicle course unknown (stopped or no GNSS track); camera-relative geometry not computed'
    return out
  cam_az, pitch_down, pose_sigma, calibrated = camera.camera_pose(course, calib)
  cam_sigma = math.hypot(pose_sigma, course_sigma)
  rel_az = float(geo.wrap180(out['sun_az_deg'] - cam_az))
  rel_el = out['sun_el_deg'] + pitch_down
  model = None
  model_err = None
  size = video_size(drive, cam, seg)
  try:
    model = camera.camera_model(drive.device_type or '', drive.sensor or '', cam, size)
  except KeyError as e:
    model_err = str(e)
  offs = camera_offsets(rel_az, out['sun_el_deg'], pitch_down)
  pix = model.pixel_for_offset(*offs) if (model is not None and offs is not None) else None
  side = shadow_side(out['shadow_az_deg'], cam_az)
  out['camera'] = {
    'azimuth_deg': cam_az, 'pitch_down_deg': pitch_down, 'azimuth_sigma_deg': cam_sigma, 'calibrated': calibrated,
    'model': None if model is None else {'name': model.name, 'width': model.width, 'height': model.height,
                                         'hfov_deg': model.hfov_deg, 'vfov_deg': model.vfov_deg, 'fisheye': model.fisheye},
    'model_error': model_err,
  }
  out['rel_az_deg'] = rel_az
  out['rel_el_deg'] = rel_el
  out['rel_az_sigma_deg'] = math.hypot(cam_sigma, out['sun_az_spread_deg'] / 2)
  if out['sun_el_deg'] <= -SUN_RADIUS_DEG:
    pix = None
    out['note'] = 'sun below the horizon: not visible, no direct-sun shadows'
  out['in_view'] = pix is not None if model is not None else None
  out['sun_pixel'] = None if pix is None else [pix[0], pix[1]]
  out['shadow_side'] = side if out['shadow_length_ratio'] is not None else None
  out['extrapolated_s'] = extrapolation_s(tb, mono)
  if out['shadow_length_ratio'] is not None:
    out['shadow_note'] = DIRECT_SUN_NOTE
  out['shadow_rel_deg'] = float(geo.wrap180(out['shadow_az_deg'] - cam_az))
  return out


def _print_sun(d: dict) -> None:
  print(f'UTC {d["utc"]} at {d["lat"]:.6f}, {d["lon"]:.6f}')
  unc = d.get('time_uncertainty_s') or 0.0
  az_sp = f' (±{d["sun_az_spread_deg"] / 2:.3f} for ±{unc:.2f} s)' if unc else ''
  print(f'sun azimuth {d["sun_az_deg"]:.2f} deg{az_sp}, elevation {d["sun_el_deg"]:.2f} deg (refraction-corrected), {d["day_phase"]}')
  ratio = d['shadow_length_ratio']
  if ratio is None:
    print(f'sun too low (elevation <= 0.5 deg): no usable direct-sun shadows (anti-solar azimuth {d["shadow_az_deg"]:.1f} deg)')
  else:
    print(f'shadow azimuth {d["shadow_az_deg"]:.1f} deg, length/height {_fmt(ratio)}')
  cam = d.get('camera')
  if cam:
    print(f'camera azimuth {cam["azimuth_deg"]:.1f} ± {cam["azimuth_sigma_deg"]:.1f} deg ' +
          f'({"calibrated" if cam["calibrated"] else "uncalibrated"}), pitch down {cam["pitch_down_deg"]:.2f} deg')
    pos = 'right' if d['rel_az_deg'] > 0 else 'left'
    if d['in_view'] is None:
      view = f'in view unknown ({cam["model_error"]})'
    elif d['in_view']:
      view = 'IN VIEW at pixel ({:.0f}, {:.0f})'.format(*d['sun_pixel'])
    else:
      view = 'not in view'
    print(f'sun is {abs(d["rel_az_deg"]):.1f} ± {d["rel_az_sigma_deg"]:.1f} deg to the {pos} of the optical axis, {view}')
    if d['shadow_side'] is not None:
      print(f'shadows of vertical objects point to {d["shadow_az_deg"]:.0f} deg ({d["shadow_side"]})')
    if d.get('shadow_note'):
      print(f'note: {d["shadow_note"]}')
    if cam['model'] and cam['model']['fisheye']:
      print('note: fisheye camera approximated as pinhole; pixel and in-view results are approximate')
  if d.get('note'):
    print(d['note'])


def cmd_sun(args) -> int:
  if args.route:
    if args.frame is None:
      print('sun with ROUTE needs --frame SEG:IDX', file=sys.stderr)
      return 2
    services = {'gps', 'clocks', 'encode', 'calib', 'camera'}
    drive = _load(args.route, args.prefer, services)
    tb = _load_timebase(args.timebase, drive) if args.timebase else _fit(drive, args.allow_system_clock)
    if tb.source == 'none':
      print(NO_TIME_MSG, file=sys.stderr)
      return EXIT_NO_TIME
    d = sun_for_frame(drive, tb, args.frame[0], args.frame[1], args.camera)
    if d is None:
      print(f'frame {args.frame[0]}:{args.frame[1]} not found in {args.camera} EncodeIdx', file=sys.stderr)
      return 2
    if 'error' in d:
      print(d['error'], file=sys.stderr)
      return 2
    d['inputs'] = _inputs(drive)
  else:
    if args.lat is None or args.lon is None or args.utc is None:
      print('sun needs --lat, --lon and --utc, or ROUTE --frame SEG:IDX', file=sys.stderr)
      return 2
    _check_lat_lon(args.lat, args.lon)
    if not (math.isfinite(args.utc_uncertainty) and args.utc_uncertainty >= 0):
      raise ValueError(f'--utc-uncertainty must be a finite number >= 0, got {args.utc_uncertainty}')
    d = sun_at(timebase.parse_iso_utc(args.utc), args.lat, args.lon, args.utc_uncertainty)
  d['limitations'] = list(LIMITATIONS)
  d['tool'] = TOOL
  d['tool_version'] = TOOL_VERSION
  _print_sun(d)
  if args.json:
    evidence.write_canonical(args.json, d)
  return 0


# ---------------------------------------------------------------- shadow-solve

def shadow_windows(lat: float, lon: float, date: str, shadow_az: float, tol: float) -> list[tuple[float, float]]:
  """Windows on the UTC day `date`, not cut at UTC midnight: a window that runs into the previous or next UTC day keeps its
  true start/end (local afternoons west of Greenwich cross 00:00Z)."""
  d0 = timebase.parse_iso_utc(date[:10] + 'T00:00:00Z')
  wins: list[tuple[float, float]] = []
  for k in (-1, 0, 1):
    day = timebase.iso_utc(d0 + k * 86400, ms=False)[:10]
    for a, b in solar.solve_shadow_azimuth(lat, lon, day, shadow_az, tol):
      if wins and a - wins[-1][1] <= 31.0:  # solve_shadow_azimuth samples every 30 s and may stop short of midnight
        wins[-1] = (wins[-1][0], max(wins[-1][1], b))
      else:
        wins.append((a, b))
  return [(a, b) for a, b in wins if b >= d0 and a < d0 + 86400]


def cmd_shadow_solve(args) -> int:
  _check_lat_lon(args.lat, args.lon)
  if not (math.isfinite(args.shadow_az) and math.isfinite(args.tol) and 0 < args.tol <= 180):
    raise ValueError(f'need a finite --shadow-az and 0 < --tol <= 180 (got {args.shadow_az}, {args.tol})')
  wins = shadow_windows(args.lat, args.lon, args.date, args.shadow_az, args.tol)
  rows = []
  for a, b in wins:
    mid = (a + b) / 2
    az, el = solar.sun_position(mid, args.lat, args.lon)
    _, ratio = solar.shadow(az, el)
    rows.append({'start_utc': timebase.iso_utc(a, ms=False), 'end_utc': timebase.iso_utc(b, ms=False), 'start_s': a, 'end_s': b,
                 'mid_sun_el_deg': el, 'mid_shadow_length_ratio': ratio})
  print(f'shadow azimuth {args.shadow_az:.1f} ± {args.tol:.1f} deg at {args.lat:.5f}, {args.lon:.5f} on {args.date} (UTC):')
  for r in rows:
    print(f'  {r["start_utc"]} .. {r["end_utc"]}  (sun elevation {r["mid_sun_el_deg"]:.1f} deg, ' +
          f'shadow length/height {_fmt(r["mid_shadow_length_ratio"])})')
  if not rows:
    print('  no window: the sun never casts a shadow in that direction on this day (within tolerance)')
  for n in SHADOW_NOTES:
    print(f'note: {n}')
  if args.json:
    evidence.write_canonical(args.json, {
      'tool': TOOL, 'tool_version': TOOL_VERSION,
      'params': {'lat': args.lat, 'lon': args.lon, 'date': args.date, 'shadow_az_deg': args.shadow_az, 'tol_deg': args.tol},
      'windows': rows, 'notes': list(SHADOW_NOTES),
    })
  return 0 if rows else 1


# ---------------------------------------------------------------- exposure

EXPOSURE_HEADER = ['seg_num', 'utc_mid', 'lat', 'lon', 'sun_el', 'day_phase', 'median_gain', 'median_integ_lines', 'median_grey',
                   'brightness_proxy', 'flag']


@dataclass
class SegExposure:
  seg_num: int
  mono_mid_s: float
  utc_mid: float | None = None
  lat: float | None = None
  lon: float | None = None
  sun_el: float | None = None
  median_gain: float | None = None
  median_integ: float | None = None
  median_grey: float | None = None
  proxy: float | None = None
  flag: str = ''
  extra: dict = field(default_factory=dict)


def brightness_proxy(grey: float, integ_lines: float, gain: float) -> float:
  return math.log2(grey / max(integ_lines * gain, 1e-6))


def exposure_rows(drive: logio.Drive, tb: timebase.Timebase, night_el: float, day_el: float,
                  night_proxy: float = NIGHT_LIKE_PROXY, day_proxy: float = DAY_LIKE_PROXY) -> list[SegExposure]:
  ranges = segment_ranges(drive)
  fixes, _ = gnss.filter_fixes(drive.gps)
  fix_ts = [f.mono_s for f in fixes]
  ok = [s for s in drive.camera_states if s.gain > 0 and s.integ_lines > 0 and math.isfinite(s.gain) and
        math.isfinite(s.measured_grey_fraction) and s.measured_grey_fraction > 0]
  states = sorted(ok, key=lambda s: s.ts_sof or s.mono)
  st_ts = [(s.ts_sof or s.mono) / 1e9 for s in states]
  out: list[SegExposure] = []
  for seg, (a, b) in sorted(ranges.items()):
    i0, i1 = bisect.bisect_left(st_ts, a), bisect.bisect_right(st_ts, b)
    sel = states[i0:i1]
    r = SegExposure(seg, (a + b) / 2)
    if sel:
      r.median_gain = float(np.median([s.gain for s in sel]))
      r.median_integ = float(np.median([s.integ_lines for s in sel]))
      r.median_grey = float(np.median([s.measured_grey_fraction for s in sel]))
      r.proxy = float(np.median([brightness_proxy(s.measured_grey_fraction, s.integ_lines, s.gain) for s in sel]))
    r.utc_mid = tb.utc(r.mono_mid_s)
    fx = gnss.interpolate(fixes, r.mono_mid_s)
    if fx is None and fixes:
      j = min(range(len(fixes)), key=lambda k: abs(fix_ts[k] - r.mono_mid_s))
      if abs(fix_ts[j] - r.mono_mid_s) <= 60.0:
        fx = fixes[j]
    if fx is not None:
      r.lat, r.lon = fx.lat, fx.lon
    if r.utc_mid is not None and r.lat is not None:
      _, r.sun_el = solar.sun_position(r.utc_mid, r.lat, r.lon)
    out.append(r)
  proxies = np.array([r.proxy for r in out if r.proxy is not None])
  if len(proxies):
    lo, hi, med = np.percentile(proxies, 10), np.percentile(proxies, 90), float(np.median(proxies))
    for r in out:
      if r.proxy is None or r.sun_el is None:
        continue
      if r.sun_el > day_el and r.proxy <= lo and (r.proxy <= med - RELATIVE_STOPS or r.proxy <= night_proxy):
        r.flag = 'NIGHT_EXPOSURE_IN_DAYLIGHT'
      elif r.sun_el < night_el and r.proxy >= hi and (r.proxy >= med + RELATIVE_STOPS or r.proxy >= day_proxy):
        r.flag = 'DAY_EXPOSURE_AT_NIGHT'
  return out


def cmd_exposure(args) -> int:
  drive = _load(args.route, args.prefer, {'gps', 'clocks', 'encode', 'camera'})
  tb = _fit(drive, args.allow_system_clock)
  if tb.source == 'none':
    print(NO_TIME_MSG, file=sys.stderr)
    return EXIT_NO_TIME
  rows = exposure_rows(drive, tb, args.night_el, args.day_el, args.night_proxy, args.day_proxy)
  th = {'night_el_deg': args.night_el, 'day_el_deg': args.day_el, 'decile': 10, 'relative_stops': RELATIVE_STOPS,
        'night_like_proxy': args.night_proxy, 'day_like_proxy': args.day_proxy}
  checks = []
  for r in rows:
    if r.flag:
      checks.append(Check(r.flag, Status.WARN, f'segment {r.seg_num}: sun elevation {r.sun_el:.1f} deg but brightness proxy {r.proxy:.1f}',
                          scope=f'segment {r.seg_num}', evidence={'sun_el': r.sun_el, 'brightness_proxy': r.proxy, 'median_gain': r.median_gain,
                                                                  'median_integ_lines': r.median_integ}, thresholds=th, caveat=EXPOSURE_CAVEAT))
  n_meas = sum(1 for r in rows if r.proxy is not None and r.sun_el is not None)
  if not n_meas:
    if not drive.camera_states:
      why = 'no road camera states (narrowRoadCameraState) in the logs'
    elif all(r.proxy is None for r in rows):
      why = (f'{len(drive.camera_states)} camera states, but none logs gain and measured grey (e.g. 2018-format logs record only ' +
             'integration lines), so brightness cannot be estimated')
    else:
      why = 'no segment with camera exposure data has a GNSS position and UTC'
    checks.append(Check('EXPOSURE_VS_SUN', Status.SKIP, why, thresholds=th))
  elif not checks:
    checks.append(Check('EXPOSURE_VS_SUN', Status.PASS, f'camera exposure consistent with sun elevation in {n_meas} segment(s)', thresholds=th))
  csv_rows = [[r.seg_num, timebase.iso_utc(r.utc_mid) if r.utc_mid is not None else '', _opt(r.lat, 6), _opt(r.lon, 6), _opt(r.sun_el, 2),
               solar.day_phase(r.sun_el) if r.sun_el is not None else '', _opt(r.median_gain, 3), _opt(r.median_integ, 1),
               _opt(r.median_grey, 4), _opt(r.proxy, 3), r.flag] for r in rows]
  if args.csv:
    export.write_csv(args.csv, EXPOSURE_HEADER, csv_rows, identifiers=privacy.collect_identifiers(drive.init, drive.car_vin, drive.route))
  rep = Report(TOOL, TOOL_VERSION, {'night_el': args.night_el, 'day_el': args.day_el, 'night_proxy': args.night_proxy,
                                    'day_proxy': args.day_proxy, 'allow_system_clock': args.allow_system_clock, 'prefer': args.prefer},
               _inputs(drive), checks, list(LIMITATIONS),
               evidence.utc_now_iso())
  if args.json:
    rep.to_json(args.json)
  w = [max([len(h)] + [len(str(cr[i])) for cr in csv_rows]) for i, h in enumerate(EXPOSURE_HEADER)]
  print('  '.join(h.ljust(x) for h, x in zip(EXPOSURE_HEADER, w, strict=True)).rstrip())
  for cr in csv_rows:
    print('  '.join(str(v).ljust(x) for v, x in zip(cr, w, strict=True)).rstrip())
  print()
  print(rep.to_console())
  return rep.exit_code()


def _opt(x, nd):
  return '' if x is None else f'{x:.{nd}f}'


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(prog='chrono.py', description='Chronolocation for your own openpilot drives: UTC with uncertainty for ' +
                              'every frame, device clock checks and sun/shadow geometry.')
  sub = p.add_subparsers(dest='cmd', required=True)

  def route_opts(sp, route_nargs='+'):
    sp.add_argument('route', nargs=route_nargs, metavar='ROUTE', help='route root, segment directories or log files')
    sp.add_argument('--prefer', choices=('rlog', 'qlog'), default='rlog')
    sp.add_argument('--allow-system-clock', action='store_true', help='accept the device wall clock (±10 s) when there is no GNSS time')

  sp = sub.add_parser('fit', help='fit monotonic time to GNSS UTC and check the device clocks')
  route_opts(sp)
  sp.add_argument('-o', '--output', required=True, help='timebase.json')
  sp.add_argument('--frames', help='write a per-frame UTC CSV')
  sp.add_argument('--camera', choices=('fcamera', 'ecamera', 'qcamera', 'dcamera'), default='fcamera')
  sp.set_defaults(func=cmd_fit)

  sp = sub.add_parser('when', help='UTC of a frame, bookmark or monotonic time')
  route_opts(sp)
  g = sp.add_mutually_exclusive_group(required=True)
  g.add_argument('--frame', type=_parse_frame, metavar='SEG:IDX')
  g.add_argument('--mono', type=float, metavar='SECONDS', help='logMonoTime in seconds')
  g.add_argument('--bookmark', type=int, metavar='N')
  sp.add_argument('--camera', choices=('fcamera', 'ecamera', 'qcamera', 'dcamera'), default='fcamera')
  sp.add_argument('--timebase', help='timebase.json from fit (otherwise fitted now)')
  sp.set_defaults(func=cmd_when)

  sp = sub.add_parser('sun', help='sun position and shadow direction for a place and time, or for a frame')
  route_opts(sp, route_nargs='*')
  sp.add_argument('--lat', type=float)
  sp.add_argument('--lon', type=float)
  sp.add_argument('--utc', help='ISO 8601 time (naive means UTC)')
  sp.add_argument('--utc-uncertainty', type=float, default=0.0, help='seconds, for the explicit form')
  sp.add_argument('--frame', type=_parse_frame, metavar='SEG:IDX')
  sp.add_argument('--camera', choices=('fcamera', 'ecamera', 'qcamera'), default='fcamera')
  sp.add_argument('--timebase', help='timebase.json from fit')
  sp.add_argument('--json', help='write all inputs, results and uncertainties')
  sp.set_defaults(func=cmd_sun)

  sp = sub.add_parser('shadow-solve', help='UTC windows when shadows point a given direction (works without logs)')
  sp.add_argument('--lat', type=float, required=True)
  sp.add_argument('--lon', type=float, required=True)
  sp.add_argument('--date', required=True, help='YYYY-MM-DD (UTC day)')
  sp.add_argument('--shadow-az', type=float, required=True, help='shadow azimuth, degrees clockwise from true north')
  sp.add_argument('--tol', type=float, default=3.0)
  sp.add_argument('--json')
  sp.set_defaults(func=cmd_shadow_solve)

  sp = sub.add_parser('exposure', help='camera exposure vs sun elevation per segment (heuristic)')
  route_opts(sp)
  sp.add_argument('--csv')
  sp.add_argument('--json', help='write the report')
  sp.add_argument('--night-el', type=float, default=-6.0)
  sp.add_argument('--day-el', type=float, default=10.0)
  sp.add_argument('--night-proxy', type=float, default=NIGHT_LIKE_PROXY, help='absolute night-like brightness proxy (rough, sensor-dependent)')
  sp.add_argument('--day-proxy', type=float, default=DAY_LIKE_PROXY, help='absolute day-like brightness proxy (rough, sensor-dependent)')
  sp.set_defaults(func=cmd_exposure)
  return p


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  try:
    return args.func(args)
  except (ValueError, FileNotFoundError) as e:
    print(f'error: {e}', file=sys.stderr)
    return 2


if __name__ == '__main__':
  sys.exit(main())
