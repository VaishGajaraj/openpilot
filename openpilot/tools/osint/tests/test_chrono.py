"""chrono.py on real recordings only (see conftest.py and common/realdata.py).

- comma2k19: a raw 2018 rlog (u-blox fixes without fix flags, ubloxRaw NAV-PVT, ubloxGnss RXM-RAWX, device clocks,
  legacy EncodeIdx) and its real fcamera.hevc, recorded in San Francisco on 2018-08-02 around 16:15 UTC.
- CI drives A and B: process-replay outputs of two real January 2021 drives (decoded u-blox fixes and RXM-RAWX, no
  clocks, no video). B starts while the receiver has no fix and never confirms its leap-second count.

Tamper and spoof tests change a copy of a real recording the way a forger or spoofer would. Sun and shadow results are
checked against published references: the NREL SPA worked example (Reda & Andreas 2004) and the Astronomical Almanac's
low-precision solar coordinates.
"""
import contextlib
import csv
import io
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from openpilot.tools.osint import chrono
from openpilot.tools.osint.common import logio, realdata, segments, solar, timebase

HAVE_FFPROBE = shutil.which('ffprobe') is not None or os.path.exists('/usr/bin/ffprobe')
needs_ffprobe = pytest.mark.skipif(not HAVE_FFPROBE, reason='ffprobe not installed')

C2K19_DONGLE = realdata.C2K19_ROUTE.split('|')[0]
C2K19_DIR = f'{realdata.C2K19_ROUTE}--{realdata.C2K19_SEGMENT}'
A_DIR, B_DIR = realdata.ci_segment_dir('A'), realdata.ci_segment_dir('B')
VIN_A = 'JTDKBRFU4H3043834'  # carParams.carVin of real drive A

# NREL SPA, Reda & Andreas (2004), "Solar Position Algorithm for Solar Radiation Applications", NREL/TP-560-34302,
# Table A5.1: 2003-10-17 12:30:30 local (UTC-7) at 39.742476 N, 105.1786 W, 1830.14 m -> topocentric zenith
# 50.11162 deg, azimuth 194.34024 deg. The SPA example uses 820 mbar and 11 C for refraction; chrono uses a standard
# atmosphere, which moves the elevation by under 0.005 deg here.
SPA_UTC = '2003-10-17T19:30:30Z'
SPA_LAT, SPA_LON = 39.742476, -105.1786
SPA_AZ, SPA_EL = 194.34024, 90 - 50.11162


def almanac_sun(utc_s: float, lat: float, lon: float, refract: bool = True) -> tuple[float, float]:
  """Sun azimuth and refracted elevation from the Astronomical Almanac's low-precision formulas for the Sun (section C,
  'Low precision formulas for the Sun', stated accuracy 0.01 deg in 1950-2050) and its GMST formula, with Saemundsson's
  refraction (Meeus, Astronomical Algorithms, eq. 16.4). Independent of common/solar.py (NOAA)."""
  jd = utc_s / 86400.0 + 2440587.5
  n = jd - 2451545.0
  L = (280.460 + 0.9856474 * n) % 360
  g = math.radians((357.528 + 0.9856003 * n) % 360)
  lam = math.radians(L + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
  eps = math.radians(23.439 - 0.0000004 * n)
  ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
  dec = math.asin(math.sin(eps) * math.sin(lam))
  gmst_h = (18.697374558 + 24.06570982441908 * n) % 24
  ha = math.radians(gmst_h * 15 + lon) - ra
  la = math.radians(lat)
  el = math.degrees(math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)))
  az = math.degrees(math.atan2(-math.sin(ha), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(ha))) % 360
  if not refract:
    return az, el
  return az, el + 1.02 / math.tan(math.radians(el + 10.3 / (el + 5.11))) / 60


# ---------------------------------------------------------------- helpers

def run(argv: list[str]) -> tuple[int, str, str]:
  out, err = io.StringIO(), io.StringIO()
  with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
    rc = chrono.main([str(a) for a in argv])
  return rc, out.getvalue(), err.getvalue()


def fit(root, out_dir, *extra) -> tuple[int, dict | None, str, str]:
  out = os.path.join(out_dir, 'timebase.json')
  if os.path.exists(out):
    os.unlink(out)
  rc, so, se = run(['fit', root, '-o', out, *extra])
  d = None
  if os.path.exists(out):
    with open(out) as f:
      d = json.load(f)
  return rc, d, so, se


def check(d: dict, check_id: str) -> dict:
  cs = [c for c in d['report']['checks'] if c['check_id'] == check_id]
  assert len(cs) == 1, (check_id, cs)
  return cs[0]


def statuses(d: dict, check_id: str) -> list[str]:
  return [c['status'] for c in d['report']['checks'] if c['check_id'] == check_id]


def read_csv(path) -> list[dict]:
  with open(path, newline='') as f:
    return list(csv.DictReader(f))


def edited_c2k19(root, edit, video: bool = False):
  """A copy of the real comma2k19 segment whose rlog events were changed by edit(events) and written back (zstd)."""
  realdata.comma2k19_route(root, video=video)
  p = root / C2K19_DIR / 'rlog.bz2'
  evs = realdata.load_events(p)
  edit(evs)
  p.unlink()
  realdata.write_events(root / C2K19_DIR / 'rlog.zst', evs)
  return root


def edited_ci(root, which: str, edit):
  evs = realdata.ci_events(which)
  edit(evs)
  realdata.write_events(root / realdata.ci_segment_dir(which) / 'rlog.zst', evs)
  return root


def shift_gps_utc(after_s: float, delta_ms: int, n: int | None = None):
  """Edit: add delta_ms to the decoded GPS UTC (gpsLocationExternal and gpsLocation) from after_s seconds after the first
  u-blox fix on (the first n u-blox fixes only, if n is given). The raw receiver messages are left alone."""
  def edit(evs):
    t0 = min(e.logMonoTime for e in evs if e.which() == 'gpsLocationExternal')
    k = 0
    for e, g in realdata.gps_events(evs):
      if e.logMonoTime - t0 < after_s * 1e9 or (n is not None and k >= n):
        continue
      g.unixTimestampMillis = g.unixTimestampMillis + delta_ms
      k += e.which() == 'gpsLocationExternal'
  return edit


# ---------------------------------------------------------------- shared real-data runs

@pytest.fixture(scope='module')
def c2k19_fit(_c2k19_master, tmp_path_factory):
  out = tmp_path_factory.mktemp('c2k19_fit')
  frames_csv = out / 'frames.csv'
  rc, d, so, se = fit(_c2k19_master, out, '--frames', frames_csv)
  return {'rc': rc, 'd': d, 'stdout': so, 'stderr': se, 'frames': read_csv(frames_csv), 'frames_raw': frames_csv.read_bytes(),
          'tb_path': out / 'timebase.json', 'root': _c2k19_master}


@pytest.fixture(scope='module')
def ci_fits(_ci_masters, tmp_path_factory):
  res = {}
  for which in 'AB':
    out = tmp_path_factory.mktemp(f'ci{which}_fit')
    rc, d, so, se = fit(_ci_masters[which], out, '--frames', out / 'frames.csv')
    res[which] = {'rc': rc, 'd': d, 'stdout': so, 'stderr': se, 'frames': read_csv(out / 'frames.csv'), 'root': _ci_masters[which],
                  'tb_path': out / 'timebase.json'}
  return res


@pytest.fixture(scope='module')
def c2k19_drive(_c2k19_master):
  return logio.load_drive(segments.resolve_inputs([str(_c2k19_master)]))


# ---------------------------------------------------------------- fit: unedited real recordings

class TestFitC2k19:
  def test_timebase_from_ublox(self, c2k19_fit):
    d = c2k19_fit['d']
    assert c2k19_fit['rc'] == 0
    tb = d['timebase']
    assert tb['source'] == 'gnss-ublox' and tb['uncertainty_s'] == pytest.approx(0.2) and tb['flags'] == []
    # all 579 u-blox fixes (10 Hz over 60 s) in one piece, not the 30 Android fixes; residual MAD 5 ms
    assert len(tb['pieces']) == 1 and tb['pieces'][0]['n_pairs'] == 579
    assert tb['pieces'][0]['mad_s'] < 0.01
    assert d['report']['extra']['gps_service'] == 'gpsLocationExternal'
    # comma2k19 names this route 2018-08-02--08-34-47 (local time); segment 40 starts 40 min later, 16:14:48 UTC = 09:14 PDT
    seg = d['segments']
    assert [s['seg_num'] for s in seg] == [40]
    assert seg[0]['utc_start'].startswith('2018-08-02T16:14:48') and seg[0]['utc_end'].startswith('2018-08-02T16:15:48')

  def test_drift_and_its_uncertainty(self, c2k19_fit):
    s = check(c2k19_fit['d'], 'SLOPE')
    # 60 s of 10 Hz fixes with 5 ms MAD: the drift (-5 ppm) is well inside its own ~19 ppm sigma
    assert s['status'] == 'PASS'
    assert abs(s['evidence']['drift_ppm']) < 20 and 10 < s['evidence']['drift_sigma_ppm'] < 30

  def test_device_clock_vs_gnss(self, c2k19_fit):
    d = c2k19_fit['d']
    c = check(d, 'CLOCK_AGREEMENT')
    assert c['status'] == 'PASS' and 'not independent' in c['caveat']
    cmp = d['clock_comparison']
    # the 2018 wall clock ran 0.657 s behind GNSS, steadily: 60 samples, no step
    assert cmp['n'] == 60 and cmp['steps'] == [] and cmp['invalid_count'] == 0
    assert cmp['median_delta_s'] == pytest.approx(-0.657, abs=0.01)
    assert np.ptp([x[1] for x in cmp['deltas']]) < 0.05
    assert 'system clock agreed within 0.7 s' in c2k19_fit['stdout']

  def test_legacy_log_has_no_initdata(self, c2k19_fit):
    c = check(c2k19_fit['d'], 'INITDATA_WALLTIME')
    assert c['status'] == 'SKIP' and '2018' in c['summary']
    assert c2k19_fit['d']['initdata_delta_s'] is None

  def test_receiver_time_messages(self, c2k19_fit):
    d = c2k19_fit['d']
    nav = d['nav_pvt']
    # every NAV-PVT epoch: valid date/time, fully resolved, confirmed, 3D fix with gnssFixOK
    assert nav['n_epochs'] == 580 and nav['n_valid'] == 580 and nav['n_confirmed_date_time'] == 580
    assert nav['n_gnss_fix_ok'] == 580 and nav['fix_types'] == {'3': 580} and nav['bad_checksums'] == 0
    assert check(d, 'GNSS_TIME_VALIDITY')['status'] == 'PASS'
    lp = check(d, 'GNSS_LEAP_SECONDS')
    assert lp['status'] == 'PASS' and lp['evidence']['receiver_leap_s'] == {'18': 1180} and lp['evidence']['published_leap_s'] == 18
    rt = check(d, 'GNSS_RAW_TIME')
    assert rt['status'] == 'PASS'
    # NAV-PVT (logged just before ubloxd decodes it) within ±40 ms of the fit; RXM-RAWX measurement epochs +52..+82 ms
    pv, rx = d['receiver_time']['nav-pvt'], d['receiver_time']['rawx']
    assert pv['n_compared'] == 580 and abs(pv['median_residual_s']) < 0.02 and pv['max_abs_residual_s'] < 0.04
    assert rx['n_epochs'] == 600 and rx['n_confirmed'] == 600 and 0.05 < rx['median_residual_s'] < 0.1
    assert rx['max_abs_residual_s'] < chrono.RAW_TIME_TOL_S / 5

  def test_fix_basis_corroborated_by_nav_pvt(self, c2k19_fit):
    c = check(c2k19_fit['d'], 'GNSS_FIX_BASIS')
    assert c['status'] == 'INFO'
    assert c['evidence']['n_judged_fix'] == 579 and c['evidence']['nav_pvt_fix_ok'] == 580

  def test_frames_csv(self, c2k19_fit):
    rows = c2k19_fit['frames']
    # the real fcamera.hevc has 1200 frames; legacy EncodeIdx frames take the camera state's end-of-frame time
    assert len(rows) == 1200 and [int(r['frame_idx']) for r in rows] == list(range(1200))
    assert {r['time_basis'] for r in rows} == {'camera_eof'} and {r['keyframe'] for r in rows} == {''}
    assert {r['uncertainty_s'] for r in rows} == {'0.250'}
    utc = np.array([float(r['utc_s']) for r in rows])
    dt = np.diff(utc)
    assert np.median(dt) == pytest.approx(0.05, abs=0.001) and dt.min() > 0.03 and dt.max() < 0.07
    assert rows[0]['utc_iso'].startswith('2018-08-02T16:14:48.2') and rows[600]['utc_iso'] == '2018-08-02T16:15:18.200Z'
    assert max(float(r['extrapolated_s']) for r in rows) < 0.2  # the GNSS fit covers the whole video
    assert 'wrote 1200 frame rows' in c2k19_fit['stdout']

  def test_frames_csv_with_dropped_encode_rows(self, c2k19_fit, tmp_path):
    # road-camera EncodeIdx rows of 7 frames removed from the real log: those frames are missing, every other frame keeps
    # the time of its own camera state (times never come from frame index * 1/20 s)
    gone = {3, 4, 50, 51, 52, 600, 1199}

    def edit(evs):
      evs[:] = realdata.drop_events(evs, lambda e: e.which() == 'narrowRoadEncodeIdx' and
                                    str(e.narrowRoadEncodeIdx.type) == 'fullHEVC' and e.narrowRoadEncodeIdx.segmentId in gone)
    root = edited_c2k19(tmp_path / 'r', edit)
    out = tmp_path / 'frames.csv'
    rc, _, _, _ = fit(root, tmp_path, '--frames', out)
    rows = read_csv(out)
    assert rc == 0 and len(rows) == 1200 - len(gone)
    idx = [int(r['frame_idx']) for r in rows]
    assert not gone & set(idx) and idx == sorted(set(range(1200)) - gone)
    orig = {r['frame_idx']: r for r in c2k19_fit['frames']}
    for r in rows:
      assert r['utc_s'] == orig[r['frame_idx']]['utc_s'] and r['frame_id'] == orig[r['frame_idx']]['frame_id']

  def test_outputs_carry_no_device_identifier(self, c2k19_fit):
    # the dongle id is in the folder name only; the frames CSV goes through the identifier guard
    assert C2K19_DONGLE.encode() not in c2k19_fit['frames_raw']


class TestFitCiDrives:
  def test_drive_a(self, ci_fits):
    a = ci_fits['A']
    d = a['d']
    assert a['rc'] == 0
    tb = d['timebase']
    assert tb['source'] == 'gnss-ublox' and tb['pieces'][0]['n_pairs'] == 598 and tb['pieces'][0]['mad_s'] < 0.002
    # drift -21.5 ppm, determined to ~2 ppm: a real crystal offset, far under the 200 ppm alarm
    s = check(d, 'SLOPE')
    assert s['status'] == 'PASS' and -25 < s['evidence']['drift_ppm'] < -18 and s['evidence']['drift_sigma_ppm'] < 3
    assert d['segments'][0]['utc_start'].startswith('2021-01-05T01:26:2')
    c = check(d, 'CLOCK_AGREEMENT')
    assert c['status'] == 'SKIP' and 'no clocks service' in c['summary']
    assert check(d, 'GNSS_TIME_VALIDITY')['status'] == 'PASS'  # 602 of 602 RXM-RAWX epochs leapSecValid
    assert check(d, 'GNSS_LEAP_SECONDS')['status'] == 'PASS'
    rx = d['receiver_time']['rawx']
    assert rx['n_confirmed'] == rx['n_epochs'] == 602 and 0.06 < rx['median_residual_s'] < 0.08
    assert 'GNSS_FIX_BASIS' not in [c['check_id'] for c in d['report']['checks']]  # the 2021 receiver logs its flag

  def test_drive_b_cold_start(self, ci_fits):
    b = ci_fits['B']
    d = b['d']
    assert b['rc'] == 0
    tb = d['timebase']
    # only the 157 fixes the receiver flagged are used, over 22 s
    assert tb['pieces'][0]['n_pairs'] == 157 and tb['pieces'][0]['mono_end_s'] - tb['pieces'][0]['mono_start_s'] < 25
    # -132 ppm over 22 s is within 3 sigma (~53 ppm) of zero drift beyond the 200 ppm limit: no false alarm
    s = check(d, 'SLOPE')
    assert s['status'] == 'PASS' and s['evidence']['drift_ppm'] < -100 and 40 < s['evidence']['drift_sigma_ppm'] < 70
    # the receiver never confirmed its leap-second count on this drive, but the count it assumed is the IERS value
    v = check(d, 'GNSS_TIME_VALIDITY')
    assert v['status'] == 'INFO' and v['evidence']['n_confirmed'] == 0 and v['evidence']['n_epochs'] == 600
    assert check(d, 'GNSS_LEAP_SECONDS')['evidence']['receiver_leap_s'] == {'18': 600}
    assert 'GNSS_TIME_UNCONFIRMED' not in tb['flags']
    # raw epochs within 2 s of the fit are compared (the receiver kept time before its position fix)
    rx = d['receiver_time']['rawx']
    assert 200 < rx['n_compared'] < 300 and abs(rx['median_residual_s']) < 0.05 and rx['first_utc'].startswith('2021-01-02T03:09:26')

  def test_no_video_index(self, ci_fits):
    for which in 'AB':
      assert ci_fits[which]['frames'] == []
      assert 'no fcamera EncodeIdx' in ci_fits[which]['stderr']


# ---------------------------------------------------------------- fit: copies edited as a forger or spoofer would

class TestTamper:
  def test_decoded_gps_time_moved_by_an_hour(self, tmp_path):
    # a forger moves the decoded GPS time (both GPS services) but leaves the raw receiver messages
    root = edited_c2k19(tmp_path / 'r', shift_gps_utc(0, 3_600_000))
    rc, d, _, _ = fit(root, tmp_path)
    assert rc == 2
    rt = check(d, 'GNSS_RAW_TIME')
    assert rt['status'] == 'FAIL' and rt['evidence']['nav-pvt']['median_residual_s'] == pytest.approx(-3600, abs=0.05)
    assert check(d, 'GNSS_TIME_JUMP')['status'] == 'PASS'  # the edit is self-consistent ...
    assert check(d, 'CLOCK_AGREEMENT')['status'] == 'WARN'  # ... but the wall clock and the receiver disagree with it

  def test_rawx_catches_edit_on_ci_drive(self, tmp_path):
    # drive A has no ubloxRaw: the RXM-RAWX epochs alone reveal a 2 s edit of the decoded time
    root = edited_ci(tmp_path / 'r', 'A', shift_gps_utc(0, 2000))
    rc, d, _, _ = fit(root, tmp_path)
    rt = check(d, 'GNSS_RAW_TIME')
    assert rc == 2 and rt['status'] == 'FAIL' and rt['evidence']['rawx']['median_residual_s'] == pytest.approx(-2.0 + 0.071, abs=0.02)

  def test_forward_time_step_mid_drive(self, tmp_path):
    # the decoded GNSS time is edited forward by 5 s half-way through: a break that a suspend could also explain, but the
    # device wall clock did not move and the raw receiver time disagrees. (An RF spoofer would move the raw receiver time
    # too; GNSS_RAW_TIME only catches edits of the decoded fixes.)
    root = edited_c2k19(tmp_path / 'r', shift_gps_utc(30, 5000))
    rc, d, _, _ = fit(root, tmp_path)
    assert rc == 2
    b = check(d, 'TIMEBASE_BREAK')
    assert b['status'] == 'WARN' and '(step +5.0' in b['summary']
    assert len(d['timebase']['pieces']) == 2
    assert any('mirrors the TIMEBASE_BREAK' in c['summary'] for c in d['report']['checks'] if c['check_id'] == 'CLOCK_AGREEMENT')
    # each piece fits its own side, so no jump within a piece; only the raw receiver time shows which side is wrong
    assert check(d, 'GNSS_TIME_JUMP')['status'] == 'PASS'
    assert check(d, 'GNSS_RAW_TIME')['status'] == 'FAIL'

  def test_backward_time_step_cannot_be_a_suspend(self, tmp_path):
    root = edited_c2k19(tmp_path / 'r', shift_gps_utc(30, -5000))
    rc, d, _, _ = fit(root, tmp_path)
    j = check(d, 'GNSS_TIME_JUMP')
    assert rc == 2 and j['status'] == 'FAIL' and 'backward' in j['summary']
    assert j['evidence']['backward_breaks'][0]['jump_s'] == pytest.approx(-5.0, abs=0.05)

  def test_edited_tail_too_short_for_the_median(self, tmp_path):
    # only the last 2 s of decoded fixes moved by +5 s: 20 of 580 NAV-PVT epochs (3%) disagree, so neither the median nor the
    # 95th percentile shows it; the count of epochs past the tolerance does
    def edit(evs):
      t1 = max(e.logMonoTime for e in evs if e.which() == 'gpsLocationExternal')
      for e, g in realdata.gps_events(evs):
        if t1 - e.logMonoTime < 2e9:
          g.unixTimestampMillis = g.unixTimestampMillis + 5000
    rc, d, _, _ = fit(edited_c2k19(tmp_path / 'r', edit), tmp_path)
    rt = check(d, 'GNSS_RAW_TIME')
    pv = rt['evidence']['nav-pvt']
    assert rc == 2 and rt['status'] == 'FAIL' and abs(pv['median_residual_s']) < 0.05 and pv['p95_abs_residual_s'] < chrono.RAW_TIME_TOL_S
    assert 15 <= pv['n_over_tol'] <= 25

  def test_glitch_not_masked_by_unrelated_break(self, tmp_path):
    # a 2-fix +5 s glitch at 10 s and an unrelated persistent +3 s step at 35 s: the glitch still FAILs GNSS_TIME_JUMP
    def edit(evs):
      shift_gps_utc(10, 5000, n=2)(evs)
      shift_gps_utc(35, 3000)(evs)
    rc, d, _, _ = fit(edited_c2k19(tmp_path / 'r', edit), tmp_path)
    assert 'TIMEBASE_BREAK' in d['timebase']['flags'] and len(d['timebase']['pieces']) == 2
    j = check(d, 'GNSS_TIME_JUMP')
    assert rc == 2 and j['status'] == 'FAIL' and j['evidence']['n_jumps'] == 2 and '+5.00 s' in j['summary']

  def test_short_time_glitch(self, tmp_path):
    # two decoded fixes 3 s off (too short for a break): a jump in continuous monotonic time
    root = edited_c2k19(tmp_path / 'r', shift_gps_utc(30, 3000, n=2))
    rc, d, _, _ = fit(root, tmp_path)
    j = check(d, 'GNSS_TIME_JUMP')
    assert rc == 2 and j['status'] == 'FAIL' and j['evidence']['n_jumps'] == 2
    assert d['timebase']['pieces'][0]['n_pairs'] == 577  # the two edited fixes are rejected as outliers
    assert check(d, 'GNSS_RAW_TIME')['status'] == 'PASS'

  def test_implausible_receiver_time_ignored(self, tmp_path):
    # the first 20 GPS events report the GPS epoch (1980), as a receiver without resolved time does
    def edit(evs):
      for _, g in list(realdata.gps_events(evs))[:20]:
        g.unixTimestampMillis = chrono.GPS_EPOCH_UNIX * 1000
    rc, d, _, _ = fit(edited_c2k19(tmp_path / 'r', edit), tmp_path)
    c = check(d, 'GNSS_TIME_IMPLAUSIBLE')
    # 19 of the 20 were u-blox fixes (the timing stream), 1 an Android fix
    assert rc == 1 and c['status'] == 'WARN' and c['evidence']['n_dropped'] == 19
    assert d['timebase']['pieces'][0]['n_pairs'] == 579 - 19
    assert check(d, 'GNSS_TIME_JUMP')['status'] == 'PASS' and check(d, 'GNSS_RAW_TIME')['status'] == 'PASS'

  def test_wall_clock_set_during_drive(self, tmp_path):
    def edit(evs):
      cl = [e for e in evs if e.which() == 'clocks']
      for e in cl:
        if e.logMonoTime - cl[0].logMonoTime >= 40e9:
          e.clocks.wallTimeNanos = e.clocks.wallTimeNanos + 30_000_000_000
    rc, d, so, _ = fit(edited_c2k19(tmp_path / 'r', edit), tmp_path)
    c = check(d, 'CLOCK_AGREEMENT')
    assert rc == 1 and c['status'] == 'WARN' and 'SYSTEM_CLOCK_STEP' in c['summary'] and '+30.0 s' in c['summary']
    assert 'system clock stepped during the drive' in so
    assert check(d, 'GNSS_RAW_TIME')['status'] == 'PASS'  # GNSS itself is untouched

  def test_wall_clock_wrong_for_a_while_then_corrected(self, tmp_path):
    # wall clock +30 s from 20 s to 40 s into the segment, then set back: the step back looks like an NTP correction,
    # but the step away from GNSS time while it was right is still a WARN
    def edit(evs):
      cl = [e for e in evs if e.which() == 'clocks']
      for e in cl:
        if 20e9 <= e.logMonoTime - cl[0].logMonoTime < 40e9:
          e.clocks.wallTimeNanos = e.clocks.wallTimeNanos + 30_000_000_000
    rc, d, _, _ = fit(edited_c2k19(tmp_path / 'r', edit), tmp_path)
    cs = [c for c in d['report']['checks'] if c['check_id'] == 'CLOCK_AGREEMENT']
    assert rc == 1 and sorted(c['status'] for c in cs) == ['INFO', 'WARN']
    assert any('SYSTEM_CLOCK_STEP' in c['summary'] and '(+30.0 s)' in c['summary'] for c in cs)

  def test_invalid_clock_samples_counted(self, tmp_path):
    # 10 of the 60 real clocks samples marked invalid: counted and excluded, the rest still agree
    def edit(evs):
      cl = [e for e in evs if e.which() == 'clocks']
      for e in cl:
        if 20e9 <= e.logMonoTime - cl[0].logMonoTime < 30e9:
          e.valid = False
    rc, d, _, _ = fit(edited_c2k19(tmp_path / 'r', edit), tmp_path)
    c = check(d, 'CLOCK_AGREEMENT')
    assert d['clock_comparison']['invalid_count'] == 10 and d['clock_comparison']['n'] == 60
    assert c['status'] == 'PASS' and '10 clocks samples marked invalid' in c['summary'] and rc == 0

  def test_clock_corrected_after_boot_is_info(self, tmp_path):
    # wall clock 100 s wrong for the first 10 s, then set (as timed/NTP does after boot): judged on the corrected samples
    def edit(evs):
      cl = [e for e in evs if e.which() == 'clocks']
      for e in cl:
        if e.logMonoTime - cl[0].logMonoTime < 10e9:
          e.clocks.wallTimeNanos = e.clocks.wallTimeNanos - 100_000_000_000
    rc, d, so, _ = fit(edited_c2k19(tmp_path / 'r', edit), tmp_path)
    assert rc == 0 and statuses(d, 'CLOCK_AGREEMENT') == ['INFO', 'PASS']
    assert 'system clock agreed within 0.7 s' in so

  def test_decoded_gps_removed(self, tmp_path):
    root = edited_c2k19(tmp_path / 'r', lambda evs: evs.__setitem__(
      slice(None), realdata.drop_events(evs, lambda e: e.which() in ('gpsLocationExternal', 'gpsLocation'))))
    rc, d, _, se = fit(root, tmp_path)
    assert rc == chrono.EXIT_NO_TIME and d is None and 'refusing to fall back' in se
    rc, d, _, _ = fit(root, tmp_path, '--allow-system-clock')
    assert rc == 1 and d['timebase']['source'] == 'system-clock' and d['timebase']['uncertainty_s'] == 10.0
    assert check(d, 'SYSTEM_CLOCK_ONLY')['status'] == 'WARN'
    # the receiver's raw messages remain and expose both the removal and the wall clock's real 0.66 s lag
    rt = check(d, 'GNSS_RAW_TIME')
    assert rt['status'] == 'WARN' and 'wall clock differs from the receiver UTC by -0.66 s' in rt['summary']
    # the wall clock is the timebase here, so comparing it with itself proves nothing
    assert check(d, 'CLOCK_AGREEMENT')['status'] == 'SKIP'

  def test_decoded_gps_removed_and_wall_clock_set(self, tmp_path):
    # the forger also sets the wall clock 1 h ahead: the receiver's raw time contradicts the system-clock timebase
    def edit(evs):
      evs[:] = realdata.drop_events(evs, lambda e: e.which() in ('gpsLocationExternal', 'gpsLocation'))
      for e in evs:
        if e.which() == 'clocks':
          e.clocks.wallTimeNanos = e.clocks.wallTimeNanos + 3_600_000_000_000
    rc, d, _, _ = fit(edited_c2k19(tmp_path / 'r', edit), tmp_path, '--allow-system-clock')
    rt = check(d, 'GNSS_RAW_TIME')
    # +3600 s set, minus the real clock's 0.66 s lag
    assert rc == 2 and rt['status'] == 'FAIL' and 'by +3599.34 s' in rt['summary']

  def test_no_fix_refuses(self, tmp_path, ci_route_b):
    # drive B cut before its receiver's first fix: GPS messages exist but none is a fix, and there are no clocks
    p = ci_route_b / B_DIR / 'rlog.zst'
    evs = realdata.load_events(p)
    first = next(e.logMonoTime for e in evs if e.which() == 'gpsLocationExternal' and e.gpsLocationExternal.hasFix)
    realdata.write_events(p, realdata.drop_events(evs, lambda e: e.logMonoTime >= first))
    for extra in ((), ('--allow-system-clock',)):
      rc, d, _, se = fit(ci_route_b, tmp_path, *extra)
      assert rc == chrono.EXIT_NO_TIME and d is None and 'no usable GNSS time' in se

  def test_leap_second_mismatch(self, tmp_path):
    # receiver messages claiming GPS-UTC 17 s (the pre-2017 value) without confirmation, as a stale or spoofed receiver
    def edit(evs):
      for e in evs:
        if e.which() == 'ubloxGnss' and e.ubloxGnss.which() == 'measurementReport':
          e.ubloxGnss.measurementReport.leapSeconds = 17
          e.ubloxGnss.measurementReport.receiverStatus.leapSecValid = False
    rc, d, _, _ = fit(edited_ci(tmp_path / 'r', 'A', edit), tmp_path)
    lp = check(d, 'GNSS_LEAP_SECONDS')
    assert lp['status'] == 'WARN' and lp['evidence']['receiver_leap_s'] == {'17': 602} and lp['evidence']['published_leap_s'] == 18
    assert check(d, 'GNSS_TIME_VALIDITY')['status'] == 'WARN' and 'GNSS_TIME_UNCONFIRMED' in d['timebase']['flags']
    # its UTC is then a whole second off the decoded fixes
    assert check(d, 'GNSS_RAW_TIME')['evidence']['rawx']['median_residual_s'] == pytest.approx(1.071, abs=0.02)
    assert rc == 2

  def test_truncated_log(self, tmp_path, c2k19_route):
    realdata.truncate_file(c2k19_route / C2K19_DIR / 'rlog.bz2', 0.5)
    rc, d, _, _ = fit(c2k19_route, tmp_path)
    assert rc == 1 and check(d, 'LOG_TRUNCATED')['status'] == 'WARN'
    assert d['report']['inputs'][0]['truncated'] is True
    # the readable first half still fits on its own fixes and raw epochs, which agree
    assert 250 < d['timebase']['pieces'][0]['n_pairs'] < 300 and check(d, 'GNSS_RAW_TIME')['status'] == 'PASS'


# ---------------------------------------------------------------- receiver message parsing on real bytes

@pytest.fixture(scope='module')
def c2k19_ubx(real_files):
  rr = logio.read_log(str(real_files('c2k19/rlog')))
  return [(mono, bytes(inner)) for mono, w, inner in logio.iter_timed(rr.events) if w == 'ubloxRaw']


class TestUbx:
  def test_framer_on_real_stream(self, c2k19_ubx):
    fr = chrono.UbxFramer()
    ids = {}
    for _, b in c2k19_ubx:
      for cls, mid, _ in fr.feed(b):
        ids[(cls, mid)] = ids.get((cls, mid), 0) + 1
    # NAV-PVT, RXM-RAWX and RXM-SFRBX as the 2018 ubloxd configured them, no corruption
    assert ids == {(0x01, 0x07): 580, (0x02, 0x15): 600, (0x02, 0x13): 175}
    assert fr.bad_checksum == 0 and fr.skipped_bytes == 0

  def test_framer_independent_of_chunking(self, c2k19_ubx):
    stream = b''.join(b for _, b in c2k19_ubx[:200])
    whole = chrono.UbxFramer().feed(stream)
    fr = chrono.UbxFramer()
    pieces = []
    for i in range(0, len(stream), 7):
      pieces += fr.feed(stream[i:i + 7])
    assert pieces == whole and len(whole) > 150

  def test_corrupted_byte_skips_one_message(self, c2k19_ubx):
    stream = bytearray(b''.join(b for _, b in c2k19_ubx[:200]))
    whole = chrono.UbxFramer().feed(bytes(stream))
    i = stream.find(chrono.UBX_SYNC + bytes(chrono.NAV_PVT))
    stream[i + 30] ^= 0xFF  # inside the first NAV-PVT payload
    fr = chrono.UbxFramer()
    got = fr.feed(bytes(stream))
    assert fr.bad_checksum >= 1 and len(got) == len(whole) - 1

  def test_nav_pvt_decode(self, c2k19_ubx):
    fr = chrono.UbxFramer()
    pvt = next(p for _, b in c2k19_ubx for c, m, p in fr.feed(b) if (c, m) == chrono.NAV_PVT)
    ep = chrono.decode_nav_pvt(pvt)
    assert ep.utc == '2018-08-02T16:14:48Z' and ep.valid & 0x07 == 0x07 and ep.fix_type == 3 and ep.flags & 1
    assert ep.itow_ms == 404106300 and ep.utc_s == pytest.approx(1533226488.2996, abs=1e-4)
    # GPS time of week 404106.3 s = Thursday 16:15:06.3 GPS = 16:14:48.3 UTC + 18 s
    assert chrono._nav_pvt_leap(ep) == 18
    assert chrono.decode_nav_pvt(pvt[:20]) is None

  def test_published_leap_seconds(self):
    # IERS Bulletin C: GPS-UTC became 17 s on 2015-07-01 and 18 s on 2017-01-01 (leap second at 2016-12-31T23:59:60)
    def p(s):
      return chrono.published_leap_s(timebase.parse_iso_utc(s))
    assert p('2016-12-31T23:59:59Z') == 17 and p('2017-01-01T00:00:00Z') == 18 and p('2015-06-30T12:00:00Z') == 16
    assert p('2021-01-05T01:26:25Z') == 18 and p('2008-06-01T00:00:00Z') is None and p('2027-01-01T00:00:00Z') is None


# ---------------------------------------------------------------- when

class TestWhen:
  def test_frame_matches_frames_csv(self, c2k19_fit):
    rc, so, se = run(['when', c2k19_fit['root'], '--frame', '40:600'])
    assert rc == 0 and so.strip() == '2018-08-02T16:15:18.200Z ± 0.25 s (gnss-ublox, 579 pairs)'
    assert 'frameId 48594' in se and 'camera_eof' in se
    row = c2k19_fit['frames'][600]
    assert so.startswith(row['utc_iso'])

  def test_saved_timebase_gives_the_same_answer(self, c2k19_fit):
    rc, so, _ = run(['when', c2k19_fit['root'], '--frame', '40:600', '--timebase', c2k19_fit['tb_path']])
    assert rc == 0 and so.startswith('2018-08-02T16:15:18.200Z')

  def test_mono(self, c2k19_fit):
    row = c2k19_fit['frames'][0]
    rc, so, _ = run(['when', c2k19_fit['root'], '--mono', row['mono_sof_s']])
    assert rc == 0 and so.startswith(row['utc_iso']) and '± 0.20 s' in so

  def test_cabin_camera_on_legacy_log(self, c2k19_fit):
    # 2018 logs index the driver camera in the same EncodeIdx service (frontDEPRECATED, 627 frames, no camera state)
    rc, so, se = run(['when', c2k19_fit['root'], '--frame', '40:10', '--camera', 'dcamera'])
    assert rc == 0 and so.startswith('2018-08-02T16:14:49.') and '± 0.31 s' in so and 'time from log' in se

  def test_extrapolation_noted(self, ci_fits):
    # drive B's first GPS message comes ~44 s before the receiver's first flagged fix: its time is extrapolated
    first = min(e.logMonoTime for e in realdata.ci_events('B', ('ubloxd',)) if e.which() == 'gpsLocationExternal') / 1e9
    p0 = ci_fits['B']['d']['timebase']['pieces'][0]['mono_start_s']
    assert 30 < p0 - first < 60
    rc, so, se = run(['when', ci_fits['B']['root'], '--mono', f'{first:.3f}'])
    assert rc == 0 and so.startswith('2021-01-02T03:09:')
    assert f'extrapolated {p0 - first:.1f} s' in se

  @pytest.mark.parametrize('args, msg', [
    (['--frame', '40:5000'], 'not found'),
    (['--frame', '39:0'], 'not found'),
    (['--bookmark', '0'], '0 bookmarks in route'),
    (['--mono', '1000'], 'outside the timebase'),
  ])
  def test_not_found(self, c2k19_fit, args, msg):
    rc, _, se = run(['when', c2k19_fit['root'], *args])
    assert rc == 2 and msg in se

  def test_foreign_timebase_warns(self, c2k19_fit, ci_fits):
    # drive A's timebase applied to the 2018 segment: warned, and the frame is outside it
    rc, _, se = run(['when', c2k19_fit['root'], '--frame', '40:600', '--timebase', ci_fits['A']['tb_path']])
    assert 'fitted on different log files' in se and rc == 2

  def test_bad_timebase_file(self, c2k19_fit, tmp_path):
    p = tmp_path / 'tb.json'
    p.write_text(json.dumps({'report': {}}))
    rc, _, se = run(['when', c2k19_fit['root'], '--frame', '40:1', '--timebase', p])
    assert rc == 2 and 'not a chrono timebase.json' in se
    p.write_text('not json')
    assert run(['when', c2k19_fit['root'], '--frame', '40:1', '--timebase', p])[0] == 2


# ---------------------------------------------------------------- sun

class TestSun:
  def test_nrel_spa_reference(self, tmp_path):
    out = tmp_path / 'sun.json'
    rc, so, _ = run(['sun', '--lat', SPA_LAT, '--lon', SPA_LON, '--utc', SPA_UTC, '--json', out])
    d = json.loads(out.read_text())
    assert rc == 0 and d['sun_az_deg'] == pytest.approx(SPA_AZ, abs=0.01) and d['sun_el_deg'] == pytest.approx(SPA_EL, abs=0.01)
    assert d['shadow_az_deg'] == pytest.approx(SPA_AZ - 180, abs=0.01) and d['day_phase'] == 'day'
    assert 'sun azimuth 194.34' in so

  @needs_ffprobe
  def test_real_frame(self, c2k19_fit, tmp_path, c2k19_drive):
    out = tmp_path / 'sun.json'
    rc, so, _ = run(['sun', c2k19_fit['root'], '--frame', '40:600', '--json', out])
    d = json.loads(out.read_text())
    assert rc == 0
    # the frame's UTC and the interpolated real u-blox position (accuracy 0.29 m)
    assert d['utc'] == '2018-08-02T16:15:18.200Z' and d['time_uncertainty_s'] == pytest.approx(0.25)
    assert d['frame']['time_basis'] == 'camera_eof'
    near = min(c2k19_drive.gps, key=lambda f: abs(f.mono_s - d['frame']['mono_sof_s']))
    assert abs(d['lat'] - near.lat) < 2e-5 and abs(d['lon'] - near.lon) < 2e-5 and d['position_h_acc_m'] < 1
    # sun geometry against the Astronomical Almanac low-precision formulas (0.01 deg)
    az, el = almanac_sun(d['utc_s'], d['lat'], d['lon'])
    assert d['sun_az_deg'] == pytest.approx(az, abs=0.02) and d['sun_el_deg'] == pytest.approx(el, abs=0.02)
    assert 93 < d['sun_az_deg'] < 94 and 34 < d['sun_el_deg'] < 34.2  # 09:15 PDT, morning sun in the east
    # heading north (course 2 deg), so the sun is ~91 deg right of the 65 deg-wide EON camera: out of view, shadows left
    cam = d['camera']
    assert cam['model']['width'] == 1164 and cam['model']['hfov_deg'] == pytest.approx(65.2, abs=0.1) and not cam['calibrated']
    assert d['in_view'] is False and d['shadow_side'] == 'left' and abs(d['rel_az_deg'] - 91.4) < 1
    assert 'overcast' in d['shadow_note'] and 'not in view' in so

  def test_real_frame_without_video(self, c2k19_route, tmp_path):
    # without the video file nothing identifies the 2018 camera: in-view is unknown rather than guessed
    (c2k19_route / C2K19_DIR / 'fcamera.hevc').unlink()
    out = tmp_path / 'sun.json'
    rc, so, _ = run(['sun', c2k19_route, '--frame', '40:600', '--json', out])
    d = json.loads(out.read_text())
    assert rc == 0 and d['in_view'] is None and d['camera']['model'] is None and 'no camera intrinsics' in d['camera']['model_error']
    assert 'in view unknown' in so

  def test_below_horizon(self, c2k19_fit, tmp_path):
    # the real frame's position 10 h 15 min earlier (23:00 PDT the evening before): geometric elevation matches the
    # Astronomical Almanac formulas; no shadow claim
    real = tmp_path / 'real.json'
    run(['sun', c2k19_fit['root'], '--frame', '40:600', '--json', real])
    r = json.loads(real.read_text())
    out = tmp_path / 'night.json'
    rc, so, _ = run(['sun', '--lat', r['lat'], '--lon', r['lon'], '--utc', '2018-08-02T06:00:00Z', '--json', out])
    d = json.loads(out.read_text())
    _, el = almanac_sun(timebase.parse_iso_utc('2018-08-02T06:00:00Z'), r['lat'], r['lon'], refract=False)
    assert el < -10 and d['sun_el_deg'] == pytest.approx(el, abs=0.05)
    assert rc == 0 and d['day_phase'] == 'night' and d['shadow_length_ratio'] is None and 'no usable direct-sun shadows' in so

  @pytest.mark.parametrize('argv', [
    ['sun'],
    ['sun', '--lat', '91', '--lon', '0', '--utc', '2020-01-01T00:00:00Z'],
    ['sun', '--lat', '0', '--lon', '0', '--utc', '2020-01-01T00:00:00Z', '--utc-uncertainty', 'nan'],
    ['sun', '--lat', '0', '--lon', '0', '--utc', 'yesterday'],
  ])
  def test_invalid_inputs(self, argv):
    assert run(argv)[0] == 2

  def test_route_needs_frame(self, c2k19_fit):
    rc, _, se = run(['sun', c2k19_fit['root']])
    assert rc == 2 and '--frame' in se

  def test_shadow_side(self, c2k19_fit, tmp_path):
    # the real frame: shadows at ~273 deg while the camera points ~2 deg (north) fall to the left; the other sides follow by turning
    # the same real camera azimuth
    out = tmp_path / 'sun.json'
    run(['sun', c2k19_fit['root'], '--frame', '40:600', '--json', out])
    d = json.loads(out.read_text())
    sh, hd = d['shadow_az_deg'], d['camera']['azimuth_deg']
    assert chrono.shadow_side(sh, hd) == 'left'
    assert chrono.shadow_side(hd, hd) == 'away from the camera' and chrono.shadow_side(hd + 180, hd) == 'toward the camera'
    assert chrono.shadow_side(hd + 90, hd) == 'right' and chrono.shadow_side(hd - 90, hd) == 'left'

  def test_camera_offsets_on_axis_and_off_axis(self):
    # on the optical axis a pitch simply adds to elevation; off axis the row is tan(el)/cos(az) (exact pinhole)
    assert chrono.camera_offsets(0, 10, 2) == pytest.approx((0, 12))
    x, y = chrono.camera_offsets(30, 10, 0)
    assert x == pytest.approx(30) and y == pytest.approx(math.degrees(math.atan(math.tan(math.radians(10)) / math.cos(math.radians(30)))))
    assert chrono.camera_offsets(120, 0, 0) is None


# ---------------------------------------------------------------- shadow-solve

class TestShadowSolve:
  def test_nrel_spa_reference(self, tmp_path):
    out = tmp_path / 's.json'
    rc, _, _ = run(['shadow-solve', '--lat', SPA_LAT, '--lon', SPA_LON, '--date', '2003-10-17', '--shadow-az', SPA_AZ - 180,
                    '--tol', '1', '--json', out])
    d = json.loads(out.read_text())
    t = timebase.parse_iso_utc(SPA_UTC)
    assert rc == 0 and len(d['windows']) == 1
    w = d['windows'][0]
    assert w['start_s'] <= t <= w['end_s'] and w['end_s'] - w['start_s'] < 3600
    assert w['mid_sun_el_deg'] == pytest.approx(SPA_EL, abs=1.0)

  def test_real_frame_shadow_recovers_its_time(self, c2k19_fit, tmp_path):
    # the shadow direction at the real frame (273.4 deg) recovers the frame's UTC; one morning window
    sun = tmp_path / 'sun.json'
    run(['sun', c2k19_fit['root'], '--frame', '40:600', '--json', sun])
    d = json.loads(sun.read_text())
    out = tmp_path / 's.json'
    rc, _, _ = run(['shadow-solve', '--lat', d['lat'], '--lon', d['lon'], '--date', '2018-08-02', '--shadow-az', d['shadow_az_deg'],
                    '--tol', '0.5', '--json', out])
    wins = json.loads(out.read_text())['windows']
    assert rc == 0 and len(wins) == 1 and wins[0]['start_s'] <= d['utc_s'] <= wins[0]['end_s']

  def test_no_window(self, c2k19_drive):
    # at the real drive's position (37.7 N) in early August the sun rises at azimuth ~67 deg and sets at ~293 deg, passing
    # south: shadows never point south (the sunrise azimuth follows cos(Az) = sin(dec) / cos(lat), dec +17.8 deg)
    f = c2k19_drive.gps[0]
    assert 37.5 < f.lat < 38
    rc, so, _ = run(['shadow-solve', '--lat', f.lat, '--lon', f.lon, '--date', '2018-08-02', '--shadow-az', '180'])
    assert rc == 1 and 'no window' in so

  def test_window_across_utc_midnight(self, c2k19_drive):
    # at the real drive's position in San Francisco, late afternoon (17:00 PDT = 00:00Z) crosses the UTC day boundary;
    # the window keeps its true ends
    lat, lon = c2k19_drive.gps[0].lat, c2k19_drive.gps[0].lon
    mid = timebase.parse_iso_utc('2018-08-03T00:00:00Z')
    az, _ = solar.sun_position(mid, lat, lon)
    wins = chrono.shadow_windows(lat, lon, '2018-08-02', (az + 180) % 360, 1.0)
    hit = [w for w in wins if w[0] <= mid <= w[1]]
    assert len(hit) == 1 and hit[0][0] < mid - 60 and hit[0][1] > mid + 60

  @pytest.mark.parametrize('tol', ['0', '181', 'nan'])
  def test_invalid_tolerance(self, tol):
    assert run(['shadow-solve', '--lat', '0', '--lon', '0', '--date', '2020-01-01', '--shadow-az', '10', '--tol', tol])[0] == 2


# ---------------------------------------------------------------- exposure

class TestExposure:
  def test_legacy_camera_states_lack_gain(self, c2k19_fit, tmp_path):
    out = tmp_path / 'exp.csv'
    rc, _, _ = run(['exposure', c2k19_fit['root'], '--csv', out, '--json', tmp_path / 'exp.json'])
    rows = read_csv(out)
    rep = json.loads((tmp_path / 'exp.json').read_text())
    c = [c for c in rep['checks'] if c['check_id'] == 'EXPOSURE_VS_SUN'][0]
    assert rc == 0 and c['status'] == 'SKIP' and '1200 camera states' in c['summary'] and 'gain' in c['summary']
    # the segment still gets its UTC, position and sun elevation; brightness is unknown, not guessed
    assert len(rows) == 1 and rows[0]['seg_num'] == '40' and rows[0]['day_phase'] == 'day'
    assert 33.5 < float(rows[0]['sun_el']) < 34.5 and rows[0]['brightness_proxy'] == '' and rows[0]['flag'] == ''
    assert C2K19_DONGLE.encode() not in out.read_bytes()

  def test_no_camera_states(self, ci_fits):
    rc, so, _ = run(['exposure', ci_fits['A']['root']])
    assert rc == 0 and 'no road camera states' in so


# ---------------------------------------------------------------- privacy guards and CLI

class TestPrivacyAndCli:
  def test_frames_csv_refuses_identifiers(self, c2k19_fit, tmp_path, monkeypatch, c2k19_drive):
    # if a frame row ever carried the dongle id (here: its source path), the export guard refuses to write
    real_rows = chrono.frame_rows

    def leaky(drive, tb, cam):
      return [r + [drive.segments[0].log_path] for r in real_rows(drive, tb, cam)]
    monkeypatch.setattr(chrono, 'frame_rows', leaky)
    monkeypatch.setattr(chrono, 'FRAME_HEADER', chrono.FRAME_HEADER + ['source'])
    out = tmp_path / 'frames.csv'
    rc, _, se = run(['fit', c2k19_fit['root'], '-o', tmp_path / 'tb.json', '--frames', out])
    assert rc == 2 and 'refusing to write' in se and not out.exists()

  def test_vin_is_guarded(self, ci_fits, tmp_path, monkeypatch):
    # drive A's real VIN is in carParams; if a frame row ever carried it, chrono's frames CSV refuses to write
    d = logio.load_drive(segments.resolve_inputs([str(ci_fits['A']['root'])]), services={'gps'})
    assert d.car_vin == VIN_A
    monkeypatch.setattr(chrono, 'frame_rows', lambda drive, tb, cam: [['fcamera', 0, 0, 0, '', '0', 'x', '', '', '', drive.car_vin]])
    out = tmp_path / 'frames.csv'
    rc, _, se = run(['fit', ci_fits['A']['root'], '-o', tmp_path / 'tb.json', '--frames', out])
    assert rc == 2 and 'refusing to write' in se and not out.exists()

  def test_main_is_executable(self):
    r = subprocess.run([sys.executable, chrono.__file__, '--help'], capture_output=True, text=True, env=os.environ, check=False)
    assert r.returncode == 0 and 'shadow-solve' in r.stdout

  @pytest.mark.parametrize('argv', [[], ['fit'], ['when', 'x', '--frame', 'bad'], ['nope']])
  def test_usage_errors_exit_2(self, argv):
    with pytest.raises(SystemExit) as e:
      chrono.main(argv)
    assert e.value.code == 2

  def test_missing_route(self, tmp_path):
    rc, _, se = run(['fit', tmp_path / 'nothing', '-o', tmp_path / 'tb.json'])
    assert rc == 2 and 'error' in se
