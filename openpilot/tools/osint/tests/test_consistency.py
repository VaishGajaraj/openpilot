"""consistency.py on real recordings only (common/realdata.py).

Normal operation runs on the real comma2k19 segment (2018, u-blox + Android GPS, legacy IMU) and the real CI drives
A and B (2021, u-blox with MON-HW, carState, deviceMotion). Failure detection runs on copies of those recordings
changed the way a forger or spoofer would: GPS moved, re-timed, scaled or mirrored, events dropped, streams spliced
in from a different real drive, receiver telemetry edited. Tolerances quote what the real drives measure.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from openpilot.tools.osint import consistency
from openpilot.tools.osint.common import geo, realdata

GPS_SERVICES = ('gpsLocationExternal', 'gpsLocation')
BANNED_WORDS = (b'authentic', b'fake', b'proof')
C2K19_SEG = f'{realdata.C2K19_ROUTE}--{realdata.C2K19_SEGMENT}'  # connect layout: the dongle id is in the folder name
C2K19_DONGLE = realdata.C2K19_ROUTE.split('|')[0]


# ---------------------------------------------------------------- helpers

def _check(d, check_id):
  (c,) = [c for c in d['checks'] if c['check_id'] == check_id]
  return c


def _status(d):
  return {c['check_id']: c['status'] for c in d['checks']}


def _intervals(d, check_id):
  return [iv for iv in d['extra']['intervals'] if iv['check_id'] == check_id]


def _run(root, out_dir, *extra, name='out'):
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  out, gj, tl = out_dir / f'{name}.json', out_dir / f'{name}.geojson', out_dir / f'{name}.csv'
  rc = consistency.main([str(root), '-o', str(out), '--geojson', str(gj), '--csv', str(tl), *extra])
  d = json.loads(out.read_text()) if out.exists() else None
  return rc, d, gj, tl, out


def _write_route(tmp, seg_dir, events, fname='rlog'):
  root = Path(tmp)
  realdata.write_events(root / seg_dir / fname, events)
  return root


def _gps_mono(events):
  return [e.logMonoTime / 1e9 for e in events if e.which() in GPS_SERVICES]


def _ublox(events, kind, fn, after_s):
  for e in events:
    if e.which() == 'ubloxGnss' and e.ubloxGnss.which() == kind and e.logMonoTime / 1e9 >= after_s:
      fn(getattr(e.ubloxGnss, kind))


@pytest.fixture(scope='module')
def real(real_files):
  """name -> fresh mutable copies of every event of a real recording ('c2k19', 'A', 'B')."""
  cache = {}

  def get(name):
    if name not in cache:
      if name == 'c2k19':
        cache[name] = realdata.load_events(real_files('c2k19/rlog'))
      else:
        for proc in realdata.CI_PROCESSES:
          real_files(f'ci{name}/{proc}')
        cache[name] = realdata.ci_events(name)
    return [e.copy() for e in cache[name]]
  return get


def _seg(name):
  return C2K19_SEG if name == 'c2k19' else realdata.ci_segment_dir(name)


@pytest.fixture
def run_events(tmp_path):
  """Write events as a real-layout route and run the tool: (rc, report, geojson path, csv path, json path)."""
  n = [0]

  def go(name, events, *extra):
    n[0] += 1
    root = _write_route(tmp_path / f'r{n[0]}', _seg(name), events)
    return _run(root, tmp_path / f'o{n[0]}', *extra)
  return go


# ---------------------------------------------------------------- normal operation on the unmodified real drives

@pytest.fixture(scope='module')
def drive_a(_ci_masters, tmp_path_factory):
  return _run(_ci_masters['A'], tmp_path_factory.mktemp('a_out'))


@pytest.fixture(scope='module')
def drive_c2k19(_c2k19_master, tmp_path_factory):
  return _run(_c2k19_master, tmp_path_factory.mktemp('c2k19_out'))


def test_drive_a_agrees(drive_a):
  rc, d, _, _, _ = drive_a
  assert rc == 0
  st = _status(d)
  for cid in ('SPEED_WHEEL', 'GNSS_WHEEL_LAG', 'TELEPORT', 'YAW_RATE', 'STANDSTILL_MOTION', 'GNSS_HEALTH', 'GNSS_SPOOF_HEURISTICS'):
    assert st[cid] == 'PASS', _check(d, cid)
  assert st['SPEED_VO'] == st['YAW_RATE_VO'] == 'SKIP'  # process replay has no cameraOdometry
  assert 'no cameraOdometry' in _check(d, 'SPEED_VO')['summary']
  assert d['extra']['intervals'] == []
  ex = d['extra']
  assert ex['gps_service'] == 'gpsLocationExternal' and ex['gps_fix_basis'] == 'flag'
  assert ex['gps_usable_fixes'] == 598 and ex['gps_coverage_s'] == pytest.approx(60.0, abs=0.5)
  assert ex['gyro_source'] == 'deviceMotion' and ex['log_kind'] == 'rlog' and not ex['insufficient_data']
  # real wheel speed reads 1.2% low at ~30 m/s: GNSS - wheel bias +0.37 m/s, rms 0.38 m/s; this must not raise a flag
  sw = _check(d, 'SPEED_WHEEL')['evidence']
  assert 0.25 < sw['bias_mps'] < 0.5 and sw['rms_mps'] < 0.5
  # the u-blox speed lags wheel speed by 0.15 s on this drive
  assert _check(d, 'GNSS_WHEEL_LAG')['evidence']['lag_s'] == pytest.approx(0.15, abs=0.1)
  assert ex['gnss_lag_s'] == pytest.approx(0.15, abs=0.1)
  # deviceMotion yaw tracks the GNSS course: rms 0.11 deg/s, heading change within 0.5 deg over every 10 s
  yr = _check(d, 'YAW_RATE')['evidence']
  assert yr['rms_dps'] < 0.3 and yr['max_heading_diff_deg'] < 2.0
  hl = _check(d, 'GNSS_HEALTH')['evidence']
  assert hl['jam_ind_max'] == 13 and hl['agc_reference'] == 234 and hl['agc_reported'] and hl['antenna_states'] == ['ok']
  sp = _check(d, 'GNSS_SPOOF_HEURISTICS')['evidence']
  assert sp['sources'] == ['ublox'] and sp['agc_rule_ran'] and sp['cno_rules_ran'] and sp['n_time_steps'] == 0
  assert sp['median_cno_std']['ublox'] > 4.0 and sp['max_cno']['ublox'] == 47
  assert 'consistent with wheel speed and gyro' in _check(d, 'SUMMARY')['summary']
  assert ex['timebase']['source'] == 'gnss-ublox' and ex['utc_labels']


def test_drive_a_outputs(drive_a):
  _, d, gj, tl, out = drive_a
  assert d['tool'] == 'consistency' and d['tool_version'] == consistency.TOOL_VERSION
  assert set(consistency.THRESHOLDS) <= set(d['extra']['thresholds'])
  assert d['limitations'] == consistency.LIMITATIONS
  raw = out.read_bytes() + gj.read_bytes() + tl.read_bytes()
  for w in BANNED_WORDS:
    assert w not in raw.lower()
  fc = json.loads(gj.read_text())
  assert [f['properties']['role'] for f in fc['features']] == ['track']  # no flags on the genuine drive
  assert len(fc['features'][0]['geometry']['coordinates']) == pytest.approx(60, abs=2)  # ~1 point per second
  rows = list(csv.DictReader(tl.open()))
  assert list(rows[0]) == consistency.CSV_HEADER
  assert len(rows) == pytest.approx(600, abs=2)  # 10 Hz over the 60 s of GNSS
  # GNSS UTC dates the drive to 5 January 2021 (unixTimestampMillis of the real receiver)
  assert rows[0]['utc_iso'].startswith('2021-01-05T01:26:2')
  assert all(r['flags'] == '' for r in rows)
  v = [(float(r['v_gps']), float(r['v_ego'])) for r in rows if r['v_gps'] and r['v_ego']]
  assert len(v) > 550 and all(abs(a - b) < 1.0 for a, b in v)


def test_c2k19_agrees(drive_c2k19):
  rc, d, _, tl, _ = drive_c2k19
  assert rc == 0
  st = _status(d)
  for cid in ('SPEED_WHEEL', 'GNSS_WHEEL_LAG', 'TELEPORT', 'YAW_RATE', 'STANDSTILL_MOTION', 'GNSS_SPOOF_HEURISTICS'):
    assert st[cid] == 'PASS', _check(d, cid)
  assert st['GNSS_HEALTH'] == 'SKIP' and 'MON-HW' in _check(d, 'GNSS_HEALTH')['summary']
  ex = d['extra']
  # 2018 u-blox never logged its fix flag: all 579 fixes judged by evidence, at 10 Hz (not the 0.5 Hz phone stream)
  assert ex['gps_service'] == 'gpsLocationExternal' and ex['gps_fix_basis'] == 'evidence' and ex['gps_usable_fixes'] == 579
  assert ex['gyro_source'] == 'gyroscope'  # legacy sensorEventsDEPRECATED, Android bias removed by the library
  assert any('sensorEventsDEPRECATED' in n for n in ex['data_notes'])
  sw = _check(d, 'SPEED_WHEEL')['evidence']
  assert 0.0 < sw['bias_mps'] < 0.3 and sw['rms_mps'] < 0.3  # +0.14 / 0.16 m/s measured
  assert _check(d, 'GNSS_WHEEL_LAG')['evidence']['lag_s'] == pytest.approx(0.15, abs=0.1)
  sp = _check(d, 'GNSS_SPOOF_HEURISTICS')
  # two receivers: u-blox (~45 dB-Hz) and the phone's Qualcomm (~21 dB-Hz); no MON-HW, so no AGC rule
  assert sp['evidence']['sources'] == ['qcom', 'ublox'] and not sp['evidence']['agc_rule_ran']
  assert sp['evidence']['max_cno']['ublox'] == 52 and sp['evidence']['max_cno']['qcom'] < 35
  assert 'Qualcomm' in sp['caveat'] and 'step-vs-AGC rule not run' in sp['summary']
  rows = list(csv.DictReader(tl.open()))
  assert rows[0]['utc_iso'].startswith('2018-08-02T')


def test_drive_b_insufficient(_ci_masters, tmp_path, capsys):
  """Drive B starts with 44 s without a fix and its fix flag toggles after: 15 s of usable GPS."""
  rc, d, gj, tl, _ = _run(_ci_masters['B'], tmp_path)
  assert rc == consistency.EXIT_INSUFFICIENT
  assert 'insufficient data: 15.0 s of usable GPS' in capsys.readouterr().err
  ex = d['extra']
  assert ex['insufficient_data'] and ex['gps_coverage_s'] == pytest.approx(15.0, abs=0.5)
  st = _status(d)
  for cid in ('SPEED_WHEEL', 'GNSS_WHEEL_LAG', 'TELEPORT', 'YAW_RATE', 'STANDSTILL_MOTION'):
    assert st[cid] == 'SKIP' and 'fewer than 30 s' in _check(d, cid)['summary']
  # receiver telemetry does not need a fix and still runs; B's receiver reports agcCnt 0 on every MON-HW message
  hl = _check(d, 'GNSS_HEALTH')
  assert hl['status'] == 'PASS' and not hl['evidence']['agc_reported'] and 'AGC not reported' in hl['summary']
  assert hl['evidence']['jam_ind_max'] == 50
  sp = _check(d, 'GNSS_SPOOF_HEURISTICS')
  assert sp['status'] == 'PASS' and not sp['evidence']['agc_rule_ran'] and sp['evidence']['cno_rules_ran']
  assert 'GNSS track not checked' in _check(d, 'SUMMARY')['summary']
  assert gj.exists() and tl.exists()


def test_drive_b_cold_start_no_false_alarm(_ci_masters, tmp_path):
  """B's 15 s of 4-satellite fixes (h_acc 9-58 m, a real 6.4 s flag gap) agree with its wheels and IMU."""
  rc, d, *_ = _run(_ci_masters['B'], tmp_path, '--threshold', 'min_valid_s=10')
  assert rc == 0
  st = _status(d)
  assert st['SPEED_WHEEL'] == st['TELEPORT'] == st['STANDSTILL_MOTION'] == 'PASS'
  assert _check(d, 'TELEPORT')['evidence']['n_gaps_dead_reckoned'] >= 1
  assert _check(d, 'SPEED_WHEEL')['evidence']['rms_mps'] < 0.6


def test_android_phone_gps_no_false_alarm(real, run_events):
  """Without its u-blox stream, c2k19 falls back to the phone's Android fixes: one every 2.00 s, speed off by 1.4 m/s
  rms (4.6 m/s max) during acceleration. They must not be flagged; a 30% faster spoofed track still is."""
  ev = realdata.drop_events(real('c2k19'), lambda e: e.which() == 'gpsLocationExternal')
  rc, d, *_ = run_events('c2k19', ev)
  assert rc == 0, [c for c in d['checks'] if c['status'] not in ('PASS', 'SKIP', 'INFO')]
  ex = d['extra']
  assert ex['gps_service'] == 'gpsLocation' and ex['gps_usable_fixes'] == 30
  assert ex['gps_gap_s_effective'] == pytest.approx(2.5, abs=0.05) and ex['gps_coverage_s'] > 55
  assert ex['timebase']['source'] == 'gnss-android'
  sw = _check(d, 'SPEED_WHEEL')
  assert sw['status'] == 'PASS' and 0.8 < sw['evidence']['rms_mps'] < 1.6
  # 0.5 Hz fixes cannot resolve a sub-second offset: re-timing is not detectable on this stream, and the tool says so
  lag = _check(d, 'GNSS_WHEEL_LAG')
  assert lag['status'] == 'SKIP' and 'not resolvable' in lag['summary'] and d['extra']['gnss_lag_s'] == 0.0
  ev = realdata.drop_events(real('c2k19'), lambda e: e.which() == 'gpsLocationExternal')
  realdata.scale_gps_speed(ev, 1.3)
  rc, d, *_ = run_events('c2k19', ev)
  assert rc == 2 and _status(d)['SPEED_WHEEL'] == 'FAIL'


def test_qlog_named_copy_uses_1hz_grid(_ci_masters, tmp_path):
  root = tmp_path / 'q'
  shutil.copytree(_ci_masters['A'], root)
  seg = root / realdata.ci_segment_dir('A')
  (seg / 'rlog.zst').rename(seg / 'qlog.zst')
  rc, d, _, tl, _ = _run(root, tmp_path)
  assert rc == 0
  assert d['extra']['log_kind'] == 'qlog' and d['extra']['grid_hz'] == 1.0
  assert len(list(csv.DictReader(tl.open()))) == pytest.approx(61, abs=1)


# ---------------------------------------------------------------- detection on modified copies of real drives

@pytest.mark.parametrize('name,metres', [('c2k19', 20.0), ('A', 50.0)])
def test_position_shift_is_teleport(real, run_events, name, metres):
  """A splice that moves the track by tens of metres mid-drive (c2k19 allows 11 m per 0.1 s step, A 17 m)."""
  ev = real(name)
  t0 = ev[0].logMonoTime / 1e9
  realdata.shift_gps(ev, t0 + 30, metres / 111320.0, 0.0)
  rc, d, gj, *_ = run_events(name, ev)
  assert rc == 2 and _status(d)['TELEPORT'] == 'FAIL'
  (iv,) = _intervals(d, 'TELEPORT')
  assert iv['mono_start'] == pytest.approx(t0 + 30, abs=0.15) and iv['magnitude'] == pytest.approx(metres, abs=6)
  assert iv['severity'] == 'bad' and iv['utc_start'] and iv['lat'] is not None
  flags = [f for f in json.loads(gj.read_text())['features'] if f['properties']['role'] == 'flag']
  assert [f['properties']['check_id'] for f in flags] == ['TELEPORT']


def test_single_moved_fix_on_legacy_stream(real, run_events):
  """2018 u-blox fixes are judged by evidence; the library's neighbour test drops a fix moved 1.1 km, which must not
  hide it from TELEPORT."""
  ev = real('c2k19')
  g = [e for e in ev if e.which() == 'gpsLocationExternal']
  g[300].gpsLocationExternal.latitude += 0.01
  rc, d, *_ = run_events('c2k19', ev)
  assert rc == 2 and _status(d)['TELEPORT'] == 'FAIL'
  assert d['extra']['gps_usable_fixes'] == 579
  assert any(iv['magnitude'] > 1000 for iv in _intervals(d, 'TELEPORT'))


@pytest.mark.parametrize('name,max_err_m', [('c2k19', 8.0), ('A', 15.0)])
def test_gps_outage_bridged_by_dead_reckoning(real, run_events, name, max_err_m):
  """20 s of GPS removed (a tunnel). Wheel speed + gyro from the last course land within 1.7% of the distance on
  the real drives (c2k19: <= 5.6 m over ~350 m; A: <= 10 m over ~600 m): no flag."""
  ev = real(name)
  t0 = ev[0].logMonoTime / 1e9
  ev = realdata.drop_events(ev, lambda e: e.which() in GPS_SERVICES and t0 + 20 <= e.logMonoTime / 1e9 < t0 + 40)
  rc, d, *_ = run_events(name, ev)
  assert rc == 0 and _status(d)['TELEPORT'] == 'PASS'
  tp = _check(d, 'TELEPORT')['evidence']
  assert tp['n_gaps_dead_reckoned'] == 1 and tp['max_dead_reckoning_error_m'] < max_err_m


@pytest.mark.parametrize('name,max_err_m', [('c2k19', 30.0), ('A', 35.0)])
def test_long_gps_outage_dead_reckoning_and_limit(real, run_events, name, max_err_m):
  """50 s of GPS removed (5-55 s). Dead-reckoning error grows with the gap: 21.6 m over 881 m (2.5%) on c2k19 and
  24.7 m over 1530 m (1.6%) on A, still inside the 5% allowance. Gaps above dr_max_gap_s are not dead reckoned."""
  ev = real(name)
  t0 = ev[0].logMonoTime / 1e9
  ev = realdata.drop_events(ev, lambda e: e.which() in GPS_SERVICES and t0 + 5 <= e.logMonoTime / 1e9 < t0 + 55)
  rc, d, *_ = run_events(name, ev, '--threshold', 'min_valid_s=5')
  tp = _check(d, 'TELEPORT')
  assert rc == 0 and tp['status'] == 'PASS' and tp['evidence']['n_gaps_dead_reckoned'] == 1
  assert 10 < tp['evidence']['max_dead_reckoning_error_m'] < max_err_m
  rc, d, *_ = run_events(name, ev, '--threshold', 'min_valid_s=5', '--threshold', 'dr_max_gap_s=30')
  tp = _check(d, 'TELEPORT')
  assert rc == 0 and tp['status'] == 'PASS' and tp['evidence']['n_gaps_dead_reckoned'] == 0
  assert tp['evidence']['n_gaps_too_long_to_dead_reckon'] == 1 and 'checked by distance only' in tp['summary']


def test_splice_inside_gps_gap(real, run_events):
  """10 s of GPS removed and the track after it moved 50 m: within the straight-line distance A could drive at
  31 m/s, so only dead reckoning from wheel speed and gyro shows it."""
  ev = real('A')
  t0 = ev[0].logMonoTime / 1e9
  ev = realdata.drop_events(ev, lambda e: e.which() in GPS_SERVICES and t0 + 25 <= e.logMonoTime / 1e9 < t0 + 35)
  realdata.shift_gps(ev, t0 + 35, 50 / 111320.0, 0.0)
  rc, d, *_ = run_events('A', ev)
  assert rc == 2
  (iv,) = _intervals(d, 'TELEPORT')
  assert 'wheel speed and gyro' in iv['detail'] and 'jump' not in iv['detail']


@pytest.mark.parametrize('name,factor,expect', [('A', 1.10, 'FAIL'), ('A', 0.90, 'FAIL'), ('A', 1.08, 'FAIL'),
                                                ('A', 1.05, 'PASS'), ('A', 0.95, 'PASS'), ('c2k19', 1.10, 'FAIL'),
                                                ('c2k19', 0.90, 'FAIL'), ('c2k19', 1.08, 'FAIL')])
def test_scaled_gps_speed(real, run_events, name, factor, expect):
  """A spoofer replaying a faster or slower track. The 8% tolerance covers tyre wear (~2%) and the per-model wheel-speed
  errors opendbc corrects (wheelSpeedFactor up to 1.035), so A's real +1.2% plus a 5% over-report passes; A at x1.08
  (bias 2.8 m/s at 31 m/s) and c2k19 at x1.08 (1.5 m/s at ~18 m/s, over the 1.44 m/s limit) fail."""
  ev = real(name)
  realdata.scale_gps_speed(ev, factor)
  rc, d, *_ = run_events(name, ev)
  assert _status(d)['SPEED_WHEEL'] == expect
  if expect == 'FAIL':
    assert rc == 2 and all(iv['severity'] == 'bad' for iv in _intervals(d, 'SPEED_WHEEL'))
    assert _check(d, 'SPEED_WHEEL')['evidence']['bias_mps'] * (factor - 1) > 0


@pytest.mark.parametrize('name,shift_s', [('A', 1.0), ('A', -1.0), ('A', -3.0), ('c2k19', 2.0)])
def test_retimed_gps(real, run_events, name, shift_s):
  """GPS events moved in time against the rest of the log. A drives at a steady 29-32 m/s, so SPEED_WHEEL alone
  misses a 1 s offset; the speed profiles still line up only at the shifted offset (+0.15 s receiver latency)."""
  ev = real(name)
  for e in ev:
    if e.which() in GPS_SERVICES:
      e.logMonoTime += int(shift_s * 1e9)
  rc, d, *_ = run_events(name, ev)
  assert rc == 2
  lag = _check(d, 'GNSS_WHEEL_LAG')
  assert lag['status'] == 'FAIL'
  (iv,) = _intervals(d, 'GNSS_WHEEL_LAG')
  assert iv['magnitude'] == pytest.approx(shift_s + 0.15, abs=0.1)
  if name == 'A' and abs(shift_s) == 1.0:
    assert _status(d)['SPEED_WHEEL'] == 'PASS'


def test_retiming_within_receiver_latency_not_flagged(real, run_events):
  """Detection limit: +0.6 s on top of the real 0.15 s latency stays inside the plausible 0.8 s."""
  ev = real('A')
  for e in ev:
    if e.which() in GPS_SERVICES:
      e.logMonoTime += int(0.6e9)
  rc, d, *_ = run_events('A', ev)
  assert rc == 0 and _check(d, 'GNSS_WHEEL_LAG')['evidence']['lag_s'] == pytest.approx(0.75, abs=0.1)


def test_gps_from_another_drive(real, run_events):
  """Drive A's GPS (29-32 m/s) spliced over drive B's wheels (0-10.8 m/s, a real 2 s stop)."""
  a = realdata.drop_events(real('A'), lambda e: e.which() == 'carState')
  b = [e for e in real('B') if e.which() == 'carState']
  off = a[0].logMonoTime - b[0].logMonoTime
  for e in b:
    e.logMonoTime += off
  ev = sorted(a + b, key=lambda e: e.logMonoTime)
  rc, d, *_ = run_events('A', ev)
  assert rc == 2
  sw = _check(d, 'SPEED_WHEEL')
  assert sw['status'] == 'FAIL' and sw['evidence']['bias_mps'] > 15
  rc, d, *_ = run_events('A', ev, '--threshold', 'min_interval_s=1.5')
  (iv,) = _intervals(d, 'STANDSTILL_MOTION')
  assert _status(d)['STANDSTILL_MOTION'] == 'FAIL' and iv['magnitude'] > 29 and 'wheels are stopped' in iv['detail']


def test_short_speed_disagreement_warns(real, run_events):
  """GNSS speed field over-reported by 10% for A's last 10 s only (positions untouched). 10 s of 60 s is above
  warn_frac (5%): FAIL; with warn_frac raised to 0.25 the same interval is a WARN (the WARN/FAIL split)."""
  ev = real('A')
  t0 = ev[0].logMonoTime / 1e9
  for e, g in realdata.gps_events(ev):
    if e.logMonoTime / 1e9 >= t0 + 50:
      g.speed = g.speed * 1.10
  rc, d, *_ = run_events('A', ev)
  assert rc == 2 and _status(d)['SPEED_WHEEL'] == 'FAIL'
  (iv,) = _intervals(d, 'SPEED_WHEEL')
  assert iv['mono_start'] == pytest.approx(t0 + 50, abs=0.5) and iv['magnitude'] > 2.4  # 0.08 x 30 m/s
  # the edit is a 3 m/s step between two 0.1 s fixes: TELEPORT sees the impossible acceleration (limit 12 m/s^2)
  (tv,) = _intervals(d, 'TELEPORT')
  assert 'implied acceleration' in tv['detail'] and tv['mono_start'] == pytest.approx(t0 + 50, abs=0.15)
  rc, d, *_ = run_events('A', ev, '--threshold', 'warn_frac=0.25')
  assert _status(d)['SPEED_WHEEL'] == 'WARN' and _status(d)['TELEPORT'] == 'FAIL' and rc == 2
  assert all(iv['severity'] == 'warn' for iv in _intervals(d, 'SPEED_WHEEL'))


def test_single_nan_course_keeps_yaw_check(real, run_events):
  """One real fix with its course replaced by NaN (an invalid bearing) must not disable the yaw comparison."""
  ev = real('A')
  g = [e for e in ev if e.which() == 'gpsLocationExternal' and e.gpsLocationExternal.hasFix]
  g[len(g) // 2].gpsLocationExternal.bearingDeg = float('nan')
  rc, d, *_ = run_events('A', ev)
  assert rc == 0
  yr = _check(d, 'YAW_RATE')
  assert yr['status'] == 'PASS' and yr['evidence']['coverage_s'] > 50 and yr['evidence']['rms_dps'] < 0.3


def test_mirrored_track_contradicts_gyro(real, run_events):
  """A spoofer replaying A's track mirrored east-west: the GNSS turns the opposite way to the real gyro."""
  ev = real('A')
  fixes = list(realdata.gps_events(ev))
  lat0, lon0 = fixes[0][1].latitude, fixes[0][1].longitude
  for _, g in fixes:
    e_, n_ = geo.to_enu(lat0, lon0, g.latitude, g.longitude)
    g.latitude, g.longitude = geo.from_enu(lat0, lon0, -e_, n_)
    g.bearingDeg = (-g.bearingDeg) % 360.0
  rc, d, *_ = run_events('A', ev)
  assert rc == 2
  yr = _check(d, 'YAW_RATE')
  assert yr['status'] == 'FAIL' and yr['evidence']['max_heading_diff_deg'] > 20  # 33 deg measured; real drive 0.4
  assert _status(d)['SPEED_WHEEL'] == 'PASS'  # speeds are untouched


def test_visual_odometry_from_another_drive(real, run_events, model_events):
  """cameraOdometry from the real model-replay drive (24-33 m/s, turns up to 4.5 deg/s) spliced into A: SPEED_VO and
  YAW_RATE_VO run on real odometry and flag it. No real drive has both GPS and cameraOdometry, so agreement is untested."""
  a = real('A')
  vo = [e.copy() for e in model_events if e.which() == 'cameraOdometry']
  off = a[0].logMonoTime + int(20e9) - vo[0].logMonoTime
  for e in vo:
    e.logMonoTime += off
  ev = sorted(a + vo, key=lambda e: e.logMonoTime)
  rc, d, *_ = run_events('A', ev)
  st = _status(d)
  assert st['SPEED_VO'] == st['YAW_RATE_VO'] == 'SKIP'  # 20 s of odometry < min_valid_s
  assert 'fewer than 30 s' in _check(d, 'SPEED_VO')['summary']
  rc, d, *_ = run_events('A', ev, '--threshold', 'min_valid_s=15')
  st = _status(d)
  assert rc == 2 and st['SPEED_VO'] == 'FAIL' and st['YAW_RATE_VO'] == 'FAIL'
  assert {iv['check_id'] for iv in d['extra']['intervals']} >= {'SPEED_VO', 'YAW_RATE_VO'}
  assert _status(d)['SPEED_WHEEL'] == 'PASS'  # A's own wheels still agree with A's GPS


# ---------------------------------------------------------------- receiver telemetry: real values and spoofer edits

def test_agc_drop_with_position_jump(real, run_events):
  """Spoofer takes over at t0+30 s: the receiver's AGC halves (stronger input) and the position jumps 1.1 km."""
  ev = real('A')
  t0 = ev[0].logMonoTime / 1e9
  realdata.shift_gps(ev, t0 + 30, 0.01, 0.0)

  def half(h):
    h.agcCnt = h.agcCnt // 2
  _ublox(ev, 'hwStatus', half, t0 + 30)
  rc, d, *_ = run_events('A', ev)
  st = _status(d)
  assert rc == 2 and st['GNSS_SPOOF_HEURISTICS'] == 'FAIL' and st['TELEPORT'] == 'FAIL'
  sp = _intervals(d, 'GNSS_SPOOF_HEURISTICS')
  assert any('AGC change 234 -> 117' in iv['detail'] and iv['severity'] == 'bad' for iv in sp)
  # the AGC stays low for half the drive: the 90th-percentile reference still sees the drop
  assert st['GNSS_HEALTH'] == 'WARN'
  (hv,) = _intervals(d, 'GNSS_HEALTH')
  assert hv['magnitude'] == 117 and hv['mono_start'] == pytest.approx(t0 + 30, abs=1.1)


def test_jamming_and_antenna_edits(real, run_events):
  """A's real MON-HW edited from t0+30 s: jamInd raised to 150 (real max 13) and the antenna reported short."""
  ev = real('A')
  t0 = ev[0].logMonoTime / 1e9

  def jam(h):
    h.jamInd = 150
  _ublox(ev, 'hwStatus', jam, t0 + 30)
  rc, d, *_ = run_events('A', [e.copy() for e in ev])
  assert rc == 1 and _status(d)['GNSS_HEALTH'] == 'WARN'
  (iv,) = _intervals(d, 'GNSS_HEALTH')
  assert iv['magnitude'] == 150 and 'jamming indicator' in iv['detail'] and iv['mono_start'] == pytest.approx(t0 + 30, abs=1.1)
  assert _status(d)['TELEPORT'] == _status(d)['SPEED_WHEEL'] == 'PASS'

  def short(h):
    h.aStatus = 'short'
  ev = real('A')
  _ublox(ev, 'hwStatus', short, t0 + 30)
  rc, d, *_ = run_events('A', ev)
  assert rc == 1 and _status(d)['GNSS_HEALTH'] == 'WARN'
  assert any(iv['detail'] == 'antenna status short' for iv in _intervals(d, 'GNSS_HEALTH'))
  assert _check(d, 'GNSS_HEALTH')['evidence']['antenna_states'] == ['ok', 'short']


def test_uniform_signal_strengths(real, run_events):
  """One transmitter: every satellite at the epoch's mean C/N0 (real A: per-epoch std 3.4-6 dB-Hz)."""
  ev = real('A')
  t0 = ev[0].logMonoTime / 1e9

  def uniform(m):
    mu = round(sum(x.cno for x in m.measurements) / len(m.measurements))
    for x in m.measurements:
      x.cno = mu
  _ublox(ev, 'measurementReport', uniform, t0 + 30)
  rc, d, *_ = run_events('A', ev)
  assert rc == 1 and _status(d)['GNSS_SPOOF_HEURISTICS'] == 'WARN'
  (iv,) = _intervals(d, 'GNSS_SPOOF_HEURISTICS')
  assert 'abnormally uniform' in iv['detail'] and iv['mono_start'] == pytest.approx(t0 + 30, abs=0.2)


def test_overpowered_signal(real, run_events):
  ev = real('A')
  t0 = ev[0].logMonoTime / 1e9

  def louder(m):
    for x in m.measurements:
      x.cno = x.cno + 15
  _ublox(ev, 'measurementReport', louder, t0 + 30)
  rc, d, *_ = run_events('A', ev)
  assert rc == 1 and _status(d)['GNSS_SPOOF_HEURISTICS'] == 'WARN'
  assert all('implausibly strong ublox' in iv['detail'] for iv in _intervals(d, 'GNSS_SPOOF_HEURISTICS'))
  assert 55 < max(iv['magnitude'] for iv in _intervals(d, 'GNSS_SPOOF_HEURISTICS')) <= 47 + 15  # real max 47 dB-Hz


def test_gnss_time_step(real, run_events):
  """GNSS time pushed 5 s forward mid-drive: WARN alone, FAIL when the receiver AGC changes at the same moment."""
  ev = real('A')
  t0 = ev[0].logMonoTime / 1e9
  for e in ev:
    if e.which() == 'gpsLocationExternal' and e.logMonoTime / 1e9 >= t0 + 30:
      e.gpsLocationExternal.unixTimestampMillis += 5000
  rc, d, *_ = run_events('A', [e.copy() for e in ev])
  assert rc == 1 and _status(d)['GNSS_SPOOF_HEURISTICS'] == 'WARN'
  (iv,) = _intervals(d, 'GNSS_SPOOF_HEURISTICS')
  assert iv['magnitude'] == pytest.approx(5.0, abs=0.01) and 'time jumped' in iv['detail']

  def half(h):
    h.agcCnt = h.agcCnt // 2
  _ublox(ev, 'hwStatus', half, t0 + 30)
  rc, d, *_ = run_events('A', ev)
  assert rc == 2 and _status(d)['GNSS_SPOOF_HEURISTICS'] == 'FAIL'
  assert any('time step of +5.0 s' in iv['detail'] for iv in _intervals(d, 'GNSS_SPOOF_HEURISTICS'))


def test_health_rules_fire_on_real_values(_ci_masters, tmp_path):
  """The rules on unmodified telemetry with lowered thresholds: B's cold-start jamInd stays above 30 for 7 s; A's
  strongest satellite exceeds 44 dB-Hz for 22 s; B's 4-7 satellite epochs have C/N0 spreads under 3 dB-Hz for 5.5 s."""
  rc, d, *_ = _run(_ci_masters['B'], tmp_path / 'b', '--threshold', 'jam_ind_max=30')
  ivs = _intervals(d, 'GNSS_HEALTH')
  assert _status(d)['GNSS_HEALTH'] == 'WARN' and ivs
  assert all(iv['magnitude'] > 30 and 'jamming indicator' in iv['detail'] and iv['mono_end'] - iv['mono_start'] >= 4 for iv in ivs)
  assert rc == consistency.EXIT_INSUFFICIENT  # insufficient GPS still decides the exit code
  rc, d, *_ = _run(_ci_masters['A'], tmp_path / 'a', '--threshold', 'cno_max_dbhz=44')
  assert rc == 1 and _status(d)['GNSS_SPOOF_HEURISTICS'] == 'WARN'
  assert max(iv['magnitude'] for iv in _intervals(d, 'GNSS_SPOOF_HEURISTICS')) == 47
  rc, d, *_ = _run(_ci_masters['B'], tmp_path / 'b2', '--threshold', 'cno_min_std_dbhz=3')
  assert any('abnormally uniform' in iv['detail'] for iv in _intervals(d, 'GNSS_SPOOF_HEURISTICS'))
  # with the default 2 dB-Hz, B's longest uniform-looking run (1.4 s) is far below health_min_s (5 s)
  rc, d, *_ = _run(_ci_masters['B'], tmp_path / 'b3')
  assert _intervals(d, 'GNSS_SPOOF_HEURISTICS') == []


# ---------------------------------------------------------------- missing data, edge cases and CLI

def test_no_gps(real, run_events):
  ev = realdata.drop_events(real('A'), lambda e: e.which() in GPS_SERVICES)
  rc, d, gj, tl, _ = run_events('A', ev)
  assert rc == consistency.EXIT_INSUFFICIENT
  assert all(c['status'] in ('SKIP', 'INFO') for c in d['checks'])
  assert 'no usable GPS' in _check(d, 'TELEPORT')['summary']
  assert _check(d, 'SUMMARY')['summary'] == 'no check could run'
  assert not gj.exists() and not tl.exists()


def test_no_fix_without_flags(real, run_events):
  """Drive B before its receiver's first fix, with the fix flags stripped as in a 2018 log: the evidence (lat 0,
  4.3e6 m accuracy, then 3 satellites) shows no fix, so nothing is checked against GPS."""
  ev = real('B')
  first_fix = min(e.logMonoTime for e in ev if e.which() == 'gpsLocationExternal' and e.gpsLocationExternal.hasFix)
  ev = [e for e in ev if e.logMonoTime < first_fix]
  assert realdata.strip_gps_fix_flags(ev) > 300
  rc, d, *_ = run_events('B', ev)
  assert rc == consistency.EXIT_INSUFFICIENT and d['extra']['gps_usable_fixes'] == 0
  assert _check(d, 'SPEED_WHEEL')['status'] == 'SKIP'


def test_no_wheels(real, run_events):
  ev = realdata.drop_events(real('A'), lambda e: e.which() == 'carState')
  rc, d, *_ = run_events('A', ev)
  st = _status(d)
  assert rc == 0
  for cid in ('SPEED_WHEEL', 'GNSS_WHEEL_LAG', 'STANDSTILL_MOTION'):
    assert st[cid] == 'SKIP' and 'no carState' in _check(d, cid)['summary']
  assert st['TELEPORT'] == st['YAW_RATE'] == 'PASS'
  assert 'consistent with gyro over' in _check(d, 'SUMMARY')['summary']


def test_no_independent_sensor(tmp_path, real_files):
  """Only the receiver's own outputs (ubloxd): the summary must not claim agreement with any sensor."""
  real_files('ciA/ubloxd')
  root = realdata.ci_route(tmp_path / 'r', 'A', processes=('ubloxd',))
  rc, d, *_ = _run(root, tmp_path)
  assert rc == 0
  st = _status(d)
  assert st['TELEPORT'] == 'PASS' and st['YAW_RATE'] == 'SKIP' and st['SPEED_WHEEL'] == 'SKIP'
  summ = _check(d, 'SUMMARY')['summary']
  assert 'no independent sensor' in summ and 'consistent with' not in summ


def test_truncated_log(_ci_masters, tmp_path):
  root = tmp_path / 't'
  shutil.copytree(_ci_masters['A'], root)
  log = root / realdata.ci_segment_dir('A') / 'rlog.zst'
  realdata.truncate_file(log, 0.6)
  rc, d, *_ = _run(root, tmp_path)
  (inp,) = d['inputs']
  # the first 60% of the compressed file holds ~36 s of A's 60 s of GNSS; the checks run on what is left
  assert inp['truncated'] and inp['sha256'] and 30 < d['extra']['gps_coverage_s'] < 40
  assert rc == 0 and all(c['status'] != 'FAIL' for c in d['checks'])  # a cut log is not a contradiction
  assert _status(d)['SPEED_WHEEL'] == _status(d)['TELEPORT'] == 'PASS'


def test_missing_route_exit_3(tmp_path):
  assert consistency.main([str(tmp_path / 'nope'), '-o', str(tmp_path / 'x.json')]) == consistency.EXIT_INSUFFICIENT


@pytest.mark.parametrize('arg', ['nonsense=1', 'speed_rel', 'speed_rel=abc', 'speed_rel=nan', 'speed_rel=inf', 'speed_rel=-1'])
def test_bad_threshold_rejected(_ci_masters, tmp_path, arg):
  with pytest.raises(SystemExit) as e:
    consistency.main([str(_ci_masters['A']), '-o', str(tmp_path / 'x.json'), '--threshold', arg])
  assert e.value.code == 2
  assert not (tmp_path / 'x.json').exists()


@pytest.mark.parametrize('value', ['0', '-5', 'nan', '1000'])
def test_bad_grid_hz_exit_3(_ci_masters, tmp_path, value):
  rc = consistency.main([str(_ci_masters['A']), '-o', str(tmp_path / 'x.json'), '--grid-hz', value])
  assert rc == consistency.EXIT_INSUFFICIENT


def test_negative_lag_threshold_accepted(_ci_masters, tmp_path):
  """lag_min_s defaults to -0.3 s; other thresholds reject negatives, this one must not."""
  rc, d, *_ = _run(_ci_masters['A'], tmp_path, '--threshold', 'lag_min_s=-0.5')
  assert rc == 0 and d['extra']['thresholds']['lag_min_s'] == -0.5 and _status(d)['GNSS_WHEEL_LAG'] == 'PASS'


def test_threshold_override_recorded(_ci_masters, tmp_path):
  rc, d, *_ = _run(_ci_masters['A'], tmp_path, '--threshold', 'speed_rel=0.1', '--grid-hz', '5')
  assert rc == 0
  assert d['params']['threshold_overrides'] == {'speed_rel': 0.1} and d['extra']['thresholds']['speed_rel'] == 0.1
  assert _check(d, 'SPEED_WHEEL')['thresholds']['speed_rel'] == 0.1 and d['extra']['grid_hz'] == 5.0


def test_executable_and_help():
  path = Path(consistency.__file__)
  assert os.access(path, os.X_OK)
  r = subprocess.run([sys.executable, str(path), '--help'], capture_output=True, text=True,
                     env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)}, check=False)
  assert r.returncode == 0 and 'exit codes' in r.stdout


# ---------------------------------------------------------------- privacy

def test_dongle_id_from_folder_name_redacted(drive_c2k19):
  """comma2k19 has no initData: its dongle id exists only in the connect-layout folder name."""
  _, d, gj, tl, out = drive_c2k19
  for p in (out, gj, tl):
    assert C2K19_DONGLE.encode() not in p.read_bytes()
  assert '[redacted]' in d['inputs'][0]['path']


def test_vin_never_written(_ci_masters, tmp_path, real_files):
  """The real VIN from A's carParams, even when the user names the folder after it."""
  vin = next(e.carParams.carVin for e in realdata.load_events(real_files('ciA/card')) if e.which() == 'carParams')
  assert len(vin) == 17
  root = tmp_path / f'case_{vin}'
  shutil.copytree(_ci_masters['A'], root)
  rc, d, gj, tl, out = _run(root, tmp_path)
  assert rc == 0
  for p in (out, gj, tl):
    assert vin.encode() not in p.read_bytes()
  assert '[redacted]' in json.dumps(d['params'])


def test_limitations_warn_about_positions_and_misuse(drive_a):
  lim = ' '.join(drive_a[1]['limitations'])
  assert 'redact.py' in lim and 'must not be used to track' in lim and 'not that the recording is genuine' in lim
