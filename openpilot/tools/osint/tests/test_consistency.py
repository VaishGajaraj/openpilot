import csv
import json
import math
import os

import numpy as np
import pytest

from openpilot.tools.osint import consistency
from openpilot.tools.osint.common import fixtures as fx

GPS_SERVICES = ('gpsLocationExternal', 'gpsLocation')
BANNED_WORDS = (b'authentic', b'fake', b'proof')


def _spec(**kw):
  d = {'n_segments': 2, 'seg_len_s': 60, 'turn_rate_dps': 6, 'ublox_gnss': True}
  d.update(kw)
  return fx.DriveSpec(**d)


def _run(tmp_path, spec=None, mutate=None, kinds=('rlog',), extra=(), name='route'):
  spec = spec or _spec()
  segs = fx.drive_events(spec)
  if mutate is not None:
    mutate(segs)
  root = str(tmp_path / name)
  fx.write_route(root, spec, segs=segs, kinds=kinds)
  out = tmp_path / f'{name}.json'
  gj = tmp_path / f'{name}.geojson'
  tl = tmp_path / f'{name}.csv'
  rc = consistency.main([root, '-o', str(out), '--geojson', str(gj), '--csv', str(tl), *extra])
  d = json.loads(out.read_text()) if out.exists() else None
  return rc, d, gj, tl, out


def _check(d, check_id):
  (c,) = [c for c in d['checks'] if c['check_id'] == check_id]
  return c


def _intervals(d, check_id):
  return [iv for iv in d['extra']['intervals'] if iv['check_id'] == check_id]


def _mutate_service(segs, which, fn, t0=None, t1=None):
  for evs in segs:
    for e in evs:
      if e.which() != which:
        continue
      t = e.logMonoTime / 1e9
      if (t0 is None or t >= t0) and (t1 is None or t < t1):
        fn(getattr(e, which), t)


def _ublox(segs, kind, fn, t0=None, t1=None):
  def f(u, t):
    if u.which() == kind:
      fn(getattr(u, kind), t)
  _mutate_service(segs, 'ubloxGnss', f, t0, t1)


# ---------------------------------------------------------------- end to end

@pytest.fixture(scope='module')
def clean(tmp_path_factory):
  return _run(tmp_path_factory.mktemp('clean'))


def test_clean_drive_all_pass(clean):
  rc, d, gj, _, _ = clean
  assert rc == 0
  for cid in consistency.CHECK_ORDER:
    assert _check(d, cid)['status'] == 'PASS', _check(d, cid)
  assert d['extra']['intervals'] == []
  summ = _check(d, 'SUMMARY')
  assert summ['status'] == 'INFO'
  assert 'consistent with wheel speed, visual odometry and gyro' in summ['summary']
  assert 'no interference indicators found' in summ['summary']
  fc = json.loads(gj.read_text())
  assert len(fc['features']) == 1
  assert fc['features'][0]['properties']['role'] == 'track'
  assert fc['features'][0]['geometry']['type'] == 'LineString'


def test_clean_outputs_thresholds_limitations_and_wording(clean):
  _, d, _, _, out = clean
  assert d['extra']['thresholds'] == consistency.THRESHOLDS
  assert d['extra']['grid_hz'] == 10.0
  assert d['extra']['log_kind'] == 'rlog'
  assert d['limitations']
  for cid in consistency.CHECK_ORDER:
    assert 'coverage_s' in d['extra']['stats'][cid]
  low = out.read_bytes().lower()
  for w in BANNED_WORDS:
    assert w not in low


def test_clean_timeline_csv(clean):
  _, _, _, tl, _ = clean
  with open(tl, newline='') as f:
    rows = list(csv.DictReader(f))
  assert list(rows[0].keys()) == consistency.CSV_HEADER
  assert 1150 <= len(rows) <= 1210
  mid = rows[len(rows) // 2]
  assert float(mid['v_gps']) == pytest.approx(10.0, abs=0.01)
  assert float(mid['v_ego']) == pytest.approx(10.0, abs=0.01)
  assert float(mid['yaw_gnss_dps']) == pytest.approx(6.0, abs=0.1)
  assert float(mid['yaw_gyro_dps']) == pytest.approx(6.0, abs=0.1)
  assert float(mid['yaw_vo_dps']) == pytest.approx(6.0, abs=0.1)
  assert mid['utc_iso'].endswith('Z')
  assert mid['jam_ind'] == '20'
  assert all(r['flags'] == '' for r in rows)


def test_no_dongle_id_in_outputs(tmp_path):
  spec = _spec()
  # connect-style directory names contain the dongle id; it must be redacted from every output
  spec.route_id = f'{spec.dongle_id}|0000002a--abcdef1234'
  rc, d, gj, tl, out = _run(tmp_path, spec=spec)
  assert rc == 0
  assert len(d['inputs']) == 2
  for p in (gj, tl, out):
    data = p.read_bytes()
    assert spec.dongle_id.encode() not in data
    assert spec.vin.encode() not in data
  assert '[redacted]' in d['inputs'][0]['path']


# ---------------------------------------------------------------- faults

def test_teleport(tmp_path):
  rc, d, gj, _, _ = _run(tmp_path, mutate=lambda s: fx.shift_gps(s, 160.0, 0.02, 0.0))
  assert rc == 2
  c = _check(d, 'TELEPORT')
  assert c['status'] == 'FAIL'
  ivs = _intervals(d, 'TELEPORT')
  assert len(ivs) == 1
  assert 159.5 <= ivs[0]['mono_start'] <= 160.1
  assert ivs[0]['magnitude'] > 2000
  assert ivs[0]['utc_start'] and ivs[0]['utc_start'].endswith('Z')
  assert ivs[0]['lat'] is not None
  # wheel and gyro are unaffected by a position splice
  assert _check(d, 'SPEED_WHEEL')['status'] == 'PASS'
  assert 'need explanation' in _check(d, 'SUMMARY')['summary']
  fc = json.loads(gj.read_text())
  flags = [f for f in fc['features'] if f['properties'].get('role') == 'flag']
  assert len(flags) == 1
  assert flags[0]['properties']['check_id'] == 'TELEPORT'
  assert flags[0]['properties']['stroke'] == '#c62828'
  assert flags[0]['properties']['utc_start'] == ivs[0]['utc_start']


def test_speed_scaled(tmp_path):
  rc, d, _, tl, _ = _run(tmp_path, mutate=lambda s: fx.scale_gps_speed(s, 1.3))
  assert rc == 2
  for cid in ('SPEED_WHEEL', 'SPEED_VO'):
    c = _check(d, cid)
    assert c['status'] == 'FAIL', c
    assert c['evidence']['bias_mps'] == pytest.approx(3.0, abs=0.1)
    assert _intervals(d, cid)
  assert _check(d, 'TELEPORT')['status'] == 'PASS'
  with open(tl, newline='') as f:
    rows = list(csv.DictReader(f))
  assert 'SPEED_WHEEL' in rows[len(rows) // 2]['flags']


def test_gyro_sign_flipped(tmp_path):
  def flip(segs):
    def f(g, _t):
      v = list(g.gyroUncalibrated.v)
      g.gyroUncalibrated.v = [-x for x in v]
    _mutate_service(segs, 'gyroscope', f)
  rc, d, _, _, _ = _run(tmp_path, mutate=flip)
  assert rc == 2
  c = _check(d, 'YAW_RATE')
  assert c['status'] == 'FAIL'
  assert c['evidence']['max_heading_diff_deg'] > 100
  assert _intervals(d, 'YAW_RATE')
  # visual odometry still agrees
  assert _check(d, 'YAW_RATE_VO')['status'] == 'PASS'


def test_short_yaw_disagreement_warns(tmp_path):
  # a 3 s gyro dropout breaks the 10 s heading comparison; with warn_frac raised it is a WARN, not a FAIL
  def dead(segs):
    def f(g, _t):
      g.gyroUncalibrated.v = [0.0, 0.0, 0.0]
    _mutate_service(segs, 'gyroscope', f, 150.0, 153.0)
  rc, d, _, _, _ = _run(tmp_path, mutate=dead, extra=['--threshold', 'warn_frac=0.5'])
  c = _check(d, 'YAW_RATE')
  assert c['status'] == 'WARN'
  assert rc == 1
  assert d['extra']['thresholds']['warn_frac'] == 0.5
  assert d['params']['threshold_overrides'] == {'warn_frac': 0.5}


def test_standstill_motion(tmp_path):
  def stop(segs):
    def f(c, _t):
      c.vEgo = 0.0
      c.standstill = True
    _mutate_service(segs, 'carState', f, 150.0, 160.0)
  rc, d, _, _, _ = _run(tmp_path, mutate=stop)
  assert rc == 2
  c = _check(d, 'STANDSTILL_MOTION')
  assert c['status'] == 'FAIL'
  (iv,) = _intervals(d, 'STANDSTILL_MOTION')
  assert iv['mono_end'] - iv['mono_start'] == pytest.approx(9.9, abs=0.2)
  assert 'wheels are stopped' in iv['detail']
  # standstill points are excluded from the wheel speed comparison
  assert _check(d, 'SPEED_WHEEL')['status'] == 'PASS'
  # the fake stop must not be used as a gyro bias sample
  assert _check(d, 'YAW_RATE')['status'] == 'PASS'


def test_jamming_indicator(tmp_path):
  def jam(segs):
    def f(hs, _t):
      hs.jamInd = 150
    _ublox(segs, 'hwStatus', f, 130.0, 150.0)
  rc, d, gj, _, _ = _run(tmp_path, mutate=jam)
  assert rc == 1
  c = _check(d, 'GNSS_HEALTH')
  assert c['status'] == 'WARN'
  (iv,) = _intervals(d, 'GNSS_HEALTH')
  assert iv['magnitude'] == 150
  assert 129 <= iv['mono_start'] <= 131
  fc = json.loads(gj.read_text())
  flags = [f for f in fc['features'] if f['properties'].get('role') == 'flag']
  assert flags[0]['properties']['stroke'] == '#f9a825'


def test_agc_drop_and_antenna(tmp_path):
  def bad(segs):
    def f(hs, _t):
      hs.agcCnt = 1000
    _ublox(segs, 'hwStatus', f, 120.0, 130.0)

    def g(hs, _t):
      hs.aStatus = 'short'
    _ublox(segs, 'hwStatus', g, 180.0, 182.0)
  rc, d, _, _, _ = _run(tmp_path, mutate=bad)
  assert rc == 1
  assert _check(d, 'GNSS_HEALTH')['status'] == 'WARN'
  details = ' '.join(iv['detail'] for iv in _intervals(d, 'GNSS_HEALTH'))
  assert 'AGC' in details and 'antenna status short' in details


def test_uniform_cno(tmp_path):
  def uniform(segs):
    def f(sr, _t):
      for sv in sr.svs:
        sv.cno = 45  # cno is UInt8 in the schema, so the spec's 45 +/- 0.3 becomes exactly 45 dB-Hz
    _ublox(segs, 'satReport', f)
  rc, d, _, tl, _ = _run(tmp_path, mutate=uniform)
  assert rc == 1
  c = _check(d, 'GNSS_SPOOF_HEURISTICS')
  assert c['status'] == 'WARN'
  assert 'uniform' in _intervals(d, 'GNSS_SPOOF_HEURISTICS')[0]['detail']
  with open(tl, newline='') as f:
    rows = list(csv.DictReader(f))
  assert float(rows[len(rows) // 2]['cno_std']) < 0.5


def test_strong_cno(tmp_path):
  def strong(segs):
    def f(sr, _t):
      sr.svs[0].cno = 60
    _ublox(segs, 'satReport', f, 140.0, 150.0)
  _, d, _, _, _ = _run(tmp_path, mutate=strong)
  assert _check(d, 'GNSS_SPOOF_HEURISTICS')['status'] == 'WARN'
  assert 'implausibly strong' in _intervals(d, 'GNSS_SPOOF_HEURISTICS')[0]['detail']


def test_step_near_agc_change_fails(tmp_path):
  def attack(segs):
    def f(hs, _t):
      hs.agcCnt = 2000
    _ublox(segs, 'hwStatus', f, 185.0)
    fx.shift_gps(segs, 190.0, 0.01, 0.0)
  rc, d, _, _, _ = _run(tmp_path, mutate=attack)
  assert rc == 2
  c = _check(d, 'GNSS_SPOOF_HEURISTICS')
  assert c['status'] == 'FAIL'
  assert any(iv['severity'] == 'bad' and 'AGC change' in iv['detail'] for iv in _intervals(d, 'GNSS_SPOOF_HEURISTICS'))


def test_time_step_near_agc_change_fails(tmp_path):
  def attack(segs):
    def f(hs, _t):
      hs.agcCnt = 2000
    _ublox(segs, 'hwStatus', f, 185.0)
    for evs in segs:
      for e in evs:
        if e.which() in GPS_SERVICES and e.logMonoTime / 1e9 >= 190.0:
          g = getattr(e, e.which())
          g.unixTimestampMillis = g.unixTimestampMillis + 30_000
  _, d, _, _, _ = _run(tmp_path, mutate=attack)
  c = _check(d, 'GNSS_SPOOF_HEURISTICS')
  assert c['status'] == 'FAIL'
  assert c['evidence']['n_time_steps'] == 1


# ---------------------------------------------------------------- missing data

def test_qlog_only(tmp_path):
  rc, d, _, tl, _ = _run(tmp_path, kinds=('qlog',))
  assert d['extra']['grid_hz'] == 1.0
  assert d['extra']['log_kind'] == 'qlog'
  c = _check(d, 'GNSS_SPOOF_HEURISTICS')
  assert c['status'] == 'SKIP'
  assert 'raw GNSS not in qlog' in c['summary']
  assert _check(d, 'GNSS_HEALTH')['status'] == 'SKIP'
  for cid in ('SPEED_WHEEL', 'TELEPORT', 'SPEED_VO', 'YAW_RATE', 'STANDSTILL_MOTION'):
    assert _check(d, cid)['status'] == 'PASS', _check(d, cid)
  assert rc == 0
  with open(tl, newline='') as f:
    assert 110 <= len(list(csv.DictReader(f))) <= 121
  assert 'receiver interference telemetry not available' in _check(d, 'SUMMARY')['summary']


def test_no_car_no_vo(tmp_path):
  rc, d, _, _, _ = _run(tmp_path, spec=_spec(car_state=False, camera_odometry=False))
  assert rc == 0
  for cid in ('SPEED_WHEEL', 'SPEED_VO', 'YAW_RATE_VO', 'STANDSTILL_MOTION'):
    assert _check(d, cid)['status'] == 'SKIP'
  assert 'carState' in _check(d, 'SPEED_WHEEL')['summary']
  assert 'cameraOdometry' in _check(d, 'SPEED_VO')['summary']
  for cid in ('TELEPORT', 'YAW_RATE', 'GNSS_HEALTH', 'GNSS_SPOOF_HEURISTICS'):
    assert _check(d, cid)['status'] == 'PASS'
  assert d['extra']['stats']['SPEED_WHEEL']['skip_reason']


def test_no_gyro_uses_device_motion(tmp_path):
  rc, d, _, _, _ = _run(tmp_path, spec=_spec(imu=False))
  assert rc == 0
  assert d['extra']['gyro_source'] == 'deviceMotion'
  assert _check(d, 'YAW_RATE')['status'] == 'PASS'


def test_no_usable_gps_exit_3(tmp_path):
  def nogps(segs):
    for i in range(len(segs)):
      fx.drop_events(segs, i, lambda e: e.which() in GPS_SERVICES)
  rc, d, gj, tl, _ = _run(tmp_path, mutate=nogps)
  assert rc == consistency.EXIT_INSUFFICIENT
  assert d['extra']['insufficient_data']
  assert all(_check(d, c)['status'] == 'SKIP' for c in consistency.CHECK_ORDER)
  assert not gj.exists() and not tl.exists()
  assert d['limitations']


def test_gps_without_fix_exit_3(tmp_path):
  def nofix(segs):
    for evs in segs:
      for e in evs:
        if e.which() in GPS_SERVICES:
          g = getattr(e, e.which())
          g.hasFix = False
          g.flags = 0
  rc, _, _, _, _ = _run(tmp_path, mutate=nofix)
  assert rc == 3


def test_short_drive_skips(tmp_path):
  rc, d, _, _, _ = _run(tmp_path, spec=_spec(n_segments=1, seg_len_s=20))
  assert rc == 3
  assert _check(d, 'SPEED_WHEEL')['status'] == 'SKIP'


def test_missing_route_exit_3(tmp_path):
  assert consistency.main([str(tmp_path / 'nope'), '-o', str(tmp_path / 'x.json')]) == 3


def test_bad_threshold_name(tmp_path):
  with pytest.raises(SystemExit):
    consistency.main([str(tmp_path), '--threshold', 'nonsense=1'])


# ---------------------------------------------------------------- adversarial review regressions

def _drop_gps(segs, t0, t1):
  for evs in segs:
    evs[:] = [e for e in evs if not (e.which() in GPS_SERVICES and t0 < e.logMonoTime / 1e9 < t1)]


def _east_deg(m, lat=34.0):
  return m / (111320.0 * math.cos(math.radians(lat)))


def test_tunnel_speedup_is_not_teleport(tmp_path):
  # GNSS outage 140-170 s; the wheels say the car drove 25 m/s inside it, so the exit fix is 450 m further on
  def tunnel(segs):
    _drop_gps(segs, 140.0, 170.0)

    def fast(c, _t):
      c.vEgo = 25.0
    _mutate_service(segs, 'carState', fast, 141.0, 169.0)
    fx.shift_gps(segs, 170.0, 0.0, _east_deg(450.0))
  rc, d, _, _, _ = _run(tmp_path, spec=_spec(turn_rate_dps=0), mutate=tunnel)
  assert _check(d, 'TELEPORT')['status'] == 'PASS', _check(d, 'TELEPORT')
  assert rc == 0


def test_splice_inside_gps_gap_still_fails(tmp_path):
  # same outage, wheels steady at 10 m/s, but the track resumes 2 km away: the wheels cannot explain it
  def splice(segs):
    _drop_gps(segs, 140.0, 170.0)
    fx.shift_gps(segs, 170.0, 0.0, _east_deg(2000.0))
  rc, d, _, _, _ = _run(tmp_path, spec=_spec(turn_rate_dps=0), mutate=splice)
  assert rc == 2
  (iv,) = _intervals(d, 'TELEPORT')
  assert 139 <= iv['mono_start'] <= 141 and 169 <= iv['mono_end'] <= 171


def test_single_nan_course_does_not_disable_yaw(tmp_path):
  def nan_course(segs):
    for evs in segs:
      for e in evs:
        if e.which() in GPS_SERVICES and abs(e.logMonoTime / 1e9 - 130.0) < 0.05:
          getattr(e, e.which()).bearingDeg = float('nan')
  rc, d, _, _, _ = _run(tmp_path, mutate=nan_course)
  for cid in ('YAW_RATE', 'YAW_RATE_VO'):
    assert _check(d, cid)['status'] == 'PASS', _check(d, cid)
    assert d['extra']['stats'][cid]['coverage_s'] > 100
  assert rc == 0


def test_summary_does_not_overclaim_without_gps(tmp_path):
  # 20 s of GPS but two minutes of receiver telemetry: the track was never compared with anything
  rc, d, _, _, _ = _run(tmp_path, mutate=lambda s: _drop_gps(s, 120.0, 1e9))
  assert rc == consistency.EXIT_INSUFFICIENT
  assert _check(d, 'GNSS_HEALTH')['status'] == 'PASS'
  summ = _check(d, 'SUMMARY')['summary']
  assert 'consistent' not in summ and 'not checked' in summ


def test_summary_teleport_only_names_no_sensor(tmp_path):
  def no_motion(segs):
    for evs in segs:
      evs[:] = [e for e in evs if e.which() not in ('gyroscope', 'deviceMotion')]
  rc, d, _, _, _ = _run(tmp_path, spec=_spec(car_state=False, camera_odometry=False), mutate=no_motion)
  assert rc == 0
  assert _check(d, 'YAW_RATE')['status'] == 'SKIP'
  assert _check(d, 'TELEPORT')['status'] == 'PASS'
  summ = _check(d, 'SUMMARY')['summary']
  assert 'no independent sensor' in summ and 'consistent with' not in summ


def test_spoof_summary_names_rules_that_ran(tmp_path):
  def no_sat(segs):
    for evs in segs:
      evs[:] = [e for e in evs if not (e.which() == 'ubloxGnss' and e.ubloxGnss.which() == 'satReport')]
  rc, d, _, _, _ = _run(tmp_path, mutate=no_sat)
  c = _check(d, 'GNSS_SPOOF_HEURISTICS')
  assert c['status'] == 'PASS'
  assert not c['evidence']['cno_rules_ran']
  assert 'satellite signal strengths in log' in c['summary'] and 'not run' in c['summary']
  assert rc == 0


@pytest.mark.parametrize('value', ['nan', 'inf', '-1'])
def test_non_finite_threshold_rejected(tmp_path, value):
  # a NaN threshold makes every comparison False and would silently turn a check into PASS
  with pytest.raises(SystemExit):
    consistency.main([str(tmp_path), '--threshold', f'yaw_min_r={value}'])


@pytest.mark.parametrize('value', ['nan', 'inf', '0', '1000'])
def test_bad_grid_hz_exit_3(tmp_path, value):
  assert consistency.main([str(tmp_path), '-o', str(tmp_path / 'x.json'), '--grid-hz', value]) == consistency.EXIT_INSUFFICIENT


def test_limitations_warn_about_positions(clean):
  _, d, _, _, _ = clean
  assert any('exact positions' in x for x in d['limitations'])


def test_unwrap_finite_deg():
  out = consistency.unwrap_finite_deg([350.0, 355.0, float('nan'), 5.0, 10.0])
  assert np.isnan(out[2])
  assert out[3] == pytest.approx(365.0) and out[4] == pytest.approx(370.0)


# ---------------------------------------------------------------- helpers

def test_interp_gapped():
  ts = np.array([0.0, 1.0, 2.0, 5.0, 6.0])
  vs = np.array([0.0, 1.0, 2.0, 5.0, 6.0])
  grid = np.array([-1.0, 0.0, 0.5, 2.0, 3.0, 5.5, 6.0, 7.0])
  out = consistency.interp_gapped(ts, vs, grid, 2.0)
  assert np.isnan(out[0]) and np.isnan(out[4]) and np.isnan(out[7])
  assert out[1] == 0.0 and out[2] == 0.5 and out[3] == 2.0 and out[5] == 5.5 and out[6] == 6.0


def test_runs_and_moving_mean():
  t = np.arange(10) * 0.5
  m = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 1], dtype=bool)
  assert consistency.runs(m, t, 0.5, 3.0) == [(4, 9)]
  assert consistency.runs(m, t, 0.5, 1.5) == [(0, 2), (4, 9)]
  x = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0])
  mm = consistency.moving_mean(x, 3)
  assert np.isnan(mm[0]) and mm[1] == 2.0 and np.isnan(mm[2]) and np.isnan(mm[4]) and mm[5] == 6.0


def test_stream_gap_widens_for_sparse_streams():
  assert consistency.stream_gap(np.arange(0, 10, 0.01), 1.0) == 1.0
  assert consistency.stream_gap(np.arange(0, 100, 1.0), 1.0) == pytest.approx(2.5)


def test_executable():
  path = consistency.__file__
  assert os.access(path, os.X_OK)
  with open(path) as f:
    assert f.readline().startswith('#!/usr/bin/env python3')
