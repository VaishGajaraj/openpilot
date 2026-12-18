import csv
import json
import os
import struct

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.tools.osint import chrono
from openpilot.tools.osint.common import fixtures as fx
from openpilot.tools.osint.common import solar, timebase

GPS_SERVICES = ('gpsLocationExternal', 'gpsLocation')


def _write(tmp_path, spec, mutate=None, name='route'):
  segs = fx.drive_events(spec)
  if mutate is not None:
    mutate(segs)
  root = str(tmp_path / name)
  fx.write_route(root, spec, segs=segs)
  return root


def _fit(tmp_path, root, *extra):
  out = str(tmp_path / 'tb.json')
  rc = chrono.main(['fit', root, '-o', out, *extra])
  d = None
  if os.path.exists(out):
    with open(out) as f:
      d = json.load(f)
  return rc, d


def _checks(d, check_id):
  return [c for c in d['report']['checks'] if c['check_id'] == check_id]


def _read_csv(path):
  with open(path, newline='') as f:
    return list(csv.DictReader(f))


def _gps(segs):
  for evs in segs:
    for e in evs:
      w = e.which()
      if w in GPS_SERVICES:
        yield e, getattr(e, w)


def _solar_noon(day: str, lat: float, lon: float) -> float:
  d0 = timebase.parse_iso_utc(day + 'T00:00:00Z')
  ts = np.arange(d0, d0 + 86400, 10.0)
  _, el = solar.sun_position(ts, lat, lon)
  return float(ts[int(np.argmax(el))])


def _insert(evs, e):
  # keep the end sentinel last
  evs.insert(len(evs) - 1, e)


# ---------------------------------------------------------------- fit

class TestFit:
  def test_offset_and_drift(self, tmp_path):
    # GNSS publish latency (0.1 s) is absorbed by the fit offset: it appears as a bias in absolute UTC.
    spec = fx.DriveSpec(drift_ppm=50, gps_latency_s=0.1)
    root = _write(tmp_path, spec)
    fr = str(tmp_path / 'frames.csv')
    rc, d = _fit(tmp_path, root, '--frames', fr)
    assert rc == 0
    tb = d['timebase']
    assert tb['source'] == 'gnss-ublox'
    assert tb['uncertainty_s'] == pytest.approx(0.2)
    assert abs(tb['drift_ppm'] - 50) < 30
    rows = _read_csv(fr)
    row = next(r for r in rows if r['seg_num'] == '1' and r['frame_idx'] == '0')
    truth = spec.utc(spec.mono0_s + spec.seg_len_s) - 0.1
    assert float(row['utc_s']) == pytest.approx(truth, abs=0.005)
    assert timebase.parse_iso_utc(row['utc_iso']) == pytest.approx(truth, abs=0.005)
    assert row['uncertainty_s'] == '0.200'
    assert row['mono_sof_s'] == f'{spec.mono0_s + spec.seg_len_s:.9f}'
    assert list(rows[0].keys()) == chrono.FRAME_HEADER
    # json structure
    for k in ('timebase', 'clock_comparison', 'initdata_delta_s', 'nav_pvt', 'segments', 'report', 'limitations'):
      assert k in d
    assert d['nav_pvt'] is None
    assert [s['seg_num'] for s in d['segments']] == [0, 1]
    assert d['segments'][1]['utc_start'] == row['utc_iso']
    assert d['limitations'] == chrono.LIMITATIONS
    assert _checks(d, 'CLOCK_AGREEMENT')[0]['status'] == 'PASS'
    assert _checks(d, 'INITDATA_WALLTIME')[0]['status'] == 'PASS'
    assert _checks(d, 'GNSS_TIME_JUMP')[0]['status'] == 'PASS'
    assert _checks(d, 'SLOPE')[0]['status'] == 'PASS'
    assert _checks(d, 'GNSS_TIME_VALIDITY')[0]['status'] == 'SKIP'

  def test_summary_line(self, tmp_path, capsys):
    spec = fx.DriveSpec(clock_offset_s=0.0)
    rc, _ = _fit(tmp_path, _write(tmp_path, spec))
    assert rc == 0
    out = capsys.readouterr().out
    assert 'UTC fit from 200 GNSS fixes (ublox)' in out
    assert 'uncertainty ±0.20 s' in out
    assert 'system clock agreed within' in out

  def test_qcom(self, tmp_path):
    spec = fx.DriveSpec(gps_service='gpsLocation')
    rc, d = _fit(tmp_path, _write(tmp_path, spec))
    tb = d['timebase']
    assert tb['source'] == 'gnss-qcomdiag'
    assert 'QCOM_LEAP_HARDCODED' in tb['flags']
    assert tb['uncertainty_s'] == pytest.approx(1.0)
    assert _checks(d, 'QCOM_LEAP_HARDCODED')
    assert rc == 0

  def test_no_fix_refuses(self, tmp_path, capsys):
    def nofix(segs):
      for _, g in _gps(segs):
        g.hasFix = False
        g.flags = 0
    root = _write(tmp_path, fx.DriveSpec(), nofix)
    rc, d = _fit(tmp_path, root)
    assert rc == chrono.EXIT_NO_TIME
    assert d is None
    assert 'refusing to fall back to the device clock' in capsys.readouterr().err
    rc, d = _fit(tmp_path, root, '--allow-system-clock')
    assert rc == 1
    assert d['timebase']['source'] == 'system-clock'
    assert 'SYSTEM_CLOCK_ONLY' in d['timebase']['flags']
    assert d['timebase']['uncertainty_s'] == pytest.approx(10.0)
    assert _checks(d, 'SYSTEM_CLOCK_ONLY')[0]['status'] == 'WARN'
    # when also refuses without the flag
    assert chrono.main(['when', root, '--frame', '0:0']) == chrono.EXIT_NO_TIME

  def test_clock_step_after_boot_window(self, tmp_path):
    spec = fx.DriveSpec(n_segments=3, seg_len_s=20.0, imu=False, car_state=False)

    def step(segs):
      for evs in segs:
        for e in evs:
          if e.which() == 'clocks' and e.logMonoTime / 1e9 >= spec.mono0_s + 30:
            e.clocks.wallTimeNanos = e.clocks.wallTimeNanos + int(7200e9)
    rc, d = _fit(tmp_path, _write(tmp_path, spec, step))
    c = _checks(d, 'CLOCK_AGREEMENT')
    warn = [x for x in c if x['status'] == 'WARN']
    assert warn and 'SYSTEM_CLOCK_STEP' in warn[0]['summary']
    assert _checks(d, 'INITDATA_WALLTIME')[0]['status'] == 'PASS'
    assert rc == 1

  def test_late_clock_step_even_if_corrected(self, tmp_path):
    # a step back to the right time later than 120 s is still reported
    spec = fx.DriveSpec(n_segments=3, seg_len_s=50.0, imu=False, car_state=False, camera_odometry=False)

    def step(segs):
      for evs in segs:
        for e in evs:
          if e.which() == 'clocks' and e.logMonoTime / 1e9 < spec.mono0_s + 130:
            e.clocks.wallTimeNanos = e.clocks.wallTimeNanos + int(30e9)
    rc, d = _fit(tmp_path, _write(tmp_path, spec, step))
    warn = [x for x in _checks(d, 'CLOCK_AGREEMENT') if x['status'] == 'WARN']
    assert warn and 'SYSTEM_CLOCK_STEP at mono=230.0' in warn[0]['summary']
    assert rc == 1

  def test_early_ntp_correction_is_info(self, tmp_path):
    spec = fx.DriveSpec(n_segments=3, seg_len_s=20.0, imu=False, car_state=False)

    def boot_wrong(segs):
      for evs in segs:
        for e in evs:
          if e.which() == 'clocks' and e.logMonoTime / 1e9 < spec.mono0_s + 15:
            e.clocks.wallTimeNanos = e.clocks.wallTimeNanos - int(3600e9)
    rc, d = _fit(tmp_path, _write(tmp_path, spec, boot_wrong))
    st = sorted(x['status'] for x in _checks(d, 'CLOCK_AGREEMENT'))
    assert st == ['INFO', 'PASS']
    info = next(x for x in _checks(d, 'CLOCK_AGREEMENT') if x['status'] == 'INFO')
    assert 'timed/NTP set the clock after boot' in info['summary']
    assert rc == 0

  def test_invalid_clocks_counted(self, tmp_path):
    spec = fx.DriveSpec(n_segments=3, seg_len_s=20.0, imu=False, car_state=False)

    def invalid(segs):
      for e in segs[1]:
        if e.which() == 'clocks':
          e.valid = False
    _, d = _fit(tmp_path, _write(tmp_path, spec, invalid))
    assert d['clock_comparison']['invalid_count'] == 2
    assert 'marked invalid' in _checks(d, 'CLOCK_AGREEMENT')[0]['summary']

  def test_initdata_only_offset(self, tmp_path):
    def init_off(segs):
      for evs in segs:
        for e in evs:
          if e.which() == 'initData':
            e.initData.wallTimeNanos = e.initData.wallTimeNanos + int(7200e9)
    rc, d = _fit(tmp_path, _write(tmp_path, fx.DriveSpec(), init_off))
    ic = _checks(d, 'INITDATA_WALLTIME')[0]
    assert ic['status'] == 'WARN'
    assert 'repeated in every segment' in ic['caveat']
    assert d['initdata_delta_s'] == pytest.approx(7200.1, abs=0.05)
    assert _checks(d, 'CLOCK_AGREEMENT')[0]['status'] == 'PASS'
    assert rc == 1

  def test_gnss_time_step_reported(self, tmp_path):
    spec = fx.DriveSpec()

    def jump(segs):
      for e, g in _gps(segs):
        if e.logMonoTime / 1e9 >= spec.mono0_s + 12:
          g.unixTimestampMillis = g.unixTimestampMillis + 5000
    rc, d = _fit(tmp_path, _write(tmp_path, spec, jump))
    flags = d['timebase']['flags']
    jumps = _checks(d, 'GNSS_TIME_JUMP')
    assert 'TIMEBASE_BREAK' in flags or jumps[0]['status'] == 'FAIL'
    assert _checks(d, 'TIMEBASE_BREAK')[0]['status'] == 'WARN'
    assert 'suspend' in _checks(d, 'TIMEBASE_BREAK')[0]['caveat']
    assert rc >= 1

  def test_short_gnss_glitch_fails(self, tmp_path):
    spec = fx.DriveSpec()

    def glitch(segs):
      for e, g in _gps(segs):
        t = e.logMonoTime / 1e9 - spec.mono0_s
        if 12.0 <= t < 12.2:  # two fixes: too short to be a timebase break
          g.unixTimestampMillis = g.unixTimestampMillis + 5000
    rc, d = _fit(tmp_path, _write(tmp_path, spec, glitch))
    assert 'TIMEBASE_BREAK' not in d['timebase']['flags']
    j = _checks(d, 'GNSS_TIME_JUMP')[0]
    assert j['status'] == 'FAIL'
    assert 'spoofing or a receiver reset' in j['summary']
    assert rc == 2

  def test_frames_csv_with_dropped_encode_rows(self, tmp_path):
    spec = fx.DriveSpec()
    dropped = set()

    def drop(segs):
      def pred(e):
        if e.which() == 'narrowRoadEncodeIdx' and e.narrowRoadEncodeIdx.segmentId in (3, 4, 50, 51, 52, 120, 199):
          dropped.add(int(e.narrowRoadEncodeIdx.segmentId))
          return True
        return False
      fx.drop_events(segs, 0, pred)
    fr = str(tmp_path / 'frames.csv')
    _fit(tmp_path, _write(tmp_path, spec), '--frames', fr)
    assert len(_read_csv(fr)) == 400
    fr2 = str(tmp_path / 'frames2.csv')
    _fit(tmp_path, _write(tmp_path, spec, drop, name='dropped'), '--frames', fr2)
    rows = _read_csv(fr2)
    assert len(dropped) == 7 and len(rows) == 393
    r = next(r for r in rows if r['seg_num'] == '1' and r['frame_idx'] == '0')
    assert float(r['utc_s']) == pytest.approx(spec.utc(spec.mono0_s + spec.seg_len_s) - spec.gps_latency_s, abs=0.005)
    assert not [x for x in rows if x['seg_num'] == '0' and int(x['frame_idx']) in dropped]

  def test_frames_csv_has_no_identifiers(self, tmp_path):
    spec = fx.DriveSpec()
    fr = str(tmp_path / 'frames.csv')
    _fit(tmp_path, _write(tmp_path, spec), '--frames', fr)
    data = open(fr).read()
    assert spec.dongle_id not in data and spec.vin not in data


# ---------------------------------------------------------------- UBX

def _nav_pvt(valid: int, t_acc: int = 25, flags2: int = 0xE0) -> bytes:
  p = bytearray(chrono.NAV_PVT_LEN)
  struct.pack_into('<IHBBBBBBIiBBBB', p, 0, 123456, 2026, 5, 28, 20, 26, 40, valid, t_acc, 0, 3, 1, flags2, 12)
  return bytes(p)


class TestUbx:
  def test_checksum_and_framer(self):
    m1 = chrono.ubx_pack(0x01, 0x07, _nav_pvt(0x07))
    m2 = chrono.ubx_pack(0x0A, 0x09, b'\x00' * 60)
    stream = b'\x00\x01garbage\xb5' + m1 + m2
    fr = chrono.UbxFramer()
    out = []
    for i in range(0, len(stream), 7):  # many small, arbitrary splits
      out += fr.feed(stream[i:i + 7])
    assert [(c, i) for c, i, _ in out] == [(0x01, 0x07), (0x0A, 0x09)]
    assert out[0][2] == _nav_pvt(0x07)
    assert fr.bad_checksum == 0

  def test_bad_checksum_skipped(self):
    m = bytearray(chrono.ubx_pack(0x01, 0x07, _nav_pvt(0x07)))
    m[20] ^= 0xFF
    good = chrono.ubx_pack(0x01, 0x07, _nav_pvt(0x00))
    fr = chrono.UbxFramer()
    out = fr.feed(bytes(m) + good)
    assert len(out) == 1 and fr.bad_checksum == 1
    ep = chrono.decode_nav_pvt(out[0][2])
    assert ep.valid == 0 and ep.t_acc_ns == 25 and ep.utc == '2026-05-28T20:26:40Z'

  def test_nav_pvt_validity_in_route(self, tmp_path):
    spec = fx.DriveSpec()
    m_ok = chrono.ubx_pack(0x01, 0x07, _nav_pvt(0x07, t_acc=20))
    m_bad = chrono.ubx_pack(0x01, 0x07, _nav_pvt(0x00, t_acc=40))
    blob = m_ok + m_bad
    cut = len(m_ok) + 30  # the second message is split across two events

    def add_raw(segs):
      for k, part in enumerate((blob[:cut], blob[cut:])):
        e = log.Event.new_message()
        e.logMonoTime = int((spec.mono0_s + 1 + k * 0.05) * 1e9)
        e.valid = True
        e.ubloxRaw = part
        _insert(segs[0], e)
    rc, d = _fit(tmp_path, _write(tmp_path, spec, add_raw))
    nav = d['nav_pvt']
    assert nav['n_epochs'] == 2 and nav['n_valid'] == 1
    assert nav['valid_fraction'] == pytest.approx(0.5)
    assert nav['median_t_acc_ns'] == pytest.approx(30)
    c = _checks(d, 'GNSS_TIME_VALIDITY')[0]
    assert c['status'] == 'WARN' and 'GNSS_TIME_UNCONFIRMED' in c['summary']
    assert 'GNSS_TIME_UNCONFIRMED' in d['timebase']['flags']
    assert rc == 1


# ---------------------------------------------------------------- when

@pytest.fixture(scope='module')
def route(tmp_path_factory):
  tmp = tmp_path_factory.mktemp('when')
  spec = fx.DriveSpec(bookmarks_s=(3.0, 12.5))
  root = str(tmp / 'r')
  fx.write_route(root, spec)
  tbp = str(tmp / 'tb.json')
  chrono.main(['fit', root, '-o', tbp])
  return root, spec, tbp


class TestWhen:
  def _line(self, capsys):
    return capsys.readouterr().out.strip()

  def test_frame(self, route, capsys):
    root, spec, _ = route
    assert chrono.main(['when', root, '--frame', '1:0']) == 0
    line = self._line(capsys)
    iso, rest = line.split(' ± ')
    assert timebase.parse_iso_utc(iso) == pytest.approx(spec.utc(110.0) - 0.1, abs=0.005)
    assert rest.startswith('0.20 s (gnss-ublox, 200 pairs)')

  def test_bookmark_with_timebase(self, route, capsys):
    root, spec, tbp = route
    assert chrono.main(['when', root, '--bookmark', '1', '--timebase', tbp]) == 0
    iso = self._line(capsys).split(' ± ')[0]
    assert timebase.parse_iso_utc(iso) == pytest.approx(spec.utc(spec.mono0_s + 12.5) - 0.1, abs=0.005)

  def test_mono(self, route, capsys):
    root, spec, tbp = route
    assert chrono.main(['when', root, '--mono', '105.0', '--timebase', tbp]) == 0
    iso = self._line(capsys).split(' ± ')[0]
    assert timebase.parse_iso_utc(iso) == pytest.approx(spec.utc(105.0) - 0.1, abs=0.005)

  def test_not_found(self, route):
    root, _, tbp = route
    assert chrono.main(['when', root, '--frame', '1:999']) == 2
    assert chrono.main(['when', root, '--frame', '7:0', '--timebase', tbp]) == 2
    assert chrono.main(['when', root, '--bookmark', '5', '--timebase', tbp]) == 2
    assert chrono.main(['when', root, '--mono', '100000', '--timebase', tbp]) == 2


# ---------------------------------------------------------------- sun

class TestSun:
  def test_spa_reference(self, tmp_path, capsys):
    # NREL SPA (Reda & Andreas 2004) example: 2003-10-17 12:30:30 MST, Golden CO: azimuth 194.34024, zenith 50.11162
    out = str(tmp_path / 'sun.json')
    rc = chrono.main(['sun', '--lat', '39.742476', '--lon', '-105.1786', '--utc', '2003-10-17T19:30:30Z', '--json', out])
    assert rc == 0
    d = json.load(open(out))
    assert d['sun_az_deg'] == pytest.approx(194.34024, abs=0.02)
    assert d['sun_el_deg'] == pytest.approx(90 - 50.11162, abs=0.02)
    assert d['day_phase'] == 'day'
    assert d['shadow_az_deg'] == pytest.approx(14.34, abs=0.02)
    assert d['shadow_length_ratio'] == pytest.approx(1 / np.tan(np.radians(39.888)), abs=0.002)
    assert d['limitations'] == chrono.LIMITATIONS
    assert 'shadow azimuth 14.3' in capsys.readouterr().out

  def test_needs_inputs(self):
    assert chrono.main(['sun', '--lat', '34']) == 2

  def _route_at(self, tmp_path, utc0, heading, lat=34.0, lon=-118.0):
    spec = fx.DriveSpec(utc0_s=utc0, heading_deg=heading, lat0=lat, lon0=lon, imu=False, car_state=False)
    return _write(tmp_path, spec), spec

  def test_noon_heading_east(self, tmp_path, capsys):
    noon = _solar_noon('2026-12-18', 34.0, -118.0)
    root, spec = self._route_at(tmp_path, noon - 10.0, 90.0)
    out = str(tmp_path / 'sun.json')
    assert chrono.main(['sun', root, '--frame', '1:0', '--json', out]) == 0
    d = json.load(open(out))
    assert d['sun_az_deg'] == pytest.approx(180, abs=1.0)
    assert d['rel_az_deg'] == pytest.approx(90 + np.degrees(spec.calib_yaw_rad), abs=2.0)
    assert d['in_view'] is False and d['sun_pixel'] is None
    assert d['shadow_side'] == 'left'
    assert d['camera']['calibrated'] is True
    assert d['camera']['azimuth_deg'] == pytest.approx(90 - np.degrees(spec.calib_yaw_rad), abs=1.0)
    assert d['time_uncertainty_s'] == pytest.approx(0.2)
    assert d['rel_az_sigma_deg'] >= d['camera']['azimuth_sigma_deg']
    for k in ('sun_az_spread_deg', 'sun_el_spread_deg', 'course_deg', 'course_sigma_deg', 'calibration', 'frame', 'timebase', 'inputs'):
      assert k in d
    assert 'shadows of vertical objects point to' in capsys.readouterr().out

  def test_low_sun_ahead_is_in_view(self, tmp_path):
    day0 = timebase.parse_iso_utc('2026-12-18T00:00:00Z')
    ts = np.arange(day0, day0 + 86400, 30.0)
    az, el = solar.sun_position(ts, 34.0, -118.0)
    k = int(np.argmin(np.abs(el - 3.0) + (az > 180) * 1000))  # morning, sun 3 deg up
    root, _ = self._route_at(tmp_path, float(ts[k]) - 10.0, float(az[k]))
    out = str(tmp_path / 'sun.json')
    assert chrono.main(['sun', root, '--frame', '1:0', '--json', out]) == 0
    d = json.load(open(out))
    assert d['in_view'] is True
    u, v = d['sun_pixel']
    m = d['camera']['model']
    assert u > m['width'] / 2  # calib yaw turns the camera left, so the sun sits right of centre
    assert v < m['height'] / 2  # above the horizon
    assert d['shadow_side'] == 'toward the camera'

  def test_shadow_side(self):
    assert chrono.shadow_side(10, 0) == 'away from the camera'
    assert chrono.shadow_side(180, 0) == 'toward the camera'
    assert chrono.shadow_side(90, 0) == 'right'
    assert chrono.shadow_side(270, 0) == 'left'
    assert chrono.shadow_side(5, 300) == 'right'


# ---------------------------------------------------------------- shadow-solve

class TestShadowSolve:
  def test_window_contains_truth(self, tmp_path, capsys):
    lat, lon = 48.8584, 2.2945
    t = timebase.parse_iso_utc('2026-06-21T15:00:00Z')
    saz, _ = solar.shadow(*solar.sun_position(t, lat, lon))
    out = str(tmp_path / 'ss.json')
    rc = chrono.main(['shadow-solve', '--lat', str(lat), '--lon', str(lon), '--date', '2026-06-21', '--shadow-az', f'{saz:.4f}',
                      '--tol', '3', '--json', out])
    assert rc == 0
    d = json.load(open(out))
    assert any(w['start_s'] <= t <= w['end_s'] for w in d['windows'])
    assert len(d['notes']) == 2
    text = capsys.readouterr().out
    assert 'morning and afternoon' in text and 'sloped ground' in text

  def test_no_window(self, capsys):
    # shadows never point south at 60N in June: that would need the sun in the north, above the horizon
    rc = chrono.main(['shadow-solve', '--lat', '60', '--lon', '10', '--date', '2026-06-21', '--shadow-az', '180', '--tol', '3'])
    assert rc == 1
    assert 'no window' in capsys.readouterr().out


# ---------------------------------------------------------------- exposure

def _set_exposure(gain, integ, segs_idx=None):
  def mutate(segs):
    for k, evs in enumerate(segs):
      if segs_idx is not None and k not in segs_idx:
        continue
      for e in evs:
        if e.which() == 'narrowRoadCameraState':
          e.narrowRoadCameraState.gain = gain
          e.narrowRoadCameraState.integLines = integ
  return mutate


class TestExposure:
  def _spec(self, utc0):
    return fx.DriveSpec(utc0_s=utc0, imu=False, car_state=False, camera_odometry=False)

  def test_normal_noon_no_flag(self, tmp_path):
    noon = _solar_noon('2026-06-21', 34.0, -118.0)
    root = _write(tmp_path, self._spec(noon))
    out = str(tmp_path / 'exp.csv')
    rc = chrono.main(['exposure', root, '--csv', out])
    rows = _read_csv(out)
    assert rc == 0
    assert list(rows[0].keys()) == chrono.EXPOSURE_HEADER
    assert len(rows) == 2 and all(r['flag'] == '' for r in rows)
    assert float(rows[0]['brightness_proxy']) == pytest.approx(np.log2(0.25 / 1600), abs=1e-3)
    assert rows[0]['day_phase'] == 'day' and float(rows[0]['sun_el']) > 70

  def test_night_exposure_at_noon(self, tmp_path):
    noon = _solar_noon('2026-06-21', 34.0, -118.0)
    root = _write(tmp_path, self._spec(noon), _set_exposure(16.0, 1600))
    out = str(tmp_path / 'exp.csv')
    js = str(tmp_path / 'exp.json')
    rc = chrono.main(['exposure', root, '--csv', out, '--json', js])
    rows = _read_csv(out)
    assert rc == 1
    assert any(r['flag'] == 'NIGHT_EXPOSURE_IN_DAYLIGHT' for r in rows)
    rep = json.load(open(js))
    c = [c for c in rep['checks'] if c['check_id'] == 'NIGHT_EXPOSURE_IN_DAYLIGHT']
    assert c and c[0]['status'] == 'WARN' and c[0]['caveat'] == chrono.EXPOSURE_CAVEAT

  def test_relative_dark_segment_at_noon(self, tmp_path):
    noon = _solar_noon('2026-06-21', 34.0, -118.0)
    spec = fx.DriveSpec(utc0_s=noon, n_segments=3, imu=False, car_state=False, camera_odometry=False)
    root = _write(tmp_path, spec, _set_exposure(4.0, 1600, {1}))  # 2 stops darker than the rest (e.g. a tunnel)
    out = str(tmp_path / 'exp.csv')
    assert chrono.main(['exposure', root, '--csv', out]) == 1
    assert [r['flag'] for r in _read_csv(out)] == ['', 'NIGHT_EXPOSURE_IN_DAYLIGHT', '']

  def test_day_exposure_at_night(self, tmp_path):
    noon = _solar_noon('2026-06-21', 34.0, -118.0)
    root = _write(tmp_path, self._spec(noon + 12 * 3600), _set_exposure(1.0, 10))
    out = str(tmp_path / 'exp.csv')
    assert chrono.main(['exposure', root, '--csv', out]) == 1
    rows = _read_csv(out)
    assert all(r['flag'] == 'DAY_EXPOSURE_AT_NIGHT' for r in rows)
    assert rows[0]['day_phase'] == 'night'

  def test_no_camera_states_skips(self, tmp_path):
    spec = fx.DriveSpec(camera_states=False, imu=False, car_state=False)
    assert chrono.main(['exposure', _write(tmp_path, spec)]) == 0


def test_main_is_executable():
  p = chrono.__file__
  assert os.access(p, os.X_OK)
  with open(p) as f:
    assert f.readline().startswith('#!/usr/bin/env python3')


# ---------------------------------------------------------------- adversarial review regressions

def _shift_gps_time(spec, pred, delta_ms):
  def mutate(segs):
    for e, g in _gps(segs):
      if pred(e.logMonoTime / 1e9 - spec.mono0_s):
        g.unixTimestampMillis = g.unixTimestampMillis + delta_ms
  return mutate


class TestReviewRegressions:
  def test_glitch_not_masked_by_unrelated_break(self, tmp_path):
    # a 2-fix +5 s glitch at 12 s and an unrelated persistent +3 s step at 25 s: the glitch must still FAIL
    spec = fx.DriveSpec(n_segments=3)

    def mutate(segs):
      _shift_gps_time(spec, lambda t: 12.0 <= t < 12.2, 5000)(segs)
      _shift_gps_time(spec, lambda t: t >= 25.0, 3000)(segs)
    rc, d = _fit(tmp_path, _write(tmp_path, spec, mutate))
    assert 'TIMEBASE_BREAK' in d['timebase']['flags']
    j = _checks(d, 'GNSS_TIME_JUMP')[0]
    assert j['status'] == 'FAIL' and 'jump(s)' in j['summary']
    assert rc == 2

  def test_forward_break_alone_is_warn(self, tmp_path):
    spec = fx.DriveSpec(n_segments=3)
    rc, d = _fit(tmp_path, _write(tmp_path, spec, _shift_gps_time(spec, lambda t: t >= 25.0, 3000)))
    assert _checks(d, 'GNSS_TIME_JUMP')[0]['status'] in ('PASS', 'WARN')
    assert rc == 1

  def test_backward_break_cannot_be_suspend(self, tmp_path):
    # GNSS UTC steps back 4 s with continuous mono: a suspend can only move (utc - mono) forward
    spec = fx.DriveSpec(n_segments=3)
    rc, d = _fit(tmp_path, _write(tmp_path, spec, _shift_gps_time(spec, lambda t: t >= 12.0, -4000)))
    j = _checks(d, 'GNSS_TIME_JUMP')[0]
    assert j['status'] == 'FAIL' and 'suspend cannot cause' in j['summary']
    assert j['evidence']['backward_breaks'][0]['jump_s'] == pytest.approx(-4.0, abs=0.01)
    # the wall clock did not follow the GNSS step: that is reported as such, not as a SYSTEM_CLOCK_STEP
    c = _checks(d, 'CLOCK_AGREEMENT')
    assert any(x['status'] == 'INFO' and 'mirrors the TIMEBASE_BREAK' in x['summary'] for x in c)
    assert not any('SYSTEM_CLOCK_STEP' in x['summary'] for x in c)
    assert rc == 2

  def test_implausible_gnss_time_ignored(self, tmp_path):
    spec = fx.DriveSpec()

    def garbage(segs):
      for e, g in _gps(segs):
        if e.logMonoTime / 1e9 - spec.mono0_s < 0.5:
          g.unixTimestampMillis = 315_964_800_000 + 1000  # GPS epoch 1980: unresolved receiver time
    rc, d = _fit(tmp_path, _write(tmp_path, spec, garbage))
    assert rc == 1
    c = _checks(d, 'GNSS_TIME_IMPLAUSIBLE')
    assert c and c[0]['status'] == 'WARN' and c[0]['evidence']['n_dropped'] == 5
    assert 'TIMEBASE_BREAK' not in d['timebase']['flags']
    assert _checks(d, 'GNSS_TIME_JUMP')[0]['status'] == 'PASS'
    assert d['timebase']['uncertainty_s'] == pytest.approx(0.2)

  def test_summary_matches_check_after_ntp_correction(self, tmp_path, capsys):
    spec = fx.DriveSpec(n_segments=3, seg_len_s=20.0, imu=False, car_state=False)

    def boot_wrong(segs):
      for evs in segs:
        for e in evs:
          if e.which() == 'clocks' and e.logMonoTime / 1e9 < spec.mono0_s + 15:
            e.clocks.wallTimeNanos = e.clocks.wallTimeNanos - int(3600e9)
    _fit(tmp_path, _write(tmp_path, spec, boot_wrong))
    out = capsys.readouterr().out
    assert 'system clock agreed within 0.1 s' in out and 'off by' not in out.split('UTC fit from')[1]

  def test_clock_pass_is_not_independent(self, tmp_path):
    _, d = _fit(tmp_path, _write(tmp_path, fx.DriveSpec()))
    assert 'not independent' in _checks(d, 'CLOCK_AGREEMENT')[0]['caveat']
    assert any('timed' in x for x in d['limitations'])

  def test_bad_and_foreign_timebase(self, tmp_path, capsys):
    spec = fx.DriveSpec()
    root = _write(tmp_path, spec)
    bad = tmp_path / 'bad.json'
    bad.write_text('{"x": 1}')
    assert chrono.main(['when', root, '--frame', '0:0', '--timebase', str(bad)]) == 2
    assert 'not a chrono timebase.json' in capsys.readouterr().err
    other = fx.DriveSpec(route_id='0000002b--fedcba4321', seed=1)
    oroot = _write(tmp_path, other, name='other')
    tbp = str(tmp_path / 'other_tb.json')
    assert chrono.main(['fit', oroot, '-o', tbp]) == 0
    capsys.readouterr()
    assert chrono.main(['when', root, '--frame', '0:0', '--timebase', tbp]) == 0
    assert 'fitted on different log files' in capsys.readouterr().err
    assert chrono.main(['when', oroot, '--frame', '0:0', '--timebase', tbp]) == 0
    assert 'fitted on different log files' not in capsys.readouterr().err

  def test_when_extrapolation_noted(self, tmp_path, capsys):
    spec = fx.DriveSpec()
    root = _write(tmp_path, spec)
    assert chrono.main(['when', root, '--mono', str(spec.end_mono_s + 30)]) == 0
    assert 'extrapolated' in capsys.readouterr().err

  @pytest.mark.parametrize('argv', [
    ['sun', '--lat', 'nan', '--lon', '0', '--utc', '2026-01-01T00:00:00Z'],
    ['sun', '--lat', '95', '--lon', '0', '--utc', '2026-01-01T00:00:00Z'],
    ['sun', '--lat', '10', '--lon', '0', '--utc', '2026-01-01T00:00:00Z', '--utc-uncertainty', '-1'],
    ['shadow-solve', '--lat', '34', '--lon', '0', '--date', '2026-06-01', '--shadow-az', '10', '--tol', '-1'],
    ['shadow-solve', '--lat', '34', '--lon', '200', '--date', '2026-06-01', '--shadow-az', '10'],
    ['shadow-solve', '--lat', '34', '--lon', '0', '--date', '2026-13-01', '--shadow-az', '10'],
  ])
  def test_invalid_inputs_exit_2(self, argv):
    assert chrono.main(argv) == 2

  def test_explicit_sun_below_horizon_no_shadow_claim(self, capsys):
    assert chrono.main(['sun', '--lat', '34', '--lon', '-118', '--utc', '2026-06-21T08:00:00Z']) == 0
    out = capsys.readouterr().out
    assert 'no usable direct-sun shadows' in out and 'length/height' not in out

  def test_route_sun_at_night(self, tmp_path, capsys):
    noon = _solar_noon('2026-06-21', 34.0, -118.0)
    spec = fx.DriveSpec(utc0_s=noon + 12 * 3600, heading_deg=0.0, imu=False, car_state=False)
    root = _write(tmp_path, spec)
    out = str(tmp_path / 'sun.json')
    assert chrono.main(['sun', root, '--frame', '1:0', '--json', out]) == 0
    d = json.load(open(out))
    assert d['sun_el_deg'] < -10
    assert d['in_view'] is False and d['sun_pixel'] is None and d['shadow_side'] is None
    assert 'below the horizon' in d['note']
    assert 'shadows of vertical objects' not in capsys.readouterr().out

  def test_shadow_window_not_cut_at_utc_midnight(self, tmp_path):
    # west of Greenwich the local afternoon crosses 00:00Z; the window must keep its true end on the next UTC day
    lat, lon = 34.0, -118.0
    t = timebase.parse_iso_utc('2026-06-21T23:58:00Z')
    saz, _ = solar.shadow(*solar.sun_position(t, lat, lon))
    out = str(tmp_path / 'ss.json')
    assert chrono.main(['shadow-solve', '--lat', str(lat), '--lon', str(lon), '--date', '2026-06-21', '--shadow-az', f'{saz:.4f}',
                        '--tol', '3', '--json', out]) == 0
    w = [w for w in json.load(open(out))['windows'] if w['start_s'] <= t <= w['end_s']]
    assert w and w[0]['end_s'] > timebase.parse_iso_utc('2026-06-22T00:00:00Z') + 60

  def test_camera_offsets_exact_projection(self):
    # on the optical axis the simple rule holds
    az, el = chrono.camera_offsets(0.0, 5.0, 1.0)
    assert az == pytest.approx(0.0) and el == pytest.approx(6.0)
    # off axis: compare with an independent rotation-matrix projection
    ra, e, p = 30.0, 10.0, 2.0
    v = np.array([np.cos(np.radians(e)) * np.sin(np.radians(ra)), np.sin(np.radians(e)), np.cos(np.radians(e)) * np.cos(np.radians(ra))])
    c, s = np.cos(np.radians(p)), np.sin(np.radians(p))
    rot = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])  # camera pitched down by p, rows: right, up, forward
    x, y, z = rot @ v
    az, el = chrono.camera_offsets(ra, e, p)
    assert np.tan(np.radians(az)) == pytest.approx(x / z, rel=1e-9)
    assert np.tan(np.radians(el)) == pytest.approx(y / z, rel=1e-9)
    assert el > e + p + 1.0  # the separable approximation would be off by over a degree here
    assert chrono.camera_offsets(120.0, 5.0, 1.0) is None

  def test_exposure_ignores_zero_gain(self, tmp_path):
    noon = _solar_noon('2026-06-21', 34.0, -118.0)
    spec = fx.DriveSpec(utc0_s=noon, imu=False, car_state=False, camera_odometry=False)

    def zero_some(segs):
      for k, e in enumerate(x for x in segs[0] if x.which() == 'narrowRoadCameraState'):
        if k % 2 == 0:
          e.narrowRoadCameraState.gain = 0.0
    root = _write(tmp_path, spec, zero_some)
    out = str(tmp_path / 'exp.csv')
    assert chrono.main(['exposure', root, '--csv', out]) == 0
    rows = _read_csv(out)
    assert float(rows[0]['brightness_proxy']) == pytest.approx(np.log2(0.25 / 1600), abs=1e-3)
    assert float(rows[0]['median_gain']) == pytest.approx(2.0)
