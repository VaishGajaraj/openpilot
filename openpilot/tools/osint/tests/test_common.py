"""Shared-library tests, all on real recordings (common/realdata.py, tests/conftest.py).

Recordings used:
- comma2k19: segment 40 of b0c9d2329ad1606b|2018-08-02--08-34-47, San Francisco, 2 August 2018 (2018 EON log format).
- CI drives A and B: process-replay outputs of two real January 2021 San Diego drives (u-blox GPS, carState, carParams
  with the real VIN, deviceMotion, calibration). No initData, sentinels or video: not used for log-structure checks.
- model replay: real modelV2 / cameraOdometry (no GPS).
Tamper tests change copies of these recordings the way a forger or spoofer would. Pure-math tests check published
reference values, cited next to each.
"""
import bz2
import hashlib
import json
import math
import os
import shutil
import subprocess
from dataclasses import asdict, replace
from datetime import datetime, timedelta, UTC

import numpy as np
import pytest
import zstandard

from openpilot.cereal import log
from openpilot.tools.lib.logreader import LogReader
from openpilot.tools.osint.common import camera, evidence, export, frames, geo, gnss, logio, privacy, realdata, segments, solar, timebase
from openpilot.tools.osint.common.report import Check, Report, Status

HAVE_FFMPEG = shutil.which('ffmpeg') is not None and shutil.which('ffprobe') is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason='ffmpeg/ffprobe not installed')

C2K19_DONGLE = realdata.C2K19_ROUTE.split('|')[0]                # b0c9d2329ad1606b
C2K19_ROUTE_ID = realdata.C2K19_ROUTE.split('|')[1]              # 2018-08-02--08-34-47
C2K19_SEG = realdata.C2K19_SEGMENT
C2K19_DIR = f'{realdata.C2K19_ROUTE}--{C2K19_SEG}'
A_DIR, B_DIR = realdata.ci_segment_dir('A'), realdata.ci_segment_dir('B')
A_ROUTE, B_ROUTE = A_DIR.rsplit('--', 1)[0], B_DIR.rsplit('--', 1)[0]
# the VINs in the real carParams of drives A and B
VIN_A, VIN_B = 'JTDKBRFU4H3043834', '5NPEH4J23LH042014'


# ---------------------------------------------------------------- shared real drives (read-only)

@pytest.fixture(scope='module')
def c2k19(_c2k19_master):
  return logio.load_drive(segments.resolve_inputs([str(_c2k19_master)]))


@pytest.fixture(scope='module')
def drive_a(_ci_masters):
  return logio.load_drive(segments.resolve_inputs([str(_ci_masters['A'])]))


@pytest.fixture(scope='module')
def drive_b(_ci_masters):
  return logio.load_drive(segments.resolve_inputs([str(_ci_masters['B'])]))


def _rlog(root, seg_dir, name='rlog.zst'):
  return os.path.join(str(root), seg_dir, name)


def _gps_fixes(events, service='gpsLocationExternal'):
  return [gnss.normalize(service, e.logMonoTime, getattr(e, service)) for e in events if e.which() == service]


def _course_rate(fixes, grid):
  """GNSS course rate (rad/s, positive = turning right) over 1 s chords, from fixes moving faster than 3 m/s."""
  mv = [f for f in fixes if f.has_fix and f.speed > 3.0]
  t = np.array([f.mono_s for f in mv])
  c = np.radians(geo.unwrap_deg([f.course_deg for f in mv]))
  return np.interp(grid + 0.5, t, c) - np.interp(grid - 0.5, t, c)


# ---------------------------------------------------------------- segments (real files in every layout)

class TestSegments:
  def test_connect_layout(self, c2k19_route):
    # comma2k19 ships as '<dongle>|<route>/<seg>/'; realdata lays it out as connect '<dongle>|<route>--<seg>'
    rs = segments.discover(str(c2k19_route))
    assert len(rs) == 1
    r = rs[0]
    assert r.route_id == C2K19_ROUTE_ID and r.missing == []
    assert [s.seg_num for s in r.segments] == [C2K19_SEG]
    assert set(r.segment(C2K19_SEG).files) == {'rlog', 'fcamera'}
    assert r.segment(C2K19_SEG).files['rlog'].endswith('rlog.bz2')
    assert r.segments[0].dongle_hint == C2K19_DONGLE
    assert r.segment(0) is None
    # '_' separator, as connect downloads on file systems that refuse '|'
    os.rename(c2k19_route / C2K19_DIR, c2k19_route / C2K19_DIR.replace('|', '_'))
    r = segments.discover(str(c2k19_route))[0]
    assert r.route_id == C2K19_ROUTE_ID and r.segments[0].dongle_hint == C2K19_DONGLE

  def test_nested_layouts(self, c2k19_route, tmp_path):
    src = c2k19_route / C2K19_DIR
    # '<dongle>/<route>--<seg>/' (device folder copied under its dongle id)
    a = tmp_path / 'a' / C2K19_DONGLE / f'{C2K19_ROUTE_ID}--{C2K19_SEG}'
    shutil.copytree(src, a)
    r = segments.discover(str(tmp_path / 'a'))[0]
    assert r.route_id == C2K19_ROUTE_ID and r.segments[0].dongle_hint == C2K19_DONGLE and set(r.segments[0].files) == {'rlog', 'fcamera'}
    # '<dongle>/<route>/<seg>/' (the comma2k19 layout itself)
    b = tmp_path / 'b' / C2K19_DONGLE / C2K19_ROUTE_ID / str(C2K19_SEG)
    shutil.move(str(src), str(b))
    r = segments.discover(str(tmp_path / 'b'))[0]
    assert r.route_id == C2K19_ROUTE_ID and r.segments[0].seg_num == C2K19_SEG and r.segments[0].dongle_hint == C2K19_DONGLE

  def test_flat_files(self, c2k19_route, tmp_path):
    flat = tmp_path / 'flat'
    flat.mkdir()
    for name in ('rlog.bz2', 'fcamera.hevc'):
      os.rename(c2k19_route / C2K19_DIR / name, flat / f'{C2K19_DONGLE}_{C2K19_ROUTE_ID}--{C2K19_SEG}--{name}')
    r = segments.discover(str(flat))[0]
    assert r.route_id == C2K19_ROUTE_ID and [s.seg_num for s in r.segments] == [C2K19_SEG]
    assert set(r.segments[0].files) == {'rlog', 'fcamera'} and r.segments[0].dongle_hint == C2K19_DONGLE
    d = logio.load_drive(r, services={'gps'})
    assert len(d.gps) == 579

  def test_device_layout_missing_and_locks(self, ci_route_a, ci_route_b, tmp_path):
    # a forger deletes segment 1 of drive B and renames a segment of drive A in as segment 2
    root = tmp_path / 'realdata'
    shutil.copytree(ci_route_b / B_DIR, root / B_DIR)
    shutil.copytree(ci_route_a / A_DIR, root / f'{B_ROUTE}--2')
    # loggerd marks a segment it is still writing with an empty '<file>.lock'
    (root / f'{B_ROUTE}--2' / 'rlog.lock').write_bytes(b'')
    r = segments.discover(str(root))[0]
    assert r.route_id == B_ROUTE and [s.seg_num for s in r.segments] == [0, 2] and r.missing == [1]
    assert r.segment(2).locks and r.segment(2).locks[0].endswith('rlog.lock') and not r.segment(0).locks
    assert r.segment(0).dongle_hint is None

  def test_role_priority_and_qlog_fallback(self, ci_route_a):
    seg = ci_route_a / A_DIR
    (seg / 'rlog').write_bytes(realdata.raw_log_bytes(seg / 'rlog.zst'))  # the same real log, uncompressed
    r = segments.discover(str(ci_route_a))[0]
    assert r.segments[0].files['rlog'].endswith('rlog.zst')
    (seg / 'rlog').unlink()
    os.rename(seg / 'rlog.zst', seg / 'qlog.zst')
    r = segments.discover(str(ci_route_a))[0]
    assert set(r.segments[0].files) == {'qlog'}
    assert r.log_paths('rlog')[0][1].endswith('qlog.zst')
    d = logio.load_drive(r, services={'gps'})
    assert d.log_kinds == {'qlog'} and len(d.gps) == 598

  def test_resolve_inputs(self, ci_route_a, c2k19_route, tmp_path):
    root = tmp_path / 'mixed'
    shutil.copytree(ci_route_a, root, dirs_exist_ok=True)
    shutil.copytree(c2k19_route, root, dirs_exist_ok=True)
    with pytest.raises(ValueError, match='several routes') as ei:
      segments.resolve_inputs([str(root)])
    assert A_ROUTE in str(ei.value) and C2K19_ROUTE_ID in str(ei.value)
    r = segments.resolve_inputs([str(root)], route_id=A_ROUTE)
    assert r.route_id == A_ROUTE and len(r.segments) == 1
    with pytest.raises(ValueError, match='not found'):
      segments.resolve_inputs([str(root)], route_id='2000-01-01--00-00-00')
    r = segments.resolve_inputs([str(root / C2K19_DIR)])
    assert r.route_id == C2K19_ROUTE_ID and [s.seg_num for s in r.segments] == [C2K19_SEG]
    r = segments.resolve_inputs([str(root / C2K19_DIR / 'rlog.bz2'), str(root / C2K19_DIR / 'fcamera.hevc')])
    assert r.route_id == C2K19_ROUTE_ID and set(r.segments[0].files) == {'rlog', 'fcamera'}
    # loose files without any route naming become route 'local', numbered in the order given
    loose = tmp_path / 'loose'
    loose.mkdir()
    shutil.copy(root / A_DIR / 'rlog.zst', loose / 'a.rlog')
    shutil.copy(root / C2K19_DIR / 'rlog.bz2', loose / 'b.rlog')
    r = segments.resolve_inputs([str(loose / 'a.rlog'), str(loose / 'b.rlog')])
    assert r.route_id == 'local' and [s.seg_num for s in r.segments] == [0, 1]
    with pytest.raises(ValueError, match='no openpilot segments'):
      segments.resolve_inputs([str(loose)])
    with pytest.raises(ValueError):
      segments.resolve_inputs([])


# ---------------------------------------------------------------- logio: strict reading of real files

class TestReadLog:
  @pytest.mark.parametrize('key,comp', [('c2k19/rlog', 'bz2'), ('ciA/ubloxd', 'zstd'), ('model/vff2', 'zstd')])
  def test_matches_logreader(self, real_files, key, comp):
    p = str(real_files(key))
    lr = list(LogReader(p))
    rr = logio.read_log(p)
    assert rr.compression == comp and not rr.truncated and rr.parse_error is None
    assert rr.events_parsed == len(lr) > 100
    assert [e.logMonoTime for e in lr] == [e.logMonoTime for e in rr.events]

  @pytest.mark.parametrize('key,name', [('c2k19/rlog', 'rlog.bz2'), ('ciA/ubloxd', 'rlog.zst')])
  def test_truncated(self, real_files, tmp_path, key, name):
    full = logio.read_log(str(real_files(key))).events_parsed
    p = tmp_path / name
    shutil.copy(real_files(key), p)
    realdata.truncate_file(p, 0.5)
    rr = logio.read_log(str(p))
    assert rr.truncated and not rr.decompress_complete
    # everything before the cut is kept: about half the events (the compression ratio is not constant)
    assert 0.2 * full < rr.events_parsed < 0.8 * full

  def test_raw_and_partial_message(self, real_files, tmp_path):
    dat = realdata.raw_log_bytes(real_files('ciA/ubloxd'))
    n = logio.read_log(str(real_files('ciA/ubloxd'))).events_parsed
    p = tmp_path / 'x.rlog'
    p.write_bytes(dat)
    rr = logio.read_log(str(p))
    assert rr.compression == 'raw' and not rr.truncated and rr.events_parsed == n
    p.write_bytes(dat[:-7])  # power cut mid-write: the last message is incomplete
    rr = logio.read_log(str(p))
    assert rr.truncated and not rr.parse_complete and rr.parse_error and rr.events_parsed == n - 1

  def test_multiframe_zstd_and_multistream_bz2(self, real_files, tmp_path):
    evs = realdata.load_events(real_files('ciA/ubloxd'))
    half = len(evs) // 2
    a, b = realdata.events_bytes(evs[:half]), realdata.events_bytes(evs[half:])
    c = zstandard.ZstdCompressor(level=3)
    p = tmp_path / 'rlog.zst'
    p.write_bytes(c.compress(a) + c.compress(b))
    rr = logio.read_log(str(p))
    assert rr.decompress_complete and not rr.truncated and rr.events_parsed == len(evs)
    p = tmp_path / 'rlog.bz2'
    p.write_bytes(bz2.compress(a) + bz2.compress(b))
    rr = logio.read_log(str(p))
    assert rr.compression == 'bz2' and not rr.truncated and rr.events_parsed == len(evs)

  def test_empty_and_flipped(self, real_files, tmp_path):
    p = tmp_path / 'rlog.zst'
    shutil.copy(real_files('ciA/ubloxd'), p)
    realdata.truncate_file(p, 0.0)
    rr = logio.read_log(str(p))
    assert rr.events_parsed == 0 and rr.bytes_total == 0 and not rr.truncated
    shutil.copy(real_files('c2k19/rlog'), p.with_name('rlog.bz2'))
    realdata.flip_byte(p.with_name('rlog.bz2'), os.path.getsize(p.with_name('rlog.bz2')) // 2)
    rr = logio.read_log(str(p.with_name('rlog.bz2')))
    assert rr.truncated and rr.decompress_error and rr.events_parsed > 0


# ---------------------------------------------------------------- logio: extraction from real drives

class TestLoadDrive:
  def test_c2k19_legacy(self, c2k19):
    d = c2k19
    s = d.segments[0]
    assert s.legacy and s.init is None and d.init is None and d.device_type is None and d.sensor is None
    assert s.sentinels.first_which == 'sensorEventsDEPRECATED' and s.sentinels.start_type is None and s.sentinels.end_type is None
    assert s.read.events == []  # dropped unless keep_events
    # GPS: u-blox at 10 Hz never logged hasFix/flags; judged by evidence instead of falling back to 1 Hz Android GPS
    assert d.gps_service == 'gpsLocationExternal' and d.gps_fix_basis == 'evidence'
    assert len(d.gps) == 579 and all(f.has_fix and f.source == 'ublox' for f in d.gps)
    assert all(a.mono_s <= b.mono_s for a, b in zip(d.gps, d.gps[1:], strict=False))
    assert len(d.gps_by_service['gpsLocation']) == 30 and all(f.source == 'android' for f in d.gps_by_service['gpsLocation'])
    assert any('never logged its fix flag' in n for n in d.notes)
    # EncodeIdx: three encoders in one service, every event logged twice
    assert d.encode_duplicates == {'narrowRoadEncodeIdx': 1827}
    enc = d.encode['narrowRoadEncodeIdx']
    assert len(enc) == 1927 and {e.enc_type for e in enc} == {'fullHEVC', 'frontDEPRECATED', 'fullLosslessClipDEPRECATED'}
    road = [e for e in enc if e.enc_type == 'fullHEVC']
    assert len(road) == 1200 and all(e.ts_sof == 0 and e.flags == 0 and e.length == 0 for e in road)
    assert all(e.cam_ts_eof > 0 for e in road) and all(e.cam_ts_eof == 0 for e in enc if e.enc_type != 'fullHEVC')
    # each encoder is in order; only their interleaving steps back, which is not a backstep
    assert s.mono_backsteps == []
    assert len(d.clocks) == 60 and all(c.valid for c in d.clocks)
    assert len(d.car) == 6000 and len(d.camera_states) == 1200
    assert d.calib == []  # 2018 calibration has no rpyCalib
    assert d.car_vin is None and d.bookmarks == [] and d.vo == [] and d.motion == []

  def test_ci_drive_a(self, drive_a):
    d = drive_a
    assert not d.segments[0].legacy and d.init is None
    assert d.gps_service == 'gpsLocationExternal' and d.gps_fix_basis == 'flag' and len(d.gps) == 598 and all(f.has_fix for f in d.gps)
    assert d.car_vin == VIN_A
    assert len(d.car) == 6019 and len(d.motion) == 1200 and len(d.calib) == 241
    c = d.calib[-1]
    assert c.status == 'calibrated' and c.height_m == pytest.approx(1.2088, abs=1e-3)
    assert abs(c.rpy[1]) < 0.05 and abs(c.rpy[2]) < 0.05  # a camera mounted within 3 degrees of straight ahead
    hw = [h for h in d.gnss_health if h.jam_ind is not None]
    assert len(hw) == 61 and all(h.a_status == 'ok' and h.agc_cnt == 234 for h in hw)
    assert max(h.jam_ind for h in hw) < 50  # u-blox jamInd 0-255; real jamming reads far higher
    cno = [h for h in d.gnss_health if h.cno]
    assert len(cno) == 602 and 25 < np.median([np.median(h.cno) for h in cno]) < 45
    assert d.notes == [] and d.encode == {} and d.encode_duplicates == {}

  def test_ci_drive_b_no_fix_start(self, drive_b):
    d = drive_b
    assert d.car_vin == VIN_B and d.gps_fix_basis == 'flag'
    assert len(d.gps) == 600 and sum(f.has_fix for f in d.gps) == 157
    t0 = d.gps[0].mono_s
    first = next(f for f in d.gps if f.has_fix)
    assert 30 < first.mono_s - t0 < 40  # the receiver acquired its first fix 33.7 s into the segment
    assert all(not f.has_fix for f in d.gps if f.mono_s < first.mono_s)
    assert max(f.h_acc_m for f in d.gps if f.mono_s - t0 < 20) == pytest.approx(4294967.5)

  def test_no_fix_without_flags(self, ci_route_b):
    # drive B cut to the 33 s before its receiver's first fix, with the fix flags stripped as a 2018 logger would:
    # the evidence (no position, 4.3e6 m accuracy, then 3 satellites and ~255 m vertical accuracy) still says no fix
    p = ci_route_b / B_DIR / 'rlog.zst'
    evs = realdata.load_events(p)
    first_fix = next(e.logMonoTime for e in evs if e.which() == 'gpsLocationExternal' and e.gpsLocationExternal.hasFix)
    evs = realdata.drop_events(evs, lambda e: e.which() == 'gpsLocationExternal' and e.logMonoTime >= first_fix)
    assert realdata.strip_gps_fix_flags(evs) > 300
    realdata.write_events(p, evs)
    d = logio.load_drive(segments.resolve_inputs([str(ci_route_b)]))
    assert d.gps_fix_basis == 'evidence' and len(d.gps) > 300 and not any(f.has_fix for f in d.gps)
    assert any('0 of' in n for n in d.notes)
    assert timebase.fit_timebase(d.gps).source == 'none' and gnss.filter_fixes(d.gps)[0] == []

  def test_services_and_keep_events(self, _ci_masters):
    r = segments.resolve_inputs([str(_ci_masters['A'])])
    d = logio.load_drive(r, services={'gps'}, keep_events=True)
    assert len(d.gps) == 598 and not d.car and not d.encode and not d.motion and not d.gnss_health
    assert d.segments[0].read.events and d.segments[0].service_counts['carState'] == 6019
    d = logio.load_drive(r, services=set())
    assert d.gps == [] and d.car_vin == VIN_A  # carParams is always read (identifier guard)

  def test_backsteps_in_tampered_copy(self, tmp_path, c2k19_route):
    # moving one event back in time is what an edit that re-sorts by hand leaves behind
    p = c2k19_route / C2K19_DIR / 'rlog.bz2'
    evs = realdata.load_events(p)
    cs = [e for e in evs if e.which() == 'carState']
    cs[100].logMonoTime = cs[50].logMonoTime
    road = [e for e in evs if e.which() == 'narrowRoadEncodeIdx' and str(e.narrowRoadEncodeIdx.type) == 'fullHEVC']
    road[600].logMonoTime = road[500].logMonoTime
    realdata.write_events(p, evs)
    d = logio.load_drive(segments.resolve_inputs([str(c2k19_route)]))
    services = [w for _, w, _ in d.segments[0].mono_backsteps]
    assert services.count('carState') == 1 and services.count('narrowRoadEncodeIdx') >= 1
    back = {w: dt for _, w, dt in d.segments[0].mono_backsteps}
    assert back['carState'] == pytest.approx(50 * 0.01, abs=0.01)  # carState runs at 100 Hz

  def test_yaw_sign_device_motion(self, drive_a):
    # device frame z is down: a right turn (course increasing) is a positive yaw rate
    grid = np.arange(drive_a.gps[0].mono_s + 1, drive_a.gps[-1].mono_s - 1, 0.1)
    rate = _course_rate(drive_a.gps, grid)
    mo = np.array([(m.mono / 1e9, m.yaw_rate) for m in drive_a.motion])
    z = np.interp(grid, mo[:, 0], mo[:, 1])
    assert np.degrees(np.ptp(rate)) > 2.5  # drive A curves enough to test the sign
    assert np.corrcoef(z, rate)[0, 1] > 0.9
    assert np.polyfit(rate, z, 1)[0] == pytest.approx(1.0, abs=0.15)

  def test_legacy_imu(self, c2k19):
    d = c2k19
    assert len(d.accel) == 6256 and len(d.gyro) == 6256  # ~104 Hz for 60 s; one gyro stream, not two
    assert any('sensorEventsDEPRECATED' in n for n in d.notes)
    a = np.array([(s.x, s.y, s.z) for s in d.accel])
    # at speed on a level road the specific force is ~1 g upward, i.e. negative z in the z-down device frame
    assert a[:, 2].mean() < -9.3 and 9.5 < np.linalg.norm(a.mean(0)) < 10.1
    # gyro: Android's own bias estimate removed (raw yaw bias was 0.068 rad/s), and its z axis tracks the car's
    # yaw-rate sensor, which uses the opposite (left-positive) sign
    g = np.array([(s.mono / 1e9, s.z) for s in d.gyro])
    assert abs(g[:, 1].mean()) < 0.005
    c = np.array([(s.mono / 1e9, s.yaw_rate) for s in d.car])
    grid = np.arange(c[0, 0] + 1, c[-1, 0] - 1, 0.05)
    assert np.corrcoef(np.interp(grid, g[:, 0], g[:, 1]), -np.interp(grid, c[:, 0], c[:, 1]))[0, 1] > 0.6
    # accel x is forward: it tracks GNSS acceleration (1 s chords, 1 s moving average of the accelerometer)
    t = np.array([f.mono_s for f in d.gps])
    v = np.array([f.speed for f in d.gps])
    grid = np.arange(t[0] + 1, t[-1] - 1, 0.1)
    dv = np.interp(grid + 0.5, t, v) - np.interp(grid - 0.5, t, v)
    ax = np.convolve(np.interp(grid, np.array([s.mono / 1e9 for s in d.accel]), a[:, 0]), np.ones(10) / 10, 'same')
    assert np.corrcoef(ax, dv)[0, 1] > 0.7

  def test_legacy_gnss_health(self, c2k19):
    ub = [h for h in c2k19.gnss_health if h.source == 'ublox']
    qc = [h for h in c2k19.gnss_health if h.source == 'qcom']
    assert len(ub) == 600 and len(qc) == 120
    # u-blox RXM-RAWX C/N0 with a roof antenna in open sky: ~43 dB-Hz median
    assert 38 < np.median([np.median(h.cno) for h in ub]) < 48
    assert all(h.jam_ind is None for h in ub)  # no MON-HW in 2018 logs

  def test_visual_odometry(self, model_events, tmp_path):
    realdata.write_events(tmp_path / '0000002a--abcdef1234--0' / 'rlog.zst', model_events)
    d = logio.load_drive(segments.resolve_inputs([str(tmp_path)]))
    assert len(d.vo) == 400 and d.gps == [] and d.gps_service is None
    vo = np.array([(v.mono, v.trans_x, v.rot_z) for v in d.vo])
    m = np.array([(e.logMonoTime, e.modelV2.velocity.x[0], e.modelV2.orientationRate.z[0]) for e in model_events if e.which() == 'modelV2'])
    # cameraOdometry trans (m/s forward) and rot z agree with the same model's own plan
    assert np.median(vo[:, 1]) == pytest.approx(np.median(m[:, 1]), rel=0.05)
    assert np.corrcoef(vo[:, 2], np.interp(vo[:, 0], m[:, 0], m[:, 2]))[0, 1] > 0.85


# ---------------------------------------------------------------- gnss

class TestGnss:
  def test_normalize_real_sources(self, real_files):
    a = _gps_fixes(realdata.load_events(real_files('ciA/ubloxd')))
    f = a[0]
    assert f.source == 'ublox' and f.has_fix and f.fix_basis == 'flag'
    assert f.h_acc_m == pytest.approx(0.446, abs=1e-3) and f.v_acc_m == pytest.approx(0.889, abs=1e-3) and f.sats == 18
    assert f.utc_ms == 1609809984999 and f.course_acc_deg == pytest.approx(0.287, abs=1e-3) and gnss.usable(f)
    b = _gps_fixes(realdata.load_events(real_files('ciB/ubloxd')))
    assert b[0].lat == 0 and b[0].sats is None and not b[0].has_fix and not gnss.usable(b[0])
    assert not gnss.usable(replace(a[0], lat=0.0, lon=0.0)) and not gnss.usable(replace(a[0], h_acc_m=80.0))
    evs = realdata.load_events(real_files('c2k19/rlog'))
    ub = _gps_fixes(evs)
    assert all(not f.has_fix and f.fix_basis == 'flag' and f.sats is None for f in ub)  # before the stream is judged
    an = _gps_fixes(evs, 'gpsLocation')
    # Android location: flags are HAS_* bits (63), not a fix status; accuracy in metres; UTC in whole seconds
    assert all(f.source == 'android' and f.fix_basis == 'evidence' and f.has_fix for f in an)
    assert {f.h_acc_m for f in an} <= {10.0, 11.0} and all(f.utc_ms % 1000 == 0 for f in an) and all(f.v_acc_m is None for f in an)

  @pytest.mark.parametrize('which', ['A', 'B'])
  def test_evidence_agrees_with_receiver_flag(self, real_files, which):
    # strip the fix flags as the 2018 ubloxd did, then judge by evidence: it must agree with the receiver on every fix,
    # including drive B's 443 real no-fix fixes (lat 0, 4.3e6 m accuracy, then 3 satellites / ~255 m vertical accuracy)
    evs = realdata.load_events(real_files(f'ci{which}/ubloxd'))
    truth = _gps_fixes(evs)
    assert realdata.strip_gps_fix_flags(evs) == len(truth)
    stripped = _gps_fixes(evs)
    assert not gnss.fix_flag_logged(stripped)
    judged = gnss.apply_fix_evidence(stripped)
    assert all(f.fix_basis == 'evidence' for f in judged)
    assert [f.has_fix for f in judged] == [f.has_fix for f in truth]
    # with the flags present the stream is left alone
    assert gnss.apply_fix_evidence(truth) == truth
    if which == 'B':
      before = [f for f in judged if f.mono_s < next(t.mono_s for t in truth if t.has_fix)]
      assert len(before) > 300 and not any(f.has_fix for f in before)

  def test_evidence_rejects_edited_fix(self, real_files):
    # a forger moves one 2018 u-blox fix 1.1 km north; its neighbours 0.1 s away no longer agree with it
    evs = realdata.load_events(real_files('c2k19/rlog'))
    g = [e for e in evs if e.which() == 'gpsLocationExternal']
    g[300].gpsLocationExternal.latitude = g[300].gpsLocationExternal.latitude + 0.01
    judged = gnss.apply_fix_evidence(_gps_fixes(evs))
    assert [i for i, f in enumerate(judged) if not f.has_fix] == [300]

  def test_choose_service(self, c2k19):
    assert gnss.choose_service(c2k19.gps_by_service) == 'gpsLocationExternal'
    assert gnss.choose_service({'gpsLocation': c2k19.gps_by_service['gpsLocation']}) == 'gpsLocation'
    assert gnss.choose_service({}) is None

  def test_filter_fixes(self, drive_b, drive_a):
    kept, drops = gnss.filter_fixes(drive_b.gps)
    assert drops == {'no_fix': 443, 'zero': 0, 'h_acc': 5, 'jump': 0} and len(kept) == 152
    dropped_hacc = [f for f in drive_b.gps if f.has_fix and f not in kept]
    assert all(f.h_acc_m > gnss.MAX_H_ACC_M for f in dropped_hacc)
    # one fix moved 1.1 km in a tampered copy is a jump
    t = list(drive_a.gps)
    t[300] = replace(t[300], lat=t[300].lat + 0.01)
    kept, drops = gnss.filter_fixes(t)
    assert drops['jump'] == 1 and t[300] not in kept and len(kept) == 597

  def test_interpolate(self, drive_a):
    t = drive_a.gps
    a, b = t[100], t[101]
    mid = (a.mono_s + b.mono_s) / 2
    f = gnss.interpolate(t, mid)
    assert f.lat == pytest.approx((a.lat + b.lat) / 2) and f.lon == pytest.approx((a.lon + b.lon) / 2)
    assert f.speed == pytest.approx((a.speed + b.speed) / 2)
    assert gnss.interpolate(t, a.mono_s) == a
    assert gnss.interpolate(t, t[0].mono_s - 1) is None and gnss.interpolate(t, t[-1].mono_s + 1) is None
    gap = t[:100] + t[140:]  # 4 s without fixes (tunnel)
    assert gnss.interpolate(gap, t[120].mono_s) is None
    assert gnss.interpolate([], 0.0) is None
    # interpolated positions lie on the real track: within 0.5 m of the next real fix after 0.1 s at 30 m/s
    for i in range(10, 590, 50):
      p = gnss.interpolate(t[:i] + t[i + 1:], t[i].mono_s)
      assert geo.haversine_m(p.lat, p.lon, t[i].lat, t[i].lon) < 0.5

  def test_course_at(self, drive_a, drive_b):
    t = drive_a.gps
    c, s = gnss.course_at(t, t[200].mono_s)
    assert c == pytest.approx(t[200].course_deg) and s == pytest.approx(t[200].course_acc_deg)
    # the 15 m chord bearing (used when slow) agrees with the receiver's course on drive A at 30 m/s
    for i in range(20, 580, 40):
      c, s = gnss.course_at(t, t[i].mono_s, min_speed=1e9)
      assert s == 5.0 and abs(geo.wrap180(c - t[i].course_deg)) < 2.0
    assert gnss.course_at(t, t[0].mono_s - 10) == (None, 180.0)
    assert gnss.course_at(t, t[0].mono_s, min_speed=1e9) == (None, 180.0)  # no track behind the first fix
    # drive B crawls round a corner below 0.5 m/s while the receiver's course swings from 131 to 162 deg: the chord
    # bearing lies within that swing
    kept, _ = gnss.filter_fixes(drive_b.gps)
    slow = [i for i, f in enumerate(kept) if f.speed < 0.5]
    assert len(slow) > 10
    c, s = gnss.course_at(kept, kept[slow[len(slow) // 2]].mono_s)
    around = [f.course_deg for f in kept[slow[0] - 5:slow[0]] + kept[slow[-1] + 1:slow[-1] + 5]]
    assert s == 5.0 and min(around) - 10 < c < max(around) + 10

  def test_decode_last_gps(self, real_files):
    # ubloxd stores LastGPSPosition as the serialized Event of a fix (system/ubloxd/ubloxd.py); older releases stored JSON
    e = next(e for e in realdata.load_events(real_files('ciA/ubloxd')) if e.which() == 'gpsLocationExternal')
    g = e.gpsLocationExternal
    raw = e.to_bytes()
    assert gnss.decode_last_gps({'LastGPSPosition': raw}) == (g.latitude, g.longitude)
    js = json.dumps({'latitude': g.latitude, 'longitude': g.longitude}).encode()
    assert gnss.decode_last_gps({'LastGPSPosition': js}) == (g.latitude, g.longitude)
    car = next(e for e in realdata.load_events(real_files('ciA/card')) if e.which() == 'carState')
    assert gnss.decode_last_gps({'LastGPSPosition': car.to_bytes()}) is None
    nofix = next(e for e in realdata.load_events(real_files('ciB/ubloxd')) if e.which() == 'gpsLocationExternal')
    assert gnss.decode_last_gps({'LastGPSPosition': nofix.to_bytes()}) is None  # lat/lon 0
    assert gnss.decode_last_gps({'LastGPSPosition': raw[:20]}) is None
    assert gnss.decode_last_gps({}) is None


# ---------------------------------------------------------------- timebase

class TestTimebase:
  def test_c2k19_ublox_and_android(self, c2k19):
    tb = timebase.fit_timebase(c2k19.gps)
    assert tb.source == 'gnss-ublox' and len(tb.pieces) == 1 and tb.flags == [] and tb.n_rejected <= 5
    assert tb.uncertainty_s == gnss.UBLOX_LATENCY_S and abs(tb.drift_ppm) < 50 and tb.pieces[0].mad_s < 0.01
    t0 = c2k19.gps[0]
    assert tb.utc(t0.mono_s) == pytest.approx(t0.utc_ms / 1000, abs=0.02)
    # the route is named by the device's local start time (PDT = UTC-7); segment 40 starts 40 minutes later
    start = datetime.strptime(C2K19_ROUTE_ID, '%Y-%m-%d--%H-%M-%S').replace(tzinfo=UTC) + timedelta(hours=7, minutes=40)
    assert abs(tb.utc(t0.mono_s) - start.timestamp()) < 90
    assert timebase.iso_utc(tb.utc(t0.mono_s)).startswith('2018-08-02T16:14:48')
    # an independent receiver in the same car (the phone's Android location) gives the same timebase within 0.1 s
    ta = timebase.fit_timebase(c2k19.gps_by_service['gpsLocation'])
    assert ta.source == 'gnss-android' and ta.uncertainty_s == gnss.ANDROID_UTC_UNCERTAINTY_S and 'FEW_PAIRS' not in ta.flags
    for m in np.linspace(t0.mono_s, c2k19.gps[-1].mono_s, 7):
      assert abs(ta.utc(m) - tb.utc(m)) < 0.1
    assert tb.utc(t0.mono_s - 119) is not None and tb.utc(t0.mono_s - 200) is None
    tb2 = timebase.Timebase.from_json(json.loads(json.dumps(tb.to_json())))
    assert tb2.utc(t0.mono_s + 30) == tb.utc(t0.mono_s + 30)

  def test_drive_a(self, drive_a):
    tb = timebase.fit_timebase(drive_a.gps)
    assert tb.source == 'gnss-ublox' and len(tb.pieces) == 1 and tb.pieces[0].n_pairs == 598
    assert tb.pieces[0].mad_s < 0.002 and abs(tb.drift_ppm) < 50
    assert timebase.iso_utc(tb.utc(drive_a.gps[0].mono_s)) == '2021-01-05T01:26:24.999Z'

  def test_break_in_spliced_copy(self, real_files, drive_a):
    # a forger re-times the second half of drive A by 30 s
    evs = realdata.load_events(real_files('ciA/ubloxd'))
    g = [e for e in evs if e.which() == 'gpsLocationExternal']
    cut = g[300].logMonoTime
    for e in g:
      if e.logMonoTime >= cut:
        e.gpsLocationExternal.unixTimestampMillis = e.gpsLocationExternal.unixTimestampMillis + 30_000
    tb = timebase.fit_timebase(_gps_fixes(evs))
    ref = timebase.fit_timebase(drive_a.gps)
    assert len(tb.pieces) == 2 and 'TIMEBASE_BREAK' in tb.flags and any('+30.0' in n for n in tb.notes)
    early, late = drive_a.gps[100].mono_s, drive_a.gps[500].mono_s
    assert abs(tb.utc(early) - ref.utc(early)) < 0.005 and abs(tb.utc(late) - ref.utc(late) - 30) < 0.005

  def test_outlier_and_few_pairs(self, real_files, drive_a):
    evs = realdata.load_events(real_files('ciA/ubloxd'))
    g = [e for e in evs if e.which() == 'gpsLocationExternal']
    g[250].gpsLocationExternal.unixTimestampMillis = g[250].gpsLocationExternal.unixTimestampMillis + 5000
    tb = timebase.fit_timebase(_gps_fixes(evs))
    assert len(tb.pieces) == 1 and tb.n_rejected >= 1 and 'TIMEBASE_BREAK' not in tb.flags
    assert 'FEW_PAIRS' in timebase.fit_timebase(drive_a.gps[:5]).flags

  def test_no_fix_means_no_time(self, drive_b, c2k19):
    nofix = [f for f in drive_b.gps if not f.has_fix]
    tb = timebase.fit_timebase(nofix)
    assert tb.source == 'none' and 'NO_TIME_SOURCE' in tb.flags and tb.utc(nofix[0].mono_s) is None
    tb = timebase.fit_timebase(nofix, c2k19.clocks, allow_system_clock=True)
    assert tb.source == 'system-clock' and 'SYSTEM_CLOCK_ONLY' in tb.flags and tb.uncertainty_s == 10.0

  def test_compare_device_clock(self, c2k19):
    tb = timebase.fit_timebase(c2k19.gps)
    cmp = timebase.compare_clocks(tb, c2k19.clocks)
    # this EON's wall clock ran 0.66 s behind GNSS time, steadily, for the whole minute
    assert cmp['n'] == 60 and cmp['median_delta_s'] == pytest.approx(-0.657, abs=0.01) and cmp['steps'] == []
    assert cmp['max_abs_delta_s'] < 0.7 and cmp['invalid_count'] == 0
    # the owner sets the clock forward one hour mid-drive (an edited copy of the real clock samples)
    stepped = c2k19.clocks[:30] + [replace(c, wall_ns=c.wall_ns + 3_600_000_000_000) for c in c2k19.clocks[30:]]
    steps = timebase.compare_clocks(tb, stepped)['steps']
    assert len(steps) == 1 and steps[0]['delta_after_s'] - steps[0]['delta_before_s'] == pytest.approx(3600, abs=0.1)

  def test_iso(self, drive_a):
    assert timebase.iso_utc(0.0) == '1970-01-01T00:00:00.000Z' and timebase.iso_utc(1.5, ms=False) == '1970-01-01T00:00:01Z'
    f = drive_a.gps[0]
    assert timebase.parse_iso_utc(timebase.iso_utc(f.utc_ms / 1000)) == pytest.approx(f.utc_ms / 1000)
    # the NREL SPA example instant (Reda & Andreas 2004) in local time and in UTC
    assert timebase.parse_iso_utc('2003-10-17T19:30:30Z') == timebase.parse_iso_utc('2003-10-17T12:30:30-07:00')
    assert timebase.parse_iso_utc('2003-10-17T19:30:30') == timebase.parse_iso_utc('2003-10-17T19:30:30Z')


# ---------------------------------------------------------------- frames and video

class TestFrames:
  def test_legacy_frame_table(self, c2k19):
    enc = c2k19.encode['narrowRoadEncodeIdx']
    tab = frames.build_frame_table(enc, 'fcamera')
    assert [f.frame_idx for f in tab] == list(range(1200)) and {f.seg_num for f in tab} == {C2K19_SEG}
    assert all(f.time_basis == 'camera_eof' and f.time_unc_s == frames.FRAME_PERIOD_S and not f.encoder_meta for f in tab)
    dt = np.diff([f.ts_sof for f in tab]) / 1e9
    assert np.median(dt) == pytest.approx(0.05, abs=0.001) and dt.min() > 0.045 and dt.max() < 0.055  # 20 fps, none dropped
    assert frames.build_frame_table(enc * 2, 'fcamera') == tab  # duplicates collapse
    f = frames.find_frame(tab, C2K19_SEG, 600)
    assert f.frame_id == tab[0].frame_id + 600
    assert frames.frame_at(tab, f.ts_sof + 1_000_000) == f and frames.frame_at(tab, 10**18) is None
    assert frames.find_frame(tab, C2K19_SEG, 1200) is None
    # frames span the same minute as the GNSS fixes
    tb = timebase.fit_timebase(c2k19.gps)
    assert abs(tb.utc(tab[0].ts_sof / 1e9) - c2k19.gps[0].utc_ms / 1000) < 0.2
    # the driver camera's frames come from the same service, by encoder type; they have no camera state (log time)
    d = frames.camera_entries(c2k19.encode, 'dcamera')
    assert {e.enc_type for e in d} == {'frontDEPRECATED'}
    dt_ = frames.build_frame_table(d, 'dcamera')
    assert len(dt_) == 627 and all(f.time_basis == 'log' for f in dt_)
    assert frames.camera_entries(c2k19.encode, 'fcamera') == frames.video_entries(enc, 'fcamera')
    assert frames.camera_entries(c2k19.encode, 'qcamera') == [] and frames.camera_entries(c2k19.encode, 'ecamera') == []

  @needs_ffmpeg
  def test_index_real_hevc(self, real_files, tmp_path):
    p = str(real_files('c2k19/fcamera'))
    vi = frames.index_hevc(p)
    assert vi.n_frames == 1200 and not vi.corrupt and (vi.width, vi.height) == (1164, 874)
    # the 2018 EON encoder: one IDR, then an I picture every 15 frames
    assert vi.keyframes == list(range(0, 1200, 15)) and vi.irap == [0]
    assert frames.expected_gop('fcamera', vi.width) == 15
    assert sum(vi.frame_sizes) == os.path.getsize(p) - 1  # the stream's leading zero byte belongs to no AU
    cut = tmp_path / 'fcamera.hevc'
    shutil.copy(p, cut)
    realdata.truncate_file(cut, 0.5)
    vt = frames.index_hevc(str(cut))
    assert 500 < vt.n_frames < 700 and vt.keyframes == vi.keyframes[:len(vt.keyframes)]
    assert vt.frame_sizes[:-1] == vi.frame_sizes[:vt.n_frames - 1]

  def test_expected_gop(self):
    # system/loggerd/encoderd: qcamera GOP 15; road cameras 20 (OS04C10 1344 wide) or 30 (1928 wide)
    assert frames.expected_gop('qcamera') == 15 and frames.expected_gop('fcamera', 1928) == 30
    assert frames.expected_gop('fcamera', 1344) == 20

  @needs_ffmpeg
  def test_stills_and_ts(self, real_files, tmp_path):
    p = str(real_files('c2k19/fcamera'))
    rgb, h1 = frames.extract_still(p, 600, str(tmp_path / 'a.jpg'))
    _, h2 = frames.extract_still(p, 600)
    assert rgb.shape == (874, 1164, 3) and h1 == h2 and len(h1) == 64
    jpg = (tmp_path / 'a.jpg').read_bytes()
    assert jpg[:2] == b'\xff\xd8' and b'Exif' not in jpg and b'Lavc' not in jpg  # no metadata, no encoder tag
    with pytest.raises(IndexError):
      frames.extract_still(p, 1200)
    # remux the real stream into MPEG-TS without re-encoding: the same pictures, a different container
    ts = str(tmp_path / 'fcamera.ts')
    subprocess.run([shutil.which('ffmpeg'), '-v', 'error', '-r', '20', '-f', 'hevc', '-i', p, '-c', 'copy', '-f', 'mpegts', ts], check=True)
    vt = frames.index_ts(ts)
    assert vt.n_frames == 1200 and vt.irap == vt.keyframes == [0] and not vt.corrupt
    assert np.median(np.diff(vt.pts_us)) == 50_000
    info = frames.ffprobe_stream(ts)
    assert (info['width'], info['height'], info['codec_name'], info['has_audio']) == (1164, 874, 'hevc', False)
    _, h_ts = frames.extract_still(ts, 600)
    assert h_ts == h1  # still hashes identify picture content, not the container
    with pytest.raises(IndexError):
      frames.extract_still(ts, 5000)


# ---------------------------------------------------------------- camera, geo and solar

# Ed Williams, Aviation Formulary V1.47 (edwilliams.org/avform147.htm), worked examples on a sphere:
# LAX (33deg57'N, 118deg24'W) to JFK (40deg38'N, 73deg47'W): d = 0.623585 rad (2144 nm), initial course 1.150035 rad;
# the point 100 nm from LAX on the 066 radial is 34deg37'N, 116deg33'W.
LAX = (33 + 57 / 60, -(118 + 24 / 60))
JFK = (40 + 38 / 60, -(73 + 47 / 60))


class TestCameraGeo:
  @needs_ffmpeg
  def test_camera_model(self, real_files):
    info = frames.ffprobe_stream(str(real_files('c2k19/fcamera')))
    size = (info['width'], info['height'])
    # comma2k19 has no initData: the device is identified by the video size (only the EON road camera is 1164x874)
    assert camera.infer_device(None, None, 'fcamera', size) == ('neo', 'unknown')
    with pytest.raises(KeyError):
      camera.camera_model('', '', 'fcamera')
    m = camera.camera_model('', '', 'fcamera', size)
    assert (m.width, m.height, m.fx) == (1164, 874, 910.0) and not m.fisheye
    assert m.hfov_deg == pytest.approx(math.degrees(2 * math.atan(582 / 910)))  # ~65 degrees
    assert m.bearing_offset_deg(m.width) == pytest.approx(m.hfov_deg / 2)
    u, v = m.pixel_for_offset(10.0, 0.0)
    assert u > m.cx and v == m.cy and m.bearing_offset_deg(u) == pytest.approx(10.0)
    assert m.pixel_for_offset(40.0, 0.0) is None and m.pixel_for_offset(95.0, 0.0) is None
    # current devices (DEVICE_CAMERAS): AR0231/OX03C10 1928x1208 f=2648 (~40 deg), OS04C10 binned 1344x760
    t = camera.camera_model('tici', 'ar0231')
    assert t.hfov_deg == pytest.approx(40.0, abs=0.2) and t.cx == 964.0
    q = camera.camera_model('tici', 'ar0231', 'qcamera')
    assert (q.width, q.height) == camera.QCAMERA_SIZE and q.hfov_deg == pytest.approx(t.hfov_deg, abs=0.01)
    o = camera.camera_model('tizi', 'os04c10', video_size=(2688, 1520))
    assert o.fx == pytest.approx(2 * camera.camera_model('tizi', 'os04c10').fx)
    assert camera.camera_model('tici', 'ar0231', 'ecamera').fisheye
    assert camera.infer_device(None, None, 'fcamera', (1928, 1208)) is not None
    assert camera.infer_device(None, None, 'fcamera', (640, 480)) is None
    with pytest.raises(KeyError):
      camera.camera_model('nope', 'ar0231')

  def test_camera_pose(self, drive_a):
    c = drive_a.calib[-1]
    course = drive_a.gps[300].course_deg
    az, pd, s, cal = camera.camera_pose(course, c)
    assert cal and s == 1.0
    assert az == pytest.approx(geo.wrap360(course - math.degrees(c.rpy[2]))) and pd == pytest.approx(math.degrees(c.rpy[1]))
    assert abs(geo.wrap180(az - course)) < 0.1  # drive A's camera is within 0.06 deg of straight ahead
    az, pd, s, cal = camera.camera_pose(course, replace(c, status='uncalibrated'))
    assert az == pytest.approx(course) and pd == 0.0 and s == 4.0 and not cal
    assert camera.camera_pose(course, None)[0] == pytest.approx(course)

  def test_reference_geodesy(self):
    d = geo.haversine_m(*LAX, *JFK) / geo.EARTH_RADIUS_M
    assert d == pytest.approx(0.623585, abs=1e-6)
    assert math.radians(geo.initial_bearing_deg(*LAX, *JFK)) == pytest.approx(1.150035, abs=1e-6)
    lat, lon = geo.destination(*LAX, 66.0, math.radians(100 / 60) * geo.EARTH_RADIUS_M)
    assert lat == pytest.approx(34 + 37 / 60, abs=0.5 / 60) and lon == pytest.approx(-(116 + 33 / 60), abs=0.5 / 60)
    # IUGG mean Earth radius 6371008.8 m: one degree of arc is 111195.08 m
    assert geo.haversine_m(0, 0, 0, 1) == pytest.approx(111195.08, abs=0.01)
    assert geo.wrap180(190.0) == -170.0 and geo.wrap360(-10.0) == 350.0
    assert geo.circular_interp(350.0, 10.0, 0.5) == pytest.approx(0.0, abs=1e-9)
    assert geo.unwrap_deg([350.0, 10.0])[1] == pytest.approx(370.0)

  def test_track_geometry(self, drive_a):
    t = drive_a.gps
    lats, lons = np.array([f.lat for f in t]), np.array([f.lon for f in t])
    cd = geo.cumulative_distance_m(lats, lons)
    # distance along the real track equals the receiver's own speed integrated over time (Doppler vs position)
    ts, sp = np.array([f.mono_s for f in t]), np.array([f.speed for f in t])
    integ = float(np.sum((sp[1:] + sp[:-1]) / 2 * np.diff(ts)))
    assert cd[0] == 0 and cd[-1] == pytest.approx(integ, rel=0.01) and cd[-1] > 1500
    e, n = geo.to_enu(lats[0], lons[0], lats, lons)
    la, lo = geo.from_enu(lats[0], lons[0], e, n)
    assert np.allclose(la, lats, atol=1e-10) and np.allclose(lo, lons, atol=1e-10)
    # equirectangular ENU distance matches haversine within 0.1% over this 2 km track
    assert math.hypot(e[-1], n[-1]) == pytest.approx(geo.haversine_m(lats[0], lons[0], lats[-1], lons[-1]), rel=1e-3)
    arr = geo.haversine_m(lats[:-1], lons[:-1], lats[1:], lons[1:])
    assert arr.shape == (len(t) - 1,) and geo.haversine_m(lats[0], lons[0], lats[1], lons[1]) == pytest.approx(arr[0])
    p = t[200]
    assert geo.in_any_zone(p.lat, p.lon, [(t[201].lat, t[201].lon, 5.0)]) and not geo.in_any_zone(p.lat, p.lon, [(t[260].lat, t[260].lon, 100.0)])
    # the receiver's own 1-sigma horizontal accuracy as a circle
    ring = geo.ellipse_polygon(p.lat, p.lon, np.diag([p.h_acc_m ** 2] * 2), k=2.0)
    assert ring[0] == ring[-1] and len(ring) == 37
    assert max(geo.haversine_m(p.lat, p.lon, a, b) for a, b in ring) == pytest.approx(2 * p.h_acc_m, rel=1e-3)

  def test_triangulate_real_positions(self, drive_a):
    # sight a point in drive A's 20 deg bend (fix 240) from four positions on the road before and after it
    t = drive_a.gps
    tgt = t[240]
    obs = [(t[i].lat, t[i].lon, geo.initial_bearing_deg(t[i].lat, t[i].lon, tgt.lat, tgt.lon), 1.0) for i in (0, 120, 480, 597)]
    tri = geo.triangulate(obs)
    assert tri.ok, tri.reason
    assert geo.haversine_m(tri.lat, tri.lon, tgt.lat, tgt.lon) < 1.0
    assert tri.semi_major_m >= tri.semi_minor_m >= 0 and len(tri.residuals_m) == 4 and tri.min_angle_deg < 18.7
    assert not geo.triangulate(obs[:1]).ok
    # two sightings from nearly the same place are almost parallel
    par = [(t[i].lat, t[i].lon, geo.initial_bearing_deg(t[i].lat, t[i].lon, tgt.lat, tgt.lon), 1.0) for i in (0, 1)]
    assert not geo.triangulate(par).ok
    behind = [(o[0], o[1], geo.wrap360(o[2] + 180.0), o[3]) for o in obs]
    tb = geo.triangulate(behind)
    assert not tb.ok and 'behind' in tb.reason

  def test_sun_reference(self):
    # NREL SPA (Reda & Andreas 2004, table A5.1): 2003-10-17 12:30:30 MST at 39.742476 N, 105.1786 W:
    # topocentric zenith 50.11162 deg, azimuth 194.34024 deg (NOAA's equations are good to ~0.01 deg here)
    t = timebase.parse_iso_utc('2003-10-17T19:30:30Z')
    az, el = solar.sun_position(t, 39.742476, -105.1786, refraction=False)
    assert az == pytest.approx(194.34, abs=0.05) and 90.0 - el == pytest.approx(50.11, abs=0.05)
    _, el_r = solar.sun_position(t, 39.742476, -105.1786)
    assert 0 < el_r - el < 0.05  # refraction lifts the sun by ~0.8 arcmin at 40 deg elevation
    assert solar.day_phase(10) == 'day' and solar.day_phase(-3) == 'civil twilight' and solar.day_phase(-30) == 'night'
    assert solar.shadow(180.0, 45.0) == (0.0, pytest.approx(1.0)) and solar.shadow(180.0, 0.2)[1] is None

  def test_sun_during_real_drive(self, c2k19):
    # comma2k19 seg 40: 09:14 PDT on 2 August 2018 in San Francisco, a sunny morning: sun in the east, ~35 deg up
    f = c2k19.gps[0]
    az, el = solar.sun_position(f.utc_ms / 1000, f.lat, f.lon)
    assert 85 < az < 105 and 30 < el < 40

  def test_solve_shadow(self):
    lat, lon = 39.742476, -105.1786
    t = timebase.parse_iso_utc('2003-10-17T19:30:30Z')
    az, el = solar.sun_position(t, lat, lon)
    saz, _ = solar.shadow(az, el)
    wins = solar.solve_shadow_azimuth(lat, lon, '2003-10-17', saz, 1.0)
    assert len(wins) == 1
    a, b = wins[0]
    assert a <= t <= b and b - a < 3600
    assert solar.sun_position(a, lat, lon)[1] > 0.5


# ---------------------------------------------------------------- evidence, report, export, privacy

class TestEvidenceExport:
  @pytest.mark.parametrize('key', ['c2k19/rlog', 'ciA/ubloxd', 'model/vff2'])
  def test_sha256_matches_pinned(self, real_files, key):
    assert evidence.sha256_file(str(real_files(key))) == realdata.SOURCES[key].sha256

  def test_canonical(self, drive_a, tmp_path):
    rec = asdict(drive_a.gps[0])
    rev = dict(reversed(list(rec.items())))
    assert evidence.canonical_json(rec) == evidence.canonical_json(rev)
    data = evidence.canonical_json(rec)
    assert b' ' not in data and data.startswith(b'{"alt_ellipsoid_m":') and json.loads(data) == rec
    assert evidence.canonical_json({'b': 'é', 'a': 1}) == '{"a":1,"b":"é"}'.encode()
    p = str(tmp_path / 'm.json')
    h = evidence.write_canonical(p, rec)
    raw = open(p, 'rb').read()
    assert raw.endswith(b'\n') and hashlib.sha256(raw[:-1]).hexdigest() == h
    assert evidence.sha256_file(p) == hashlib.sha256(raw).hexdigest()

  def test_salt(self, tmp_path):
    p = str(tmp_path / 'salt')
    s = evidence.load_or_create_salt(p)
    assert len(s) == 32 and oct(os.stat(p).st_mode & 0o777) == '0o600' and evidence.load_or_create_salt(p) == s
    assert evidence.salted_hash(C2K19_DONGLE, s) != evidence.salted_hash(C2K19_DONGLE, os.urandom(32))
    assert C2K19_DONGLE not in evidence.salted_hash(C2K19_DONGLE, s)

  def test_ledger(self, c2k19_route, tmp_path):
    case = tmp_path / 'case'
    shutil.copytree(c2k19_route / C2K19_DIR, case / 'seg')
    led = evidence.Ledger(str(case / 'custody.jsonl'))
    for act in ('acquire', 'seal', 'analyse'):
      led.append('analyst', act, [str(case / 'seg' / 'rlog.bz2')], [], 'test')
    ents = led.entries()
    assert [e['seq'] for e in ents] == [0, 1, 2] and ents[0]['prev_entry_sha256'] == evidence.ZERO_HASH
    assert ents[0]['inputs'][0] == {'path': os.path.join('seg', 'rlog.bz2'), 'sha256': realdata.SOURCES['c2k19/rlog'].sha256}
    assert ents[1]['prev_entry_sha256'] == ents[0]['entry_sha256'] and led.verify()[0]
    lines = open(led.path).read().splitlines()
    e1 = json.loads(lines[1])
    e1['note'] = 'tampered'
    lines[1] = evidence.canonical_json(e1).decode()
    open(led.path, 'w').write('\n'.join(lines) + '\n')
    ok, bad, msg = led.verify()
    assert not ok and bad == 1, msg

  def test_report(self, drive_a, tmp_path):
    tb = timebase.fit_timebase(drive_a.gps)
    r = Report('t', '0.1.0', {'k': 1}, [{'path': 'rlog.zst', 'sha256': None}],
               [Check('TIME', Status.PASS, 'fit'), Check('DRIFT', Status.WARN, 'drift', scope='seg 0', caveat='c',
                                                          evidence={'drift_ppm': np.float64(tb.drift_ppm), 'mad': float('nan')})],
               ['lim one'], evidence.utc_now_iso())
    assert r.exit_code() == 1
    r.checks.append(Check('X', Status.FAIL, 'bad'))
    assert r.exit_code() == 2
    p = str(tmp_path / 'r.json')
    r.to_json(p)
    d = json.load(open(p))
    assert d['checks'][1]['evidence']['drift_ppm'] == pytest.approx(tb.drift_ppm) and d['checks'][1]['evidence']['mad'] is None
    assert d['counts'] == {'PASS': 1, 'WARN': 1, 'FAIL': 1, 'SKIP': 0, 'INFO': 0}
    con, md = r.to_console(), r.to_markdown()
    assert 'LIMITATIONS' in con and 'seg 0' in con and 'needs explanation' in md and 'lim one' in md
    for word in ('authentic', 'proves', 'fake'):
      assert word not in (md + con).lower()
    assert Report('t', '0', {}, [], [Check('a', Status.INFO, 'x')], [], '').exit_code() == 0

  def test_writers_and_guard(self, drive_a, tmp_path):
    ids = privacy.collect_identifiers(None, drive_a.car_vin)
    assert ids == [VIN_A]
    t = drive_a.gps
    tb = timebase.fit_timebase(t)
    coords = [(f.lat, f.lon) for f in t[::50]]
    fc = export.feature_collection([export.line_feature(coords, {'name': 'drive A'}, export.COLORS['good']),
                                    export.point_feature(t[0].lat, t[0].lon, {'n': 1}),
                                    export.polygon_feature(coords[:4], {}, export.COLORS['bad'])], {'tool': 't'})
    p = str(tmp_path / 'a.geojson')
    export.write_geojson(p, fc, identifiers=ids)
    d = json.load(open(p))
    assert d['features'][0]['geometry']['coordinates'][0] == [round(t[0].lon, 6), round(t[0].lat, 6)]
    assert d['features'][0]['properties']['stroke'] == '#2e7d32'
    ring = d['features'][2]['geometry']['coordinates'][0]
    assert ring[0] == ring[-1]
    fc['metadata']['vehicle'] = VIN_A.lower()
    p2 = str(tmp_path / 'b.geojson')
    with pytest.raises(export.IdentifierLeak):
      export.write_geojson(p2, fc, identifiers=ids)
    assert not os.path.exists(p2) and not os.path.exists(p2 + '.tmp')
    export.assert_no_identifiers(VIN_A[:5].encode(), [VIN_A[:5]])  # shorter than 6 characters: not an identifier
    pts = [export.TrackPoint(f.lat, f.lon, f.alt_ellipsoid_m, tb.utc(f.mono_s), f.speed, f.course_deg, f.h_acc_m, f.source) for f in t[:20]]
    p = str(tmp_path / 't.gpx')
    export.write_gpx(p, [pts[:10], pts[10:]], [export.Waypoint(t[0].lat, t[0].lon, tb.utc(t[0].mono_s), 'start', 'note')], identifiers=ids)
    import xml.etree.ElementTree as ET
    root = ET.parse(p).getroot()
    ns = {'g': export.GPX_NS, 'o': export.OSINT_NS}
    assert len(root.findall('g:trk/g:trkseg', ns)) == 2
    assert root.find('g:trk/g:trkseg/g:trkpt/g:time', ns).text == '2021-01-05T01:26:24.999Z'
    assert root.find('g:trk/g:trkseg/g:trkpt/g:extensions/o:hacc', ns).text == f'{t[0].h_acc_m:.2f}'
    with pytest.raises(export.IdentifierLeak):
      export.write_gpx(str(tmp_path / 'x.gpx'), [pts], [export.Waypoint(t[0].lat, t[0].lon, None, VIN_A, '')], identifiers=ids)
    kids = [export.kml_gx_track(pts, 'track'), export.kml_linestring(coords, 'l', '#c62828'),
            export.kml_placemark_point(t[0].lat, t[0].lon, 'p', 'd', tb.utc(t[0].mono_s)), export.kml_polygon(coords[:4], 'poly', '#1565c0'),
            export.kml_photo_overlay('still.jpg', t[0].lat, t[0].lon, 1.2, t[0].course_deg, 90.0, 0.0, 40.0, 25.0, name='po')]
    p = str(tmp_path / 'a.kml')
    export.write_kml(p, kids, 'doc', identifiers=ids)
    root = ET.parse(p).getroot()
    k = {'k': export.KML_NS, 'gx': export.GX_NS}
    assert len(root.findall('.//gx:Track/k:when', k)) == 20 and len(root.findall('.//gx:Track/gx:coord', k)) == 20
    assert root.find('.//k:ViewVolume/k:leftFov', k).text == '-20.000'
    assert root.find('.//k:LineString/../k:Style/k:LineStyle/k:color', k).text == 'ff2828c6'
    p = str(tmp_path / 'a.csv')
    export.write_csv(p, ['lat', 'lon'], [[t[0].lat, t[0].lon]], identifiers=ids)
    assert open(p).read() == f'lat,lon\n{t[0].lat},{t[0].lon}\n'
    with pytest.raises(export.IdentifierLeak):
      export.write_guarded(str(tmp_path / 'n.md'), f'car {VIN_A}'.encode(), ids)

  def test_privacy(self, drive_a, c2k19):
    # comma2k19 has no initData: its dongle id is only in the folder name, and must still be guarded
    ids = privacy.collect_identifiers(c2k19.init, c2k19.car_vin, c2k19.route)
    assert ids == [C2K19_DONGLE]
    assert privacy.collect_identifiers(None, drive_a.car_vin, drive_a.route) == [VIN_A]
    assert privacy.collect_identifiers(None, None) == []
    fields = set(log.Event.schema.union_fields)
    assert set(privacy.DROP_SERVICES_ALWAYS) <= fields and 'cabinEncodeIdx' in privacy.DROP_SERVICES_ALWAYS
    assert set(privacy.DROP_SERVICES_PUBLIC) <= fields and set(privacy.RAW_GNSS_SERVICES) <= fields
    # every service of the real 2018 log that carries raw positions or the driver's face is dropped
    legacy = set(c2k19.segments[0].service_counts)
    assert {'gpsNMEADEPRECATED', 'qcomGnss', 'ubloxGnss', 'ubloxRaw'} <= legacy & set(privacy.RAW_GNSS_SERVICES)
    assert 'driverStateDEPRECATED' in legacy & set(privacy.DROP_SERVICES_ALWAYS)
    # the commands and kernel arguments openpilot's initData records (system/loggerd/logger.cc)
    assert privacy.is_sensitive_command('lsblk -o NAME,SERIAL') and privacy.is_sensitive_command('SOM ID')
    assert privacy.is_sensitive_kernel_arg('androidboot.serialno=X') and not privacy.is_sensitive_kernel_arg('console=ttyMSM0')


# ---------------------------------------------------------------- tamper helpers on real recordings

class TestRealdataHelpers:
  def test_shift_scale_drop(self, real_files):
    evs = realdata.load_events(real_files('ciA/ubloxd'))
    orig = [(e.logMonoTime / 1e9, g.latitude, g.longitude, g.speed) for e, g in realdata.gps_events(evs)]
    cut = orig[300][0]
    realdata.shift_gps(evs, cut, 0.01, 0.0)
    now = [(g.latitude, g.longitude) for _, g in realdata.gps_events(evs)]
    assert all(b[0] == pytest.approx(a[1] + (0.01 if a[0] >= cut else 0.0)) and b[1] == a[2] for a, b in zip(orig, now, strict=True))
    evs = realdata.load_events(real_files('ciA/ubloxd'))
    realdata.scale_gps_speed(evs, 2.0)
    g = [x for _, x in realdata.gps_events(evs)]
    assert [x.speed for x in g] == pytest.approx([2 * o[3] for o in orig])
    d0 = geo.haversine_m(orig[0][1], orig[0][2], orig[-1][1], orig[-1][2])
    assert geo.haversine_m(g[0].latitude, g[0].longitude, g[-1].latitude, g[-1].longitude) == pytest.approx(2 * d0, rel=1e-3)
    kept = realdata.drop_events(evs, lambda e: e.which() == 'ubloxGnss')
    assert kept and not any(e.which() == 'ubloxGnss' for e in kept) and len(kept) == sum(1 for e in evs if e.which() != 'ubloxGnss')

  def test_flip_and_truncate(self, real_files, tmp_path):
    p = tmp_path / 'f.hevc'
    shutil.copy(real_files('c2k19/fcamera'), p)
    before = p.read_bytes()[1000:1002]
    realdata.flip_byte(p, 1000)
    assert p.read_bytes()[1000] == before[0] ^ 0xFF and p.read_bytes()[1001] == before[1]
    assert evidence.sha256_file(str(p)) != realdata.SOURCES['c2k19/fcamera'].sha256
    realdata.truncate_file(p, 0.25)
    assert os.path.getsize(p) == int(realdata.SOURCES['c2k19/fcamera'].size * 0.25)
