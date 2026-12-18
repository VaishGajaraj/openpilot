import json
import math
import os
import shutil
from dataclasses import replace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.tools.lib.logreader import LogReader
from openpilot.tools.osint.common import camera, evidence, export, frames, geo, gnss, logio, privacy, segments, solar, timebase
from openpilot.tools.osint.common import fixtures as fx
from openpilot.tools.osint.common.report import Check, Report, Status

HAVE_FFMPEG = shutil.which('ffmpeg') is not None and shutil.which('ffprobe') is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason='ffmpeg/ffprobe not installed')
ROUTE = '0000002a--abcdef1234'
DONGLE = '0123456789abcdef'


def _touch(p, data=b'x'):
  os.makedirs(os.path.dirname(p), exist_ok=True)
  with open(p, 'wb') as f:
    f.write(data)


@pytest.fixture(scope='module')
def drive_dir(tmp_path_factory):
  root = str(tmp_path_factory.mktemp('drive'))
  spec = fx.DriveSpec(ublox_gnss=True, bookmarks_s=(3.0, 12.5))
  fx.write_route(root, spec, kinds=('rlog', 'qlog'))
  return root, spec


# ---------------------------------------------------------------- segments

class TestSegments:
  def test_device_layout_and_missing(self, tmp_path):
    for n in (0, 1, 3):
      _touch(str(tmp_path / f'{ROUTE}--{n}' / 'rlog.zst'))
      _touch(str(tmp_path / f'{ROUTE}--{n}' / 'fcamera.hevc'))
    _touch(str(tmp_path / f'{ROUTE}--1' / 'rlog.lock'))
    _touch(str(tmp_path / 'junk' / 'notes.txt'))
    rs = segments.discover(str(tmp_path))
    assert len(rs) == 1
    r = rs[0]
    assert r.route_id == ROUTE
    assert [s.seg_num for s in r.segments] == [0, 1, 3]
    assert r.missing == [2]
    assert set(r.segment(0).files) == {'rlog', 'fcamera'}
    assert r.segment(1).locks and r.segment(1).locks[0].endswith('rlog.lock')
    assert r.segment(2) is None

  @pytest.mark.parametrize('sep', ['|', '_'])
  def test_connect_layout(self, tmp_path, sep):
    for n in (0, 1, 3):
      _touch(str(tmp_path / f'{DONGLE}{sep}{ROUTE}--{n}' / 'qlog.bz2'))
    r = segments.discover(str(tmp_path))[0]
    assert r.route_id == ROUTE and r.missing == [2]
    assert r.segments[0].dongle_hint == DONGLE
    assert r.log_paths('rlog')[0][1].endswith('qlog.bz2')  # falls back

  def test_nested_layouts(self, tmp_path):
    for n in (0, 1, 3):
      _touch(str(tmp_path / 'a' / DONGLE / f'{ROUTE}--{n}' / 'rlog'))
    r = segments.discover(str(tmp_path / 'a'))[0]
    assert [s.seg_num for s in r.segments] == [0, 1, 3] and r.missing == [2]
    assert r.segments[0].dongle_hint == DONGLE
    other = '2024-01-02--03-04-05'
    for n in (0, 1, 3):
      _touch(str(tmp_path / 'b' / DONGLE / other / str(n) / 'qcamera.ts'))
    r = segments.discover(str(tmp_path / 'b'))[0]
    assert r.route_id == other and r.missing == [2]
    assert 'qcamera' in r.segments[0].files

  def test_flat_files(self, tmp_path):
    for n in (0, 1):
      _touch(str(tmp_path / f'{DONGLE}_{ROUTE}--{n}--rlog.bz2'))
      _touch(str(tmp_path / f'{DONGLE}_{ROUTE}--{n}--qcamera.ts'))
    r = segments.discover(str(tmp_path))[0]
    assert [s.seg_num for s in r.segments] == [0, 1]
    assert set(r.segments[0].files) == {'rlog', 'qcamera'}

  def test_role_priority(self, tmp_path):
    d = tmp_path / f'{ROUTE}--0'
    _touch(str(d / 'rlog'))
    _touch(str(d / 'rlog.zst'))
    r = segments.discover(str(tmp_path))[0]
    assert r.segments[0].files['rlog'].endswith('rlog.zst')

  def test_resolve_inputs(self, tmp_path):
    for n in (0, 1):
      _touch(str(tmp_path / f'{ROUTE}--{n}' / 'rlog.zst'))
      _touch(str(tmp_path / f'00000001--aaaaaaaaaa--{n}' / 'rlog.zst'))
    with pytest.raises(ValueError, match='00000001--aaaaaaaaaa'):
      segments.resolve_inputs([str(tmp_path)])
    r = segments.resolve_inputs([str(tmp_path)], route_id=ROUTE)
    assert r.route_id == ROUTE and len(r.segments) == 2
    r = segments.resolve_inputs([str(tmp_path / f'{ROUTE}--1')])
    assert [s.seg_num for s in r.segments] == [1]
    r = segments.resolve_inputs([str(tmp_path / f'{ROUTE}--1' / 'rlog.zst'), str(tmp_path / f'{ROUTE}--0' / 'rlog.zst')])
    assert r.route_id == ROUTE and [s.seg_num for s in r.segments] == [0, 1]
    _touch(str(tmp_path / 'loose' / 'a.rlog'))
    _touch(str(tmp_path / 'loose' / 'b.rlog'))
    r = segments.resolve_inputs([str(tmp_path / 'loose' / 'a.rlog'), str(tmp_path / 'loose' / 'b.rlog')])
    assert r.route_id == 'local' and [s.seg_num for s in r.segments] == [0, 1]
    with pytest.raises(ValueError):
      segments.resolve_inputs([str(tmp_path / 'loose')])


# ---------------------------------------------------------------- logio

class TestLogio:
  def test_roundtrip_with_logreader(self, drive_dir):
    root, spec = drive_dir
    p = os.path.join(root, f'{spec.route_id}--0', 'rlog.zst')
    lr = list(LogReader(p))
    rr = logio.read_log(p)
    assert len(lr) == rr.events_parsed > 1000
    assert not rr.truncated and rr.compression == 'zstd'
    assert [e.logMonoTime for e in lr] == [e.logMonoTime for e in rr.events]

  def test_truncated_zst(self, drive_dir, tmp_path):
    root, spec = drive_dir
    src = os.path.join(root, f'{spec.route_id}--0', 'rlog.zst')
    dst = str(tmp_path / 'rlog.zst')
    shutil.copy(src, dst)
    fx.truncate_file(dst, 0.5)
    rr = logio.read_log(dst)
    assert rr.truncated
    assert not (rr.decompress_complete and rr.parse_complete)
    assert not rr.decompress_complete
    assert rr.events_parsed > 0

  def test_raw_rlog_extension_and_partial_message(self, tmp_path):
    spec = fx.DriveSpec(n_segments=1, seg_len_s=2.0)
    evs = fx.drive_events(spec)[0]
    dat = fx.events_bytes(evs)
    p = str(tmp_path / 'x.rlog')
    _touch(p, dat)
    rr = logio.read_log(p)
    assert rr.compression == 'raw' and not rr.truncated and rr.events_parsed == len(evs)
    _touch(p, dat[:-7])
    rr = logio.read_log(p)
    assert rr.truncated and not rr.parse_complete and rr.parse_error
    assert rr.events_parsed == len(evs) - 1

  def test_bz2_and_multiframe_zstd(self, tmp_path):
    import bz2
    import zstandard
    spec = fx.DriveSpec(n_segments=1, seg_len_s=2.0)
    evs = fx.drive_events(spec)[0]
    dat = fx.events_bytes(evs)
    p = str(tmp_path / 'rlog.bz2')
    _touch(p, bz2.compress(dat))
    rr = logio.read_log(p)
    assert rr.compression == 'bz2' and not rr.truncated and rr.events_parsed == len(evs)
    half = len(evs) // 2
    a, b = fx.events_bytes(evs[:half]), fx.events_bytes(evs[half:])
    c = zstandard.ZstdCompressor(level=3)
    p = str(tmp_path / 'rlog.zst')
    _touch(p, c.compress(a) + c.compress(b))
    rr = logio.read_log(p)
    assert rr.decompress_complete and rr.events_parsed == len(evs)

  def test_empty_file(self, tmp_path):
    p = str(tmp_path / 'rlog')
    _touch(p, b'')
    rr = logio.read_log(p)
    assert rr.events_parsed == 0 and not rr.truncated

  def test_load_drive(self, drive_dir):
    root, spec = drive_dir
    d = logio.load_drive(segments.resolve_inputs([root]))
    assert d.gps_service == 'gpsLocationExternal'
    assert len(d.gps) == spec.n_segments * spec.seg_len_s * spec.gps_hz
    assert all(a.mono_s <= b.mono_s for a, b in zip(d.gps, d.gps[1:], strict=False))
    assert len(d.encode['narrowRoadEncodeIdx']) == 400
    assert d.encode['narrowRoadEncodeIdx'][0].log_seg == 0 and d.encode['narrowRoadEncodeIdx'][0].segment_num == 5
    assert d.car_vin == spec.vin and d.device_type == 'tici' and d.sensor == 'ar0231'
    assert d.bookmarks == [round((spec.mono0_s + 3.0) * 1e9), round((spec.mono0_s + 12.5) * 1e9)]
    assert len(d.clocks) == 2 and all(c.valid for c in d.clocks)
    assert d.calib[0].status == 'calibrated' and d.calib[0].height_m == pytest.approx(1.22)
    assert abs(d.accel[0].z - 9.81) < 0.2
    assert any(h.jam_ind == 20 for h in d.gnss_health) and any(len(h.cno) == 8 for h in d.gnss_health)
    s0, s1 = d.segments
    assert s0.sentinels.start_type == 'startOfRoute' and s0.sentinels.end_type == 'endOfSegment'
    assert s1.sentinels.start_type == 'startOfSegment' and s1.sentinels.end_type == 'endOfRoute'
    assert s0.sentinels.first_which == 'initData' and s0.sentinels.last_which == 'sentinel'
    assert s0.init.raw == s1.init.raw
    assert s0.init.dongle_id == spec.dongle_id and s0.init.params['HardwareSerial'] == b'SERIAL123456'
    assert s0.read.events == []  # dropped
    assert s0.mono_backsteps == []
    assert d.init is s0.init

  def test_load_drive_services_and_qlog(self, drive_dir):
    root, _ = drive_dir
    r = segments.resolve_inputs([root])
    d = logio.load_drive(r, services={'gps'}, keep_events=True)
    assert d.gps and not d.car and not d.encode
    assert d.segments[0].read.events
    q = logio.load_drive(r, prefer='qlog')
    assert q.log_kinds == {'qlog'} and len(q.gps) == 20 and len(q.encode['narrowRoadEncodeIdx']) == 400

  def test_gps_service_choice_qcom(self, tmp_path):
    spec = fx.DriveSpec(n_segments=1, gps_service='gpsLocation', gps_hz=1.0)
    fx.write_route(str(tmp_path), spec)
    d = logio.load_drive(segments.resolve_inputs([str(tmp_path)]))
    assert d.gps_service == 'gpsLocation' and d.gps[0].source == 'qcomdiag'

  def test_yaw_sign(self, tmp_path):
    spec = fx.DriveSpec(n_segments=1, turn_rate_dps=10.0)
    fx.write_route(str(tmp_path), spec)
    d = logio.load_drive(segments.resolve_inputs([str(tmp_path)]))
    w = math.radians(10.0)
    assert d.gyro[0].z == pytest.approx(w, rel=1e-5)
    assert d.vo[0].rot_z == pytest.approx(w, rel=1e-5)
    assert d.motion[0].yaw_rate == pytest.approx(w, rel=1e-5)
    # heading increases along the track
    c = [f.course_deg for f in d.gps]
    assert geo.wrap180(c[-1] - c[0]) > 50

  def test_backsteps(self, tmp_path):
    spec = fx.DriveSpec(n_segments=1, seg_len_s=2.0)
    segs = fx.drive_events(spec)
    g = [e for e in segs[0] if e.which() == 'carState']
    g[10].logMonoTime = g[5].logMonoTime - 1_000_000
    fx.write_route(str(tmp_path), spec, segs)
    d = logio.load_drive(segments.resolve_inputs([str(tmp_path)]))
    assert any(s == 'carState' for _, s, _ in d.segments[0].mono_backsteps)


# ---------------------------------------------------------------- gnss

def _gps_builder(**kw):
  e = log.Event.new_message()
  g = e.init(kw.pop('service', 'gpsLocationExternal'))
  for k, v in kw.items():
    setattr(g, k, v)
  return g


class TestGnss:
  def test_qcom_normalize(self):
    g = _gps_builder(service='gpsLocation', source='qcomdiag', latitude=1.0, longitude=2.0, horizontalAccuracy=0.0,
                     verticalAccuracy=1.2, hasFix=True, bearingAccuracyDeg=359.0, unixTimestampMillis=0)
    f = gnss.normalize('gpsLocation', 5_000_000_000, g)
    assert f.h_acc_m is None and f.sats is None and f.course_acc_deg is None and f.utc_ms is None
    assert f.mono_s == 5.0 and f.has_fix and gnss.usable(f)
    assert not gnss.usable(replace(f, has_fix=False))

  def test_ublox_normalize(self):
    g = _gps_builder(source='ublox', latitude=1.0, longitude=2.0, horizontalAccuracy=80.0, flags=1, hasFix=False, satelliteCount=7,
                     unixTimestampMillis=1000)
    f = gnss.normalize('gpsLocationExternal', 0, g)
    assert f.has_fix and f.h_acc_m == 80.0 and f.sats == 7 and f.utc_ms == 1000
    assert not gnss.usable(f)
    assert not gnss.usable(replace(f, h_acc_m=5.0, lat=0.0, lon=0.0))

  def _track(self, n=50, speed=10.0):
    out = []
    for i in range(n):
      lat, lon = geo.destination(34.0, -118.0, 90.0, speed * i * 0.1)
      out.append(gnss.GpsFix(i * 0.1, lat, lon, 0.0, speed, 90.0, 1.0, 2.0, 0.1, 1000 + i * 100, 'ublox', True, 'gpsLocationExternal', 10))
    return out

  def test_filter(self):
    t = self._track()
    t[5] = replace(t[5], has_fix=False)
    t[6] = replace(t[6], lat=0.0, lon=0.0)
    t[7] = replace(t[7], h_acc_m=99.0)
    t[8] = replace(t[8], lat=t[8].lat + 0.01)
    kept, drops = gnss.filter_fixes(t)
    assert drops == {'no_fix': 1, 'zero': 1, 'h_acc': 1, 'jump': 1}
    assert len(kept) == 46

  def test_interpolate_and_course(self):
    t = self._track()
    f = gnss.interpolate(t, 0.25)
    assert f is not None and f.lon == pytest.approx((t[2].lon + t[3].lon) / 2)
    assert gnss.interpolate(t, -1.0) is None and gnss.interpolate(t, 100.0) is None
    gap = t[:10] + t[40:]
    assert gnss.interpolate(gap, 2.0) is None
    c, s = gnss.course_at(t, 2.0)
    assert c == pytest.approx(90.0) and s == 1.0
    slow = [replace(x, speed=1.0, course_deg=0.0) for x in t]
    c, s = gnss.course_at(slow, 2.5)
    assert c == pytest.approx(90.0, abs=0.5) and s == 5.0
    c, s = gnss.course_at(slow, 0.05)
    assert c is None and s == 180.0
    # circular interpolation across north
    a = replace(t[0], course_deg=350.0)
    b = replace(t[1], course_deg=10.0)
    assert gnss.interpolate([a, b], 0.05).course_deg == pytest.approx(0.0, abs=1e-6) or \
      gnss.interpolate([a, b], 0.05).course_deg == pytest.approx(360.0, abs=1e-6)

  def test_decode_last_gps(self):
    spec = fx.DriveSpec()
    assert gnss.decode_last_gps({'LastGPSPosition': fx.last_gps_bytes(spec)}) == pytest.approx((34.0, -118.0))
    assert gnss.decode_last_gps({'LastGPSPosition': b'garbage'}) is None
    assert gnss.decode_last_gps({}) is None
    assert gnss.decode_last_gps({'LastGPSPosition': b'{"latitude": 1.5, "longitude": 2.5}'}) == (1.5, 2.5)


# ---------------------------------------------------------------- timebase

def _drive_gps(**kw):
  spec = fx.DriveSpec(n_segments=1, seg_len_s=60.0, **kw)
  segs = fx.drive_events(spec)
  out = []
  for evs in segs:
    for e in evs:
      w = e.which()
      if w in ('gpsLocationExternal', 'gpsLocation'):
        out.append(gnss.normalize(w, e.logMonoTime, getattr(e, w)))
  return spec, segs, out


class TestTimebase:
  def test_offset_and_drift(self):
    spec, _, fixes = _drive_gps(drift_ppm=50.0, gps_latency_s=0.1)
    tb = timebase.fit_timebase(fixes)
    assert tb.source == 'gnss-ublox' and len(tb.pieces) == 1 and 'TIMEBASE_BREAK' not in tb.flags
    for mono in (100.0, 130.0, 159.0):
      expected = spec.utc(mono - 0.1)  # logged 0.1 s after measurement
      assert abs(tb.utc(mono) - expected) < 0.002
    assert tb.drift_ppm == pytest.approx(50.0, abs=5.0)
    assert tb.uncertainty_s >= gnss.UBLOX_LATENCY_S
    assert tb.utc(100.0 - 119.0) is not None and tb.utc(100.0 - 200.0) is None
    tb2 = timebase.Timebase.from_json(json.loads(json.dumps(tb.to_json())))
    assert tb2.utc(130.0) == tb.utc(130.0)

  def test_break(self):
    spec, segs, _ = _drive_gps()
    fixes = []
    for e in segs[0]:
      if e.which() == 'gpsLocationExternal':
        g = e.gpsLocationExternal
        if e.logMonoTime / 1e9 > 130.0:
          g.unixTimestampMillis = g.unixTimestampMillis + 30_000
        fixes.append(gnss.normalize('gpsLocationExternal', e.logMonoTime, g))
    tb = timebase.fit_timebase(fixes)
    assert len(tb.pieces) == 2 and 'TIMEBASE_BREAK' in tb.flags
    assert abs(tb.utc(150.0) - (spec.utc(149.9) + 30)) < 0.002
    assert abs(tb.utc(110.0) - spec.utc(109.9)) < 0.002

  def test_outlier_rejected_no_break(self):
    _, _, fixes = _drive_gps()
    fixes[100] = replace(fixes[100], utc_ms=fixes[100].utc_ms + 5000)
    tb = timebase.fit_timebase(fixes)
    assert len(tb.pieces) == 1 and tb.n_rejected >= 1

  def test_qcom_flags_and_few(self):
    _, _, fixes = _drive_gps(gps_service='gpsLocation', gps_hz=1.0)
    tb = timebase.fit_timebase(fixes)
    assert tb.source == 'gnss-qcomdiag' and 'QCOM_LEAP_HARDCODED' in tb.flags
    assert tb.uncertainty_s >= gnss.QCOM_UTC_UNCERTAINTY_S
    tb = timebase.fit_timebase(fixes[:5])
    assert 'FEW_PAIRS' in tb.flags

  def test_system_clock_fallback_and_compare(self):
    spec = fx.DriveSpec(n_segments=1, seg_len_s=60.0, clock_offset_s=3.0)
    d_clocks = [logio.ClockSample(round(t * 1e9), round((spec.utc(t) + 3.0) * 1e9), True) for t in np.arange(100, 160, 10.0)]
    tb = timebase.fit_timebase([], d_clocks)
    assert tb.source == 'none' and tb.utc(100.0) is None
    tb = timebase.fit_timebase([], d_clocks, allow_system_clock=True)
    assert tb.source == 'system-clock' and 'SYSTEM_CLOCK_ONLY' in tb.flags and tb.uncertainty_s == 10.0
    _, _, fixes = _drive_gps(clock_offset_s=3.0)
    gtb = timebase.fit_timebase(fixes)
    cmp = timebase.compare_clocks(gtb, d_clocks)
    assert cmp['n'] == 6 and cmp['median_delta_s'] == pytest.approx(3.1, abs=0.01) and cmp['steps'] == []
    stepped = d_clocks[:3] + [replace(c, wall_ns=c.wall_ns + 3_600_000_000_000) for c in d_clocks[3:]]
    assert len(timebase.compare_clocks(gtb, stepped)['steps']) == 1

  def test_iso(self):
    assert timebase.iso_utc(0.0) == '1970-01-01T00:00:00.000Z'
    assert timebase.iso_utc(1.5, ms=False) == '1970-01-01T00:00:01Z'
    assert timebase.parse_iso_utc('2003-10-17T19:30:30Z') == timebase.parse_iso_utc('2003-10-17T12:30:30-07:00')
    assert timebase.parse_iso_utc(timebase.iso_utc(1_780_000_000.25)) == pytest.approx(1_780_000_000.25)


# ---------------------------------------------------------------- frames

class TestFrames:
  def test_frame_table_offset(self, drive_dir):
    root, _spec = drive_dir
    d = logio.load_drive(segments.resolve_inputs([root]), services={'encode'})
    tab = frames.build_frame_table(d.encode['narrowRoadEncodeIdx'], 'fcamera')
    assert len(tab) == 400
    assert {f.seg_num for f in tab} == {0, 1}
    f = frames.find_frame(tab, 1, 7)
    assert f is not None and f.frame_id == 207 and not f.keyframe
    assert frames.find_frame(tab, 1, 20).keyframe
    assert frames.frame_at(tab, f.ts_sof + 1000) == f
    assert frames.frame_at(tab, 10**15) is None
    # dedupe
    dup = frames.build_frame_table(d.encode['narrowRoadEncodeIdx'] * 2, 'fcamera')
    assert len(dup) == 400
    assert frames.expected_gop('qcamera') == 15 and frames.expected_gop('fcamera', 1928) == 30 and frames.expected_gop('fcamera', 1344) == 20

  @needs_ffmpeg
  def test_index_hevc(self, tmp_path):
    p = str(tmp_path / 'fcamera.hevc')
    fx.make_hevc(p, 60, gop=20)
    vi = frames.index_hevc(p)
    assert vi.n_frames == 60 and vi.keyframes == [0, 20, 40] and not vi.corrupt
    assert sum(vi.frame_sizes) == os.path.getsize(p) - 1
    assert (vi.width, vi.height) == (320, 240)
    fx.truncate_file(p, 0.5)
    vt = frames.index_hevc(p)
    assert vt.n_frames < 60

  @needs_ffmpeg
  def test_index_ts_and_stills(self, tmp_path):
    p = str(tmp_path / 'qcamera.ts')
    fx.make_ts(p, 45, gop=15, audio=True)
    vi = frames.index_ts(p)
    assert vi.n_frames == 45 and vi.keyframes == [0, 15, 30] and len(vi.pts_us) == 45
    info = frames.ffprobe_stream(p)
    assert info['has_audio'] and info['width'] == 526
    rgb, h = frames.extract_still(p, 10, str(tmp_path / 'a.jpg'))
    assert rgb.shape == (330, 526, 3) and len(h) == 64 and os.path.getsize(tmp_path / 'a.jpg') > 0
    with pytest.raises(IndexError):
      frames.extract_still(p, 1000)

  @needs_ffmpeg
  def test_extract_hevc_still(self, tmp_path):
    p = str(tmp_path / 'fcamera.hevc')
    fx.make_hevc(p, 30, gop=20)
    rgb, h1 = frames.extract_still(p, 25)
    _, h2 = frames.extract_still(p, 25)
    assert rgb.shape == (240, 320, 3) and h1 == h2
    with pytest.raises(IndexError):
      frames.extract_still(p, 30)

  @needs_ffmpeg
  def test_encode_entries_for_video(self, tmp_path):
    p = str(tmp_path / 'fcamera.hevc')
    fx.make_hevc(p, 40, gop=20)
    vi = frames.index_hevc(p)
    spec = fx.DriveSpec(n_segments=1)
    segs = fx.drive_events(spec)
    fx.encode_entries_for_video(vi, segs, 0, spec=spec)
    fx.write_route(str(tmp_path / 'r'), spec, segs)
    d = logio.load_drive(segments.resolve_inputs([str(tmp_path / 'r')]))
    tab = frames.build_frame_table(d.encode['narrowRoadEncodeIdx'], 'fcamera')
    assert [f.length for f in tab] == vi.frame_sizes
    assert [i for i, f in enumerate(tab) if f.keyframe] == vi.keyframes
    assert d.segments[0].sentinels.end_type == 'endOfRoute' and d.segments[0].sentinels.first_which == 'initData'


# ---------------------------------------------------------------- camera / geo / solar

class TestCameraGeo:
  def test_camera_model(self):
    m = camera.camera_model('tici', 'ar0231')
    assert m.hfov_deg == pytest.approx(40.0, abs=0.2)
    assert not m.fisheye and m.cx == 964.0
    q = camera.camera_model('tici', 'ar0231', 'qcamera')
    assert (q.width, q.height) == (526, 330) and q.hfov_deg == pytest.approx(m.hfov_deg, abs=0.01)
    o = camera.camera_model('tizi', 'os04c10', video_size=(1344, 760))
    assert o.width == 1344
    o2 = camera.camera_model('tizi', 'os04c10', video_size=(2688, 1520))
    assert o2.fx == pytest.approx(2 * o.fx)
    assert camera.camera_model('tici', 'ar0231', 'ecamera').fisheye
    with pytest.raises(KeyError):
      camera.camera_model('nope', 'ar0231')
    assert m.bearing_offset_deg(m.width) == pytest.approx(m.hfov_deg / 2)
    u, v = m.pixel_for_offset(10.0, 0.0)
    assert u > m.cx and v == m.cy
    assert m.pixel_for_offset(30.0, 0.0) is None and m.pixel_for_offset(95.0, 0.0) is None
    assert m.bearing_offset_deg(u) == pytest.approx(10.0)

  def test_camera_pose(self):
    c = logio.CalibSample(0, 'calibrated', (0.0, 0.01, 0.02), 1.2)
    az, pd, s, cal = camera.camera_pose(10.0, c)
    assert az == pytest.approx(10.0 - math.degrees(0.02)) and pd == pytest.approx(math.degrees(0.01)) and s == 1.0 and cal
    az, pd, s, cal = camera.camera_pose(359.0, replace(c, status='uncalibrated'))
    assert az == 359.0 and pd == 0.0 and s == 4.0 and not cal
    assert camera.camera_pose(5.0, None)[0] == 5.0

  def test_geo_basics(self):
    d = geo.haversine_m(0, 0, 0, 1)
    assert d == pytest.approx(111195.08, rel=1e-5)
    lat, lon = geo.destination(34.0, -118.0, 45.0, 1000.0)
    assert geo.haversine_m(34.0, -118.0, lat, lon) == pytest.approx(1000.0, rel=1e-6)
    assert geo.initial_bearing_deg(34.0, -118.0, lat, lon) == pytest.approx(45.0, abs=1e-6)
    assert geo.wrap180(190.0) == -170.0 and geo.wrap360(-10.0) == 350.0
    assert geo.circular_interp(350.0, 10.0, 0.5) == pytest.approx(0.0, abs=1e-9)
    assert geo.unwrap_deg([350.0, 10.0])[1] == pytest.approx(370.0)
    cd = geo.cumulative_distance_m([0, 0, 0], [0, 1, 2])
    assert cd[0] == 0 and cd[2] == pytest.approx(2 * d)
    e, n = geo.to_enu(34.0, -118.0, lat, lon)
    assert math.hypot(e, n) == pytest.approx(1000.0, rel=1e-3)
    assert geo.from_enu(34.0, -118.0, e, n) == pytest.approx((lat, lon))
    arr = geo.haversine_m(np.array([0.0, 0.0]), np.array([0.0, 0.0]), 0.0, np.array([1.0, 2.0]))
    assert arr.shape == (2,)
    assert geo.in_any_zone(34.0, -118.0, [(lat, lon, 1001.0)]) and not geo.in_any_zone(34.0, -118.0, [(lat, lon, 900.0)])
    ring = geo.ellipse_polygon(34.0, -118.0, np.diag([100.0 ** 2, 10.0 ** 2]), k=2.0)
    assert ring[0] == ring[-1] and len(ring) == 37
    assert max(geo.haversine_m(34.0, -118.0, a, b) for a, b in ring) == pytest.approx(200.0, rel=1e-3)

  def test_triangulate(self):
    tgt = geo.destination(34.0, -118.0, 30.0, 500.0)
    obs = []
    for brg_from_tgt in (200.0, 240.0, 280.0):
      o = geo.destination(tgt[0], tgt[1], brg_from_tgt, 500.0)
      obs.append((o[0], o[1], geo.initial_bearing_deg(o[0], o[1], tgt[0], tgt[1]), 1.0))
    t = geo.triangulate(obs)
    assert t.ok, t.reason
    assert geo.haversine_m(t.lat, t.lon, tgt[0], tgt[1]) < 1.0
    assert t.semi_major_m >= t.semi_minor_m >= 0 and len(t.residuals_m) == 3
    par = [(34.0, -118.0, 90.0, 1.0), (34.001, -118.0, 90.0, 1.0)]
    assert not geo.triangulate(par).ok
    assert not geo.triangulate(obs[:1]).ok
    behind = [(o[0], o[1], geo.wrap360(o[2] + 180.0), o[3]) for o in obs[:2]]
    tb = geo.triangulate(behind)
    assert not tb.ok and 'behind' in tb.reason

  def test_sun(self):
    t = timebase.parse_iso_utc('2003-10-17T19:30:30Z')
    az, el = solar.sun_position(t, 39.742476, -105.1786, refraction=False)
    assert az == pytest.approx(194.34, abs=0.1)
    assert 90.0 - el == pytest.approx(50.11, abs=0.1)
    _, el_r = solar.sun_position(t, 39.742476, -105.1786)
    assert el_r > el
    t = timebase.parse_iso_utc('2024-03-20T12:00:00Z')
    noons = np.arange(t - 1800, t + 1800, 10.0)
    _, els = solar.sun_position(noons, 0.0, 0.0)
    assert els.max() > 88.0
    assert solar.day_phase(10) == 'day' and solar.day_phase(-3) == 'civil twilight' and solar.day_phase(-30) == 'night'
    assert solar.shadow(180.0, 45.0)[0] == 0.0 and solar.shadow(180.0, 45.0)[1] == pytest.approx(1.0)
    assert solar.shadow(180.0, 0.2)[1] is None

  def test_solve_shadow(self):
    lat, lon = 39.742476, -105.1786
    t = timebase.parse_iso_utc('2003-10-17T19:30:30Z')
    az, el = solar.sun_position(t, lat, lon)
    saz, _ = solar.shadow(az, el)
    wins = solar.solve_shadow_azimuth(lat, lon, '2003-10-17', saz, 1.0)
    assert len(wins) == 1
    a, b = wins[0]
    assert a <= t <= b and b - a < 3600
    _, ela = solar.sun_position(a, lat, lon)
    assert ela > 0.5


# ---------------------------------------------------------------- evidence / report / export / privacy

class TestEvidenceExport:
  def test_canonical(self):
    a = {'b': 1, 'a': [1, {'z': 'é', 'y': 2}]}
    b = {'a': [1, {'y': 2, 'z': 'é'}], 'b': 1}
    assert evidence.canonical_json(a) == evidence.canonical_json(b)
    assert evidence.canonical_json(a) == '{"a":[1,{"y":2,"z":"é"}],"b":1}'.encode()

  def test_write_canonical_and_hash(self, tmp_path):
    import hashlib
    p = str(tmp_path / 'm.json')
    h = evidence.write_canonical(p, {'x': 1})
    data = open(p, 'rb').read()
    assert data.endswith(b'\n') and hashlib.sha256(data[:-1]).hexdigest() == h
    assert evidence.sha256_file(p) == hashlib.sha256(data).hexdigest()

  def test_salt(self, tmp_path):
    p = str(tmp_path / 'salt')
    s = evidence.load_or_create_salt(p)
    assert len(s) == 32 and oct(os.stat(p).st_mode & 0o777) == '0o600'
    assert evidence.load_or_create_salt(p) == s
    assert evidence.salted_hash(DONGLE, s) != evidence.salted_hash(DONGLE, b'x' * 32)
    assert DONGLE not in evidence.salted_hash(DONGLE, s)

  def test_ledger(self, tmp_path):
    f = tmp_path / 'case' / 'a.bin'
    _touch(str(f), b'abc')
    led = evidence.Ledger(str(tmp_path / 'case' / 'custody.jsonl'))
    for i in range(3):
      led.append('analyst', f'act{i}', [str(f)], [], 'test')
    ents = led.entries()
    assert [e['seq'] for e in ents] == [0, 1, 2] and ents[0]['prev_entry_sha256'] == '0' * 64
    assert ents[0]['inputs'][0]['path'] == 'a.bin' and ents[1]['prev_entry_sha256'] == ents[0]['entry_sha256']
    assert led.verify()[0]
    lines = open(led.path).read().splitlines()
    e1 = json.loads(lines[1])
    e1['note'] = 'tampered'
    lines[1] = evidence.canonical_json(e1).decode()
    open(led.path, 'w').write('\n'.join(lines) + '\n')
    ok, bad, msg = led.verify()
    assert not ok and bad == 1, msg

  def test_report(self, tmp_path):
    r = Report('t', '0.1.0', {'k': 1}, [{'path': 'a', 'sha256': None}],
               [Check('a', Status.PASS, 'fine'), Check('b', Status.WARN, 'meh', scope='seg 3', caveat='c', evidence={'x': np.float64(1.5)})],
               ['lim one'], evidence.utc_now_iso())
    assert r.exit_code() == 1
    r.checks.append(Check('c', Status.FAIL, 'bad'))
    assert r.exit_code() == 2
    p = str(tmp_path / 'r.json')
    r.to_json(p)
    d = json.load(open(p))
    assert d['checks'][1]['status'] == 'WARN' and d['checks'][1]['evidence']['x'] == 1.5 and d['limitations'] == ['lim one']
    con = r.to_console()
    assert 'STATUS' in con and 'LIMITATIONS' in con and 'seg 3' in con
    md = r.to_markdown()
    assert 'needs explanation' in md and 'lim one' in md
    for word in ('authentic', 'proves', 'fake'):
      assert word not in (md + con).lower()
    assert Report('t', '0', {}, [], [Check('a', Status.INFO, 'x')], [], '').exit_code() == 0

  def test_geojson_guard(self, tmp_path):
    fc = export.feature_collection([export.line_feature([(34.0, -118.0), (34.1, -118.1)], {'name': 'x'}, export.COLORS['good']),
                                    export.point_feature(34.0, -118.0, {'n': 1}),
                                    export.polygon_feature([(34.0, -118.0), (34.1, -118.0), (34.1, -118.1)], {}, export.COLORS['bad'])],
                                   {'tool': 't'})
    p = str(tmp_path / 'a.geojson')
    export.write_geojson(p, fc, identifiers=[DONGLE])
    d = json.load(open(p))
    assert d['features'][0]['geometry']['coordinates'][0] == [-118.0, 34.0]
    assert d['features'][0]['properties']['stroke'] == '#2e7d32' and d['features'][0]['properties']['stroke-width'] == 4
    ring = d['features'][2]['geometry']['coordinates'][0]
    assert ring[0] == ring[-1]
    fc['metadata']['route'] = f'{DONGLE.upper()}|{ROUTE}'
    p2 = str(tmp_path / 'b.geojson')
    with pytest.raises(export.IdentifierLeak):
      export.write_geojson(p2, fc, identifiers=[DONGLE])
    assert not os.path.exists(p2) and not os.path.exists(p2 + '.tmp')
    export.assert_no_identifiers(b'abc12', ['abc12'])  # < 6 chars ignored

  def test_gpx_kml(self, tmp_path):
    import xml.etree.ElementTree as ET
    pts = [export.TrackPoint(34.0 + i * 1e-4, -118.0, 100.0, 1_780_000_000.0 + i, 10.0, 0.0, 1.5, 'ublox') for i in range(5)]
    p = str(tmp_path / 't.gpx')
    export.write_gpx(p, [pts[:3], pts[3:]], [export.Waypoint(34.0, -118.0, 1_780_000_000.0, 'bm', 'note')], identifiers=[DONGLE])
    root = ET.parse(p).getroot()
    ns = {'g': export.GPX_NS, 'o': export.OSINT_NS}
    assert len(root.findall('g:trk/g:trkseg', ns)) == 2
    assert root.find('g:trk/g:trkseg/g:trkpt/g:extensions/o:hacc', ns).text == '1.50'
    assert root.find('g:wpt/g:name', ns).text == 'bm'
    with pytest.raises(export.IdentifierLeak):
      export.write_gpx(str(tmp_path / 'x.gpx'), [pts], [export.Waypoint(34.0, -118.0, None, DONGLE, '')], identifiers=[DONGLE])
    kids = [export.kml_gx_track(pts, 'track'), export.kml_linestring([(34.0, -118.0), (34.1, -118.0)], 'l', '#c62828'),
            export.kml_placemark_point(34.0, -118.0, 'p', 'd', 1_780_000_000.0),
            export.kml_polygon([(34.0, -118.0), (34.1, -118.0), (34.1, -118.1)], 'poly', '#1565c0', 0.3),
            export.kml_photo_overlay('still.jpg', 34.0, -118.0, 1.2, 45.0, 90.0, 0.0, 40.0, 25.0, name='po')]
    p = str(tmp_path / 'a.kml')
    export.write_kml(p, kids, 'doc', identifiers=[DONGLE])
    root = ET.parse(p).getroot()
    k = {'k': export.KML_NS, 'gx': export.GX_NS}
    assert len(root.findall('.//gx:Track/k:when', k)) == 5 and len(root.findall('.//gx:Track/gx:coord', k)) == 5
    assert root.find('.//k:ViewVolume/k:leftFov', k).text == '-20.000'
    assert root.find('.//k:LineString/../k:Style/k:LineStyle/k:color', k).text == 'ff2828c6'
    p = str(tmp_path / 'a.csv')
    export.write_csv(p, ['a', 'b'], [[1, 2]], identifiers=[DONGLE])
    assert open(p).read() == 'a,b\n1,2\n'

  def test_privacy(self, drive_dir):
    root, spec = drive_dir
    d = logio.load_drive(segments.resolve_inputs([root]), services=set())
    ids = privacy.collect_identifiers(d.init, d.car_vin)
    for x in (spec.dongle_id, 'SERIAL123456', 'octo-tester', spec.vin):
      assert x in ids
    assert all(len(x) >= 6 for x in ids)
    assert privacy.collect_identifiers(None, None) == []
    fields = set(log.Event.schema.union_fields)
    assert set(privacy.DROP_SERVICES_ALWAYS) <= fields and 'cabinEncodeIdx' in privacy.DROP_SERVICES_ALWAYS
    assert set(privacy.DROP_SERVICES_PUBLIC) <= fields
    assert privacy.is_sensitive_command('lsblk -o NAME,SERIAL') and privacy.is_sensitive_command('SOM ID')
    assert privacy.is_sensitive_kernel_arg('androidboot.serialno=X') and not privacy.is_sensitive_kernel_arg('console=ttyMSM0')
    assert gnss.decode_last_gps(d.init.params) == pytest.approx((spec.lat0, spec.lon0))


# ---------------------------------------------------------------- fault helpers

class TestFaults:
  def test_shift_and_scale(self):
    spec = fx.DriveSpec(n_segments=1, gps_noise_m=0.0)
    segs = fx.drive_events(spec)
    fx.shift_gps(segs, 105.0, 0.01, 0.0)
    lats = [(e.logMonoTime / 1e9, e.gpsLocationExternal.latitude) for e in segs[0] if e.which() == 'gpsLocationExternal']
    assert all(lat > 34.005 for t, lat in lats if t >= 105.0) and all(lat < 34.005 for t, lat in lats if t < 105.0)
    segs = fx.drive_events(spec)
    fx.scale_gps_speed(segs, 2.0)
    g = [e.gpsLocationExternal for e in segs[0] if e.which() == 'gpsLocationExternal']
    assert g[0].speed == pytest.approx(20.0)
    dist = geo.haversine_m(g[0].latitude, g[0].longitude, g[-1].latitude, g[-1].longitude)
    assert dist == pytest.approx(2 * 10.0 * (len(g) - 1) / spec.gps_hz, rel=1e-3)
    fx.drop_events(segs, 0, lambda e: e.which() == 'carState')
    assert not any(e.which() == 'carState' for e in segs[0])

  def test_flip_byte(self, tmp_path):
    p = str(tmp_path / 'f')
    _touch(p, b'\x00\x01')
    fx.flip_byte(p, 1)
    assert open(p, 'rb').read() == b'\x00\xfe'
