import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.tools.osint import geolocate as gl
from openpilot.tools.osint.common import camera, evidence, export, frames, geo, gnss, timebase
from openpilot.tools.osint.common import fixtures as fx

HAVE_FFMPEG = shutil.which('ffmpeg') is not None and shutil.which('ffprobe') is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason='ffmpeg/ffprobe not installed')

GPX = f'{{{export.GPX_NS}}}'
KML = f'{{{export.KML_NS}}}'
GX = f'{{{export.GX_NS}}}'
GPS_SERVICES = ('gpsLocationExternal', 'gpsLocation')
VIDEO_FRAMES = 200  # 10 s segments at 20 fps
VIDEO_SIZE = (320, 240)


# ---------------------------------------------------------------- helpers

@pytest.fixture(scope='module')
def hevc(tmp_path_factory):
  if not HAVE_FFMPEG:
    pytest.skip('ffmpeg/ffprobe not installed')
  p = str(tmp_path_factory.mktemp('video') / 'fcamera.hevc')
  fx.make_hevc(p, VIDEO_FRAMES, gop=20, size=VIDEO_SIZE)
  return p, frames.index_hevc(p)


def _spec(**kw):
  base = {'heading_deg': 90.0, 'speed_mps': 10.0, 'calib_yaw_rad': 0.02, 'lat0': 34.0}
  base.update(kw)
  return fx.DriveSpec(**base)


def _route(tmp_path, spec, mutate=None, video=None, name='route'):
  segs = fx.drive_events(spec)
  if video is not None:
    for s in range(spec.n_segments):
      fx.encode_entries_for_video(video[1], segs, s, spec=spec)
  if mutate is not None:
    mutate(segs)
  root = str(tmp_path / name)
  fx.write_route(root, spec, segs=segs)
  if video is not None:
    for s in range(spec.n_segments):
      shutil.copy(video[0], os.path.join(root, f'{spec.route_id}--{s}', 'fcamera.hevc'))
  return root


def _gps(segs):
  for evs in segs:
    for e in evs:
      w = e.which()
      if w in GPS_SERVICES:
        yield e, getattr(e, w)


def _drop_gps(t_from, t_to):
  def m(segs):
    for s in range(len(segs)):
      fx.drop_events(segs, s, lambda e: e.which() in GPS_SERVICES and t_from <= e.logMonoTime / 1e9 < t_to)
  return m


def _insert(evs, e):
  evs.insert(len(evs) - 1, e)  # keep the end sentinel last


def _filtered_count(spec, mutate=None, **kw):
  segs = fx.drive_events(spec)
  if mutate is not None:
    mutate(segs)
  fixes = [gnss.normalize(e.which(), e.logMonoTime, g) for e, g in _gps(segs)]
  return len(gnss.filter_fixes(sorted(fixes, key=lambda f: f.mono_s), **kw)[0])


def _gpx(path):
  root = ET.parse(path).getroot()
  segs = root.findall(f'{GPX}trk/{GPX}trkseg')
  return root, segs, [p for s in segs for p in s.findall(f'{GPX}trkpt')]


def _track(tmp_path, root, *extra):
  prefix = str(tmp_path / 'out' / 'mytrack')
  rc = gl.main(['track', root, '-o', prefix, *extra])
  return rc, prefix


def _geojson(path):
  with open(path) as f:
    return json.load(f)


def _rgb_sha(video, idx):
  from openpilot.tools.lib.framereader import FrameReader
  fr = FrameReader(video, pix_fmt='rgb24')
  rgb = np.asarray(fr.get(idx), dtype=np.uint8)
  if rgb.ndim == 1 or rgb.shape[-1] != 3:
    rgb = rgb.reshape(fr.h, fr.w, 3)
  return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def _no_identifiers(paths, spec):
  for p in paths:
    with open(p, 'rb') as f:
      data = f.read()
    for ident in (spec.dongle_id, spec.vin, 'SERIAL123456', 'octo-tester'):
      assert ident.encode() not in data, (p, ident)
      assert ident.lower().encode() not in data.lower(), (p, ident)


# ---------------------------------------------------------------- pure helpers

class TestHelpers:
  def test_merge_bookmarks(self):
    s = [int(x * 1e9) for x in (2.0, 4.0, 15.0, 15.5, 40.0)]
    assert gl.merge_bookmarks(s, 10) == [s[0], s[2], s[4]]
    assert gl.merge_bookmarks(s, 0) == s
    assert gl.merge_bookmarks([], 10) == []

  def test_parse_zone_and_pick(self):
    z = gl.parse_zone('34.1,-118.2,250')
    assert (z.lat, z.lon, z.radius_m) == (34.1, -118.2, 250)
    with pytest.raises(argparse.ArgumentTypeError):
      gl.parse_zone('34,-118')
    with pytest.raises(argparse.ArgumentTypeError):
      gl.parse_zone('95,0,10')
    with pytest.raises(argparse.ArgumentTypeError):
      gl.parse_zone('34,-118,0')
    assert gl.parse_pick('1:20:100.5') == (1, 20, 100.5)
    with pytest.raises(argparse.ArgumentTypeError):
      gl.parse_pick('1:20')

  def test_acc_class_and_runs(self):
    assert [gl.acc_class(x) for x in (None, 3, 10, 20, 31)] == ['neutral', 'good', 'good', 'warn', 'bad']
    def mk(h, t):
      return gl.TPoint(gnss.GpsFix(t, 34, -118 + t * 1e-4, 0, 10, 90, None, h, None, None, 'ublox', True, 'x', 10), None, 0)
    seg = [mk(h, t) for t, h in enumerate([1, 1, 20, 20, 20, None, None])]
    runs = gl.acc_runs(seg)
    assert [c for c, _ in runs] == ['good', 'warn', 'neutral']
    # continuous: each run ends where the next begins
    assert runs[0][1][-1] is runs[1][1][0] and runs[1][1][-1] is runs[2][1][0]

  def test_long_stops(self):
    def mk(t, v):
      return gl.TPoint(gnss.GpsFix(t, 34, -118, 0, v, 0, None, 2, None, None, 'ublox', True, 'x', 10), None, 0)
    pts = [mk(t, 10) for t in range(10)] + [mk(10 + t, 0.1) for t in range(0, 700, 10)] + [mk(800 + t, 10) for t in range(5)]
    stops = gl.long_stops(pts)
    assert len(stops) == 1 and stops[0][2] > 600
    assert gl.long_stops(pts[:20]) == []

  def test_mono_for_utc_inverts_pieces(self):
    tb = timebase.Timebase('gnss-ublox', [timebase.Piece(100, 200, 1e9, 1.0001, 50, 0, 0), timebase.Piece(300, 400, 1e9 + 5, 1.0, 50, 0, 0)],
                           0.2)
    for m in (150.0, 350.0):
      assert gl.mono_for_utc(tb, tb.utc(m)) == pytest.approx(m, abs=1e-6)
    assert gl.mono_for_utc(tb, tb.pieces[1].utc(1000.0)) is None
    assert gl.mono_for_utc(timebase.Timebase('none'), 1e9) is None

  def test_cone_ring(self):
    ring = gl.cone_ring(34, -118, 90, 40, 300)
    assert len(ring) == gl.CONE_ARC_POINTS + 2 and ring[0] == ring[-1]
    b = [geo.initial_bearing_deg(34, -118, *p) for p in ring[1:-1]]
    assert b[0] == pytest.approx(70, abs=0.01) and b[-1] == pytest.approx(110, abs=0.01)
    assert all(geo.haversine_m(34, -118, *p) == pytest.approx(300, abs=0.5) for p in ring[1:-1])

  def test_privacy_filter_reasons(self):
    pf = gl.PrivacyFilter(100, 50, [gl.Zone(34.5, -118, 200)], 300, (34.0, -117.0), 1000, (10.0, 10.0), (20.0, 20.0))
    assert pf.reason(0, 0, 10) == 'trim_start'
    assert pf.reason(0, 0, 990) == 'trim_end'
    # straight-line distance from the ends also counts (a loop back past the start)
    assert pf.reason(10.0, 10.0005, 500) == 'trim_start'
    assert pf.reason(20.0, 20.0003, 500) == 'trim_end'
    assert gl.PrivacyFilter(0, 0, start=(10.0, 10.0)).reason(10.0, 10.0, 0) is None
    assert pf.reason(34.5, -118.001, 500) == 'exclude_zone'
    assert pf.reason(34.0, -117.001, 500) == 'exclude_last_gps'
    assert pf.reason(-10, -10, 500) is None
    meta = json.dumps(pf.metadata())
    assert '34.5' not in meta and '117' not in meta  # radii only, never zone coordinates


# ---------------------------------------------------------------- track

class TestTrack:
  def test_basic_outputs(self, tmp_path):
    spec = _spec()
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root)
    assert rc == 0
    for ext in ('gpx', 'kml', 'geojson'):
      assert os.path.exists(f'{prefix}.{ext}')
    assert 'route' not in os.path.basename(prefix) and spec.route_id not in str(os.listdir(tmp_path / 'out'))
    gpx_root, segs, pts = _gpx(f'{prefix}.gpx')
    assert len(segs) == 1
    assert len(pts) == _filtered_count(spec)
    assert all(p.find(f'{GPX}time') is not None and p.find(f'{GPX}ele') is not None for p in pts)
    assert 'ellipsoidal' in gpx_root.get('creator')
    k = ET.parse(f'{prefix}.kml').getroot()
    tracks = k.findall(f'.//{GX}Track')
    assert len(tracks) == 1
    whens, coords = tracks[0].findall(f'{KML}when'), tracks[0].findall(f'{GX}coord')
    assert len(whens) == len(coords) == len(pts)
    assert k.find(f'.//{KML}LineString') is not None
    gj = _geojson(f'{prefix}.geojson')
    lines = [f for f in gj['features'] if f['geometry']['type'] == 'LineString']
    assert len(lines) == 1
    p = lines[0]['properties']
    assert p['n_points'] == len(pts) and p['gps_source'] == 'ublox' and p['h_acc_median'] == pytest.approx(1.5)
    assert p['utc_start'].endswith('Z') and p['utc_end'] > p['utc_start']
    md = gj['metadata']
    assert md['tool'] == 'geolocate' and md['timebase']['source'] == 'gnss-ublox' and md['limitations']
    assert 'ellipsoidal' in md['altitude'] and md['thresholds']['SEG_GAP_S'] == 5.0

  def test_no_identifiers_in_outputs(self, tmp_path):
    spec = _spec(bookmarks_s=(5.0,))
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root, '--points')
    assert rc == 0
    _no_identifiers([f'{prefix}.{e}' for e in ('gpx', 'kml', 'geojson')], spec)

  def test_points_keep_raw_gnss_time(self, tmp_path):
    spec = _spec()
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root, '--points', '--format', 'geojson')
    assert rc == 0 and not os.path.exists(f'{prefix}.gpx')
    pts = [f for f in _geojson(f'{prefix}.geojson')['features'] if f['geometry']['type'] == 'Point']
    assert len(pts) == _filtered_count(spec)
    assert all(isinstance(f['properties']['utc_gnss_raw'], int) and f['properties']['utc'] for f in pts)

  def test_gps_gap_splits_segments(self, tmp_path):
    spec = _spec()
    root = _route(tmp_path, spec, mutate=_drop_gps(103.0, 113.0))
    rc, prefix = _track(tmp_path, root)
    assert rc == 0
    _, segs, _ = _gpx(f'{prefix}.gpx')
    assert len(segs) == 2
    lines = [f for f in _geojson(f'{prefix}.geojson')['features'] if f['geometry']['type'] == 'LineString']
    assert len(lines) == 2

  def test_qcom_null_hacc(self, tmp_path):
    spec = _spec(gps_service='gpsLocation')
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root)
    assert rc == 0
    _, _, pts = _gpx(f'{prefix}.gpx')
    assert pts and all(p.find(f'.//{{{export.OSINT_NS}}}hacc') is None for p in pts)
    gj = _geojson(f'{prefix}.geojson')
    line = next(f for f in gj['features'] if f['geometry']['type'] == 'LineString')
    assert line['properties']['h_acc_median'] is None and line['properties']['gps_source'] == 'qcomdiag'
    assert gj['metadata']['timebase']['source'] == 'gnss-qcomdiag'

  def test_no_fix_removed(self, tmp_path):
    spec = _spec()

    def mutate(segs):
      for k, (_, g) in enumerate(_gps(segs)):
        if k % 4 == 0:
          g.hasFix = False
          g.flags = 0
    root = _route(tmp_path, spec, mutate=mutate)
    rc, prefix = _track(tmp_path, root)
    assert rc == 0
    _, _, pts = _gpx(f'{prefix}.gpx')
    n = _filtered_count(spec, mutate)
    assert len(pts) == n and n < _filtered_count(spec) * 0.8

  def test_trim_start(self, tmp_path):
    spec = _spec(n_segments=3)
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root, '--trim-start-m', '200', '--trim-end-m', '0')
    assert rc == 0
    _, _, pts = _gpx(f'{prefix}.gpx')
    start = spec.position(spec.mono0_s)
    # the route is ~300 m long; GPS noise is 0.5 m
    assert pts and all(geo.haversine_m(start[0], start[1], float(p.get('lat')), float(p.get('lon'))) >= 198 for p in pts)
    assert len(pts) > 80

  def test_trim_start_and_end(self, tmp_path):
    spec = _spec()
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root, '--trim-start-m', '50', '--trim-end-m', '50')
    assert rc == 0
    _, _, pts = _gpx(f'{prefix}.gpx')
    start, end = spec.position(spec.mono0_s), spec.position(spec.end_mono_s)
    d0 = [geo.haversine_m(*start, float(p.get('lat')), float(p.get('lon'))) for p in pts]
    d1 = [geo.haversine_m(*end, float(p.get('lat')), float(p.get('lon'))) for p in pts]
    assert pts and min(d0) >= 48 and min(d1) >= 48
    md = _geojson(f'{prefix}.geojson')['metadata']
    assert md['privacy']['trim_start_m'] == 50 and md['drops']['privacy']['trim_start'] > 0

  def test_trim_everything_exits_2(self, tmp_path):
    root = _route(tmp_path, _spec())
    rc, prefix = _track(tmp_path, root, '--trim-start-m', '5000')
    assert rc == 2 and not os.path.exists(f'{prefix}.gpx')

  def test_exclude_last_gps(self, tmp_path):
    spec = _spec()
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root, '--exclude-last-gps', '100')
    assert rc == 0
    last = gnss.decode_last_gps({'LastGPSPosition': fx.last_gps_bytes(spec)})
    _, _, pts = _gpx(f'{prefix}.gpx')
    assert pts and all(geo.haversine_m(*last, float(p.get('lat')), float(p.get('lon'))) > 100 for p in pts)
    md = _geojson(f'{prefix}.geojson')['metadata']
    assert md['privacy']['exclude_last_gps_m'] == 100 and md['privacy']['last_gps_position_found'] is True
    # 300 m covers the whole ~200 m route
    rc, _ = _track(tmp_path, root, '--exclude-last-gps', '300')
    assert rc == 2

  def test_exclude_last_gps_missing_warns(self, tmp_path, capsys):
    root = _route(tmp_path, _spec(sensitive=False))
    rc, _ = _track(tmp_path, root, '--exclude-last-gps', '100')
    assert rc == 0 and 'LastGPSPosition' in capsys.readouterr().err

  def test_exclude_zone_splits_and_hides_coords(self, tmp_path):
    spec = _spec()
    root = _route(tmp_path, spec)
    zlat, zlon = spec.position(spec.mono0_s + 10.0)  # middle of the route
    rc, prefix = _track(tmp_path, root, '--exclude', f'{zlat:.7f},{zlon:.7f},30', '--points')
    assert rc == 0
    _, segs, pts = _gpx(f'{prefix}.gpx')
    assert len(segs) == 2  # never a line drawn across the zone
    assert all(geo.haversine_m(zlat, zlon, float(p.get('lat')), float(p.get('lon'))) > 30 for p in pts)
    md = _geojson(f'{prefix}.geojson')['metadata']
    assert md['privacy']['exclude_zone_radii_m'] == [30.0] and md['drops']['privacy']['exclude_zone'] > 0
    with open(f'{prefix}.geojson') as f:
      meta_txt = json.dumps(json.load(f)['metadata'])
    assert f'{zlat:.5f}' not in meta_txt

  def test_long_stop_warning(self, tmp_path, capsys):
    spec = _spec(speed_mps=0.0, n_segments=1, seg_len_s=960.0, gps_hz=1.0, encode=False, camera_states=False, car_state=False,
                 imu=False, camera_odometry=False, clocks=False)
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root, '--format', 'geojson')
    assert rc == 0
    err = capsys.readouterr().err
    assert 'long stop' in err and 'possible residence/workplace' in err and 'consider --exclude' in err
    with open(f'{prefix}.geojson') as f:
      assert 'long stop' not in f.read()  # console only

  def test_no_time_source(self, tmp_path, capsys):
    spec = _spec()

    def mutate(segs):
      for _, g in _gps(segs):
        g.unixTimestampMillis = 0
    root = _route(tmp_path, spec, mutate=mutate)
    rc, prefix = _track(tmp_path, root)
    assert rc == 0
    assert 'no time source' in capsys.readouterr().err
    _, _, pts = _gpx(f'{prefix}.gpx')
    assert pts and all(p.find(f'{GPX}time') is None for p in pts)
    assert ET.parse(f'{prefix}.kml').getroot().find(f'.//{GX}Track') is None

  def test_no_gps_exits_2(self, tmp_path):
    root = _route(tmp_path, _spec(), mutate=_drop_gps(0, 1e9))
    rc, prefix = _track(tmp_path, root)
    assert rc == 2 and not os.path.exists(f'{prefix}.gpx')

  def test_bad_format(self, tmp_path):
    root = _route(tmp_path, _spec())
    rc, _ = _track(tmp_path, root, '--format', 'shp')
    assert rc == 2

  def test_bookmark_waypoints_and_kml_colors(self, tmp_path):
    spec = _spec(bookmarks_s=(5.0, 16.0))

    def mutate(segs):  # second half of the drive with 20 m accuracy -> a 'warn' run
      for e, g in _gps(segs):
        if e.logMonoTime / 1e9 > 110:
          g.horizontalAccuracy = 20.0
    root = _route(tmp_path, spec, mutate=mutate)
    rc, prefix = _track(tmp_path, root)
    assert rc == 0
    wpts = ET.parse(f'{prefix}.gpx').getroot().findall(f'{GPX}wpt')
    assert [w.find(f'{GPX}name').text for w in wpts] == ['bookmark 1', 'bookmark 2']
    k = ET.parse(f'{prefix}.kml').getroot()
    names = [n.text for n in k.findall(f'.//{KML}Placemark/{KML}name')]
    assert 'bookmark 1' in names and any('accuracy good' in n for n in names) and any('accuracy warn' in n for n in names)

  def test_bookmark_waypoint_inside_zone_dropped(self, tmp_path):
    spec = _spec(bookmarks_s=(1.0, 15.0))
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root, '--trim-start-m', '50')
    assert rc == 0
    wpts = ET.parse(f'{prefix}.gpx').getroot().findall(f'{GPX}wpt')
    assert [w.find(f'{GPX}name').text for w in wpts] == ['bookmark 2']


# ---------------------------------------------------------------- bookmarks

@needs_ffmpeg
class TestBookmarks:
  def test_merge_positions_and_stills(self, tmp_path, hevc):
    spec = _spec(bookmarks_s=(2.0, 4.0, 15.0))
    root = _route(tmp_path, spec, video=hevc)
    out = str(tmp_path / 'bm')
    rc = gl.main(['bookmarks', root, '-o', out, '--merge-window', '10'])
    assert rc == 0
    gj = _geojson(os.path.join(out, 'bookmarks.geojson'))
    feats = gj['features']
    assert len(feats) == 2
    assert gj['metadata']['caveat'] == gl.BOOKMARK_CAVEAT
    expect = [(2.0, 0, 40), (15.0, 1, 100)]
    for f, (b, seg, idx) in zip(feats, expect, strict=True):
      p = f['properties']
      lat, lon = spec.position(spec.mono0_s + b)
      assert geo.haversine_m(lat, lon, p['lat'], p['lon']) < 2.0
      lo, la = f['geometry']['coordinates']
      assert geo.haversine_m(lat, lon, la, lo) < 2.0
      assert (p['seg_num'], p['frame_idx']) == (seg, idx)
      assert p['speed_mps'] == pytest.approx(10, abs=0.01) and p['course_deg'] == pytest.approx(90, abs=0.01)
      assert p['camera_azimuth_deg'] == pytest.approx(90 - math.degrees(0.02), abs=0.01)
      assert p['h_acc_m'] == 1.5 and p['gps_source'] == 'ublox' and p['utc_iso'].endswith('Z')
      assert p['uncertainty_s'] == pytest.approx(0.2) and p['note'] == ''
      still = os.path.join(out, p['still'])
      assert os.path.exists(still)
      with open(still, 'rb') as fh:
        assert fh.read(2) == b'\xff\xd8'
      video = os.path.join(root, f'{spec.route_id}--{seg}', 'fcamera.hevc')
      assert p['still_sha256'] == _rgb_sha(video, idx)
      assert p['video_sha256'] == evidence.sha256_file(video)
    with open(os.path.join(out, 'bookmarks.csv'), newline='') as f:
      rows = list(csv.DictReader(f))
    assert len(rows) == 2 and rows[0]['id'] == '1' and set(gl.BOOKMARK_HEADER) == set(rows[0])
    _no_identifiers([os.path.join(out, 'bookmarks.geojson'), os.path.join(out, 'bookmarks.csv')], spec)

  def test_no_stills(self, tmp_path, hevc):
    spec = _spec(bookmarks_s=(2.0,))
    root = _route(tmp_path, spec, video=hevc)
    out = str(tmp_path / 'bm')
    assert gl.main(['bookmarks', root, '-o', out, '--no-stills']) == 0
    p = _geojson(os.path.join(out, 'bookmarks.geojson'))['features'][0]['properties']
    assert p['still'] is None and not os.path.exists(os.path.join(out, 'stills'))

  def test_no_gps_null_geometry(self, tmp_path, hevc, capsys):
    spec = _spec(bookmarks_s=(2.0, 15.0))
    root = _route(tmp_path, spec, video=hevc, mutate=_drop_gps(0, 1e9))
    out = str(tmp_path / 'bm')
    rc = gl.main(['bookmarks', root, '-o', out])
    assert rc == 2
    feats = _geojson(os.path.join(out, 'bookmarks.geojson'))['features']
    assert len(feats) == 2 and all(f['geometry'] is None and f['properties']['lat'] is None for f in feats)
    assert all(f['properties']['utc_iso'] is None for f in feats)
    assert 'geometry is null' in capsys.readouterr().err

  def test_gps_gap_at_one_bookmark(self, tmp_path, hevc, capsys):
    spec = _spec(bookmarks_s=(2.0, 15.0))
    root = _route(tmp_path, spec, video=hevc, mutate=_drop_gps(100.5, 104.0))
    out = str(tmp_path / 'bm')
    assert gl.main(['bookmarks', root, '-o', out]) == 0
    feats = _geojson(os.path.join(out, 'bookmarks.geojson'))['features']
    assert feats[0]['geometry'] is None and feats[1]['geometry']['type'] == 'Point'
    assert feats[0]['properties']['still'] is not None  # the still is still extracted
    assert 'bookmark 1' in capsys.readouterr().err

  def test_stopped_no_camera_azimuth(self, tmp_path, hevc):
    spec = _spec(bookmarks_s=(2.0,), speed_mps=1.0)
    root = _route(tmp_path, spec, video=hevc)
    out = str(tmp_path / 'bm')
    assert gl.main(['bookmarks', root, '-o', out, '--no-stills']) == 0
    p = _geojson(os.path.join(out, 'bookmarks.geojson'))['features'][0]['properties']
    assert p['camera_azimuth_deg'] is None and p['lat'] is not None


class TestThumbnails:
  JPEG = b'\xff\xd8\xff\xe0' + b'thumbnail-bytes' * 10 + b'\xff\xd9'

  def _add_thumbs(self, spec):
    def mutate(segs):
      for s, evs in enumerate(segs):
        for k, t in enumerate((1.0, 6.0)):
          mono = spec.mono0_s + s * spec.seg_len_s + t
          e = log.Event.new_message()
          e.logMonoTime = round(mono * 1e9)
          th = e.init('thumbnail')
          th.frameId = s * 200 + k
          th.timestampEof = round(mono * 1e9)
          th.thumbnail = self.JPEG if k == 0 else b'not a jpeg'
          _insert(evs, e)
    return mutate

  def test_thumbnail_written_as_is(self, tmp_path):
    spec = _spec(bookmarks_s=(2.0, 16.5))
    root = _route(tmp_path, spec, mutate=self._add_thumbs(spec))
    out = str(tmp_path / 'bm')
    assert gl.main(['bookmarks', root, '-o', out, '--camera', 'thumbnail']) == 0
    feats = _geojson(os.path.join(out, 'bookmarks.geojson'))['features']
    p0, p1 = feats[0]['properties'], feats[1]['properties']
    with open(os.path.join(out, p0['still']), 'rb') as f:
      assert f.read() == self.JPEG
    assert p0['still_sha256'] == hashlib.sha256(self.JPEG).hexdigest() and p0['video_sha256'] is None
    assert p0['still_source'] == 'thumbnail' and p0['still_offset_s'] == pytest.approx(-1.0)
    # the non-JPEG thumbnail at 16.0 s is skipped; the JPEG at 11.0 s is used
    assert p1['still_offset_s'] == pytest.approx(-5.5)

  def test_fallback_to_thumbnail_without_video(self, tmp_path):
    spec = _spec(bookmarks_s=(2.0,))
    root = _route(tmp_path, spec, mutate=self._add_thumbs(spec))
    out = str(tmp_path / 'bm')
    assert gl.main(['bookmarks', root, '-o', out]) == 0
    p = _geojson(os.path.join(out, 'bookmarks.geojson'))['features'][0]['properties']
    assert p['still_source'] == 'thumbnail' and p['seg_num'] == 0 and p['frame_idx'] == 40

  def test_no_thumbnail_no_still(self, tmp_path, capsys):
    spec = _spec(bookmarks_s=(2.0,))
    root = _route(tmp_path, spec)
    out = str(tmp_path / 'bm')
    assert gl.main(['bookmarks', root, '-o', out, '--camera', 'thumbnail']) == 0
    p = _geojson(os.path.join(out, 'bookmarks.geojson'))['features'][0]['properties']
    assert p['still'] is None and 'no still' in capsys.readouterr().err


# ---------------------------------------------------------------- frame

@needs_ffmpeg
class TestFrame:
  def test_frame_outputs(self, tmp_path, hevc):
    spec = _spec()
    root = _route(tmp_path, spec, video=hevc)
    out = str(tmp_path / 'fr')
    rc = gl.main(['frame', root, '--frame', '1:50', '-o', out, '--caption', 'bridge'])
    assert rc == 0
    with open(os.path.join(out, 'still.json')) as f:
      d = json.load(f)
    assert d['camera_azimuth_deg'] == pytest.approx(90 - math.degrees(0.02), abs=0.01)
    assert (d['seg_num'], d['frame_idx'], d['frame_id']) == (1, 50, 250)
    assert d['calibrated'] is True and d['pitch_down_deg'] == pytest.approx(math.degrees(0.01), abs=1e-3)
    assert d['hfov_deg'] == pytest.approx(40.0, abs=0.1) and d['camera'] == 'fcamera' and d['turning'] is False
    assert d['caption'] == 'bridge' and d['limitations'] and d['azimuth_sigma_deg'] > 0
    lat, lon = spec.position(spec.mono0_s + 12.5)
    assert geo.haversine_m(lat, lon, d['lat'], d['lon']) < 2.0
    video = os.path.join(root, f'{spec.route_id}--1', 'fcamera.hevc')
    assert d['image_sha256'] == _rgb_sha(video, 50)
    assert d['video_sha256'] == evidence.sha256_file(video)
    sun = d['sun']
    assert set(sun) >= {'az', 'el', 'rel_az', 'in_view', 'pixel', 'shadow_az', 'day_phase'}
    assert sun['rel_az'] == pytest.approx(geo.wrap180(sun['az'] - d['camera_azimuth_deg']), abs=0.02)
    with open(os.path.join(out, 'still.jpg'), 'rb') as f:
      jpg = f.read()
    assert jpg[:2] == b'\xff\xd8' and b'Exif' not in jpg[:64]
    k = ET.parse(os.path.join(out, 'still.kml')).getroot()
    vv = k.find(f'.//{KML}PhotoOverlay/{KML}ViewVolume')
    assert float(vv.find(f'{KML}leftFov').text) == pytest.approx(-20.0, abs=0.05)
    assert float(vv.find(f'{KML}rightFov').text) == pytest.approx(20.0, abs=0.05)
    cam = k.find(f'.//{KML}PhotoOverlay/{KML}Camera')
    assert float(cam.find(f'{KML}heading').text) == pytest.approx(d['camera_azimuth_deg'], abs=0.01)
    assert float(cam.find(f'{KML}tilt').text) == pytest.approx(90 - d['pitch_down_deg'], abs=0.01)
    assert float(cam.find(f'{KML}altitude').text) == pytest.approx(1.22)
    assert k.find(f'.//{KML}PhotoOverlay/{KML}Icon/{KML}href').text == 'still.jpg'
    assert k.find(f'.//{KML}Polygon') is not None
    cone = _geojson(os.path.join(out, 'cone.geojson'))
    types = [f['geometry']['type'] for f in cone['features']]
    assert 'Polygon' in types and 'Point' in types
    assert ('LineString' in types) == (sun['el'] > 0)
    ring = next(f for f in cone['features'] if f['geometry']['type'] == 'Polygon')['geometry']['coordinates'][0]
    assert len(ring) == gl.CONE_ARC_POINTS + 2
    _no_identifiers([os.path.join(out, n) for n in ('still.json', 'still.kml', 'cone.geojson', 'still.jpg')], spec)

  def test_sun_ray_when_daylight(self, tmp_path, hevc):
    # 1_780_000_000 is 2026-05-28 20:26 UTC: early afternoon in California, sun up
    spec = _spec()
    root = _route(tmp_path, spec, video=hevc)
    out = str(tmp_path / 'fr')
    assert gl.main(['frame', root, '--frame', '0:10', '-o', out, '--no-still']) == 0
    cone = _geojson(os.path.join(out, 'cone.geojson'))
    ray = [f for f in cone['features'] if f['geometry']['type'] == 'LineString']
    assert len(ray) == 1
    (lo0, la0), (lo1, la1) = ray[0]['geometry']['coordinates']
    assert geo.initial_bearing_deg(la0, lo0, la1, lo1) == pytest.approx(ray[0]['properties']['sun_az'], abs=0.5)
    assert not os.path.exists(os.path.join(out, 'still.jpg'))

  def test_utc_selects_frame(self, tmp_path, hevc):
    spec = _spec()
    root = _route(tmp_path, spec, video=hevc)
    out = str(tmp_path / 'fr')
    # GNSS time-stamps are 0.1 s older than their logMonoTime (publish latency), so the fitted UTC of mono m is utc(m - 0.1)
    t = spec.utc(spec.mono0_s + 10 + 50 / 20 - spec.gps_latency_s)
    assert gl.main(['frame', root, '--utc', timebase.iso_utc(t), '-o', out, '--no-still']) == 0
    with open(os.path.join(out, 'still.json')) as f:
      d = json.load(f)
    assert (d['seg_num'], d['frame_idx']) == (1, 50)
    rc = gl.main(['frame', root, '--utc', timebase.iso_utc(spec.utc0_s + 3600), '-o', str(tmp_path / 'fr2')])
    assert rc == 2

  def test_frame_not_found(self, tmp_path, hevc):
    root = _route(tmp_path, _spec(), video=hevc)
    assert gl.main(['frame', root, '--frame', '5:0', '-o', str(tmp_path / 'fr')]) == 2

  def test_heading_unknown_still_written(self, tmp_path, hevc, capsys):
    spec = _spec(speed_mps=0.0)
    root = _route(tmp_path, spec, video=hevc)
    out = str(tmp_path / 'fr')
    rc = gl.main(['frame', root, '--frame', '0:20', '-o', out])
    assert rc == 2
    assert os.path.exists(os.path.join(out, 'still.jpg')) and os.path.exists(os.path.join(out, 'still.json'))
    assert not os.path.exists(os.path.join(out, 'still.kml')) and not os.path.exists(os.path.join(out, 'cone.geojson'))
    with open(os.path.join(out, 'still.json')) as f:
      d = json.load(f)
    assert d['camera_azimuth_deg'] is None and d['image_sha256']
    assert 'heading unknown' in capsys.readouterr().err

  def test_turning_caveat(self, tmp_path, hevc):
    spec = _spec(turn_rate_dps=10.0)
    root = _route(tmp_path, spec, video=hevc)
    out = str(tmp_path / 'fr')
    assert gl.main(['frame', root, '--frame', '0:100', '-o', out, '--no-still']) == 0
    with open(os.path.join(out, 'still.json')) as f:
      d = json.load(f)
    assert d['turning'] is True and gl.TURNING_CAVEAT in d['notes']

  def test_ecamera_refused_without_flag(self, tmp_path, hevc, capsys):
    root = _route(tmp_path, _spec(), video=hevc)
    rc = gl.main(['frame', root, '--frame', '0:10', '-o', str(tmp_path / 'fr'), '--camera', 'ecamera'])
    assert rc == 2 and 'fisheye' in capsys.readouterr().err
    assert not os.path.exists(tmp_path / 'fr')
    rc = gl.main(['frame', root, '--frame', '0:10', '-o', str(tmp_path / 'fr'), '--camera', 'dcamera', '--fisheye-approximate'])
    assert rc == 2 and 'not supported' in capsys.readouterr().err
    rc = gl.main(['triangulate', root, '--pick', '0:0:10', '--pick', '1:0:10', '-o', str(tmp_path / 'l.geojson'), '--camera', 'ecamera'])
    assert rc == 2


# ---------------------------------------------------------------- triangulate

@needs_ffmpeg
class TestTriangulate:
  LANDMARK_EN = (340.0, 40.0)  # east, north of the start: ahead and to the left of an eastbound drive
  PICKS = ((0, 0), (1, 20), (2, 60))

  def _u_for(self, spec, seg, idx, landmark):
    t = spec.mono0_s + seg * spec.seg_len_s + idx / spec.fps
    lat, lon = spec.position(t)
    cam_az = 90 - math.degrees(spec.calib_yaw_rad)
    rel = geo.wrap180(geo.initial_bearing_deg(lat, lon, *landmark) - cam_az)
    m = camera.camera_model(spec.device_type, spec.sensor, 'fcamera', VIDEO_SIZE)
    assert abs(rel) < m.hfov_deg / 2
    return m.cx + m.fx * math.tan(math.radians(rel))

  def test_landmark_estimate(self, tmp_path, hevc, capsys):
    spec = _spec(n_segments=3)
    root = _route(tmp_path, spec, video=hevc)
    landmark = geo.from_enu(spec.lat0, spec.lon0, *self.LANDMARK_EN)
    args = []
    for seg, idx in self.PICKS:
      args += ['--pick', f'{seg}:{idx}:{self._u_for(spec, seg, idx, landmark):.3f}']
    out = str(tmp_path / 'landmark.geojson')
    rc = gl.main(['triangulate', root, *args, '-o', out])
    assert rc == 0
    gj = _geojson(out)
    pt = next(f for f in gj['features'] if f['geometry']['type'] == 'Point')
    lo, la = pt['geometry']['coordinates']
    assert geo.haversine_m(la, lo, *landmark) < 3.0
    p = pt['properties']
    assert p['n_picks'] == 3 and len(p['residuals_m']) == 3 and p['semi_major_m'] >= p['semi_minor_m'] > 0
    assert p['min_angle_deg'] > 0
    lines = [f for f in gj['features'] if f['geometry']['type'] == 'LineString']
    assert len(lines) == 3
    for ln in lines:
      (lo0, la0), (lo1, la1) = ln['geometry']['coordinates']
      d_est = geo.haversine_m(la0, lo0, la, lo)
      assert geo.haversine_m(la0, lo0, la1, lo1) == pytest.approx(1.5 * d_est, rel=0.01)
    assert any(f['geometry']['type'] == 'Polygon' for f in gj['features'])
    assert gj['metadata']['limitations']
    o = capsys.readouterr()
    assert 'landmark at' in o.out and 'verify its identity against imagery by eye' in o.out
    assert 'outer 15%' in o.err  # the last pick is near the left edge
    _no_identifiers([out], spec)

  def test_parallel_rejected(self, tmp_path, hevc, capsys):
    spec = _spec()
    root = _route(tmp_path, spec, video=hevc)
    landmark = geo.from_enu(spec.lat0, spec.lon0, *self.LANDMARK_EN)
    args = []
    for seg, idx in ((0, 0), (0, 1)):
      args += ['--pick', f'{seg}:{idx}:{self._u_for(spec, seg, idx, landmark):.3f}']
    out = str(tmp_path / 'landmark.geojson')
    rc = gl.main(['triangulate', root, *args, '-o', out])
    assert rc == 3 and not os.path.exists(out)
    err = capsys.readouterr().err
    assert 'parallel' in err and 'move further along the road' in err

  def test_single_pick_rejected(self, tmp_path, hevc):
    root = _route(tmp_path, _spec(), video=hevc)
    assert gl.main(['triangulate', root, '--pick', '0:10:100', '-o', str(tmp_path / 'l.geojson')]) == 3

  def test_bad_picks(self, tmp_path, hevc):
    root = _route(tmp_path, _spec(), video=hevc)
    out = str(tmp_path / 'l.geojson')
    assert gl.main(['triangulate', root, '--pick', '9:0:100', '--pick', '0:0:100', '-o', out]) == 2
    assert gl.main(['triangulate', root, '--pick', '0:0:5000', '--pick', '1:0:100', '-o', out]) == 2


# ---------------------------------------------------------------- adversarial review regressions

class TestReviewRegressions:
  @pytest.mark.parametrize('extra', [
    ['--trim-start-m', 'nan'], ['--trim-end-m', 'inf'], ['--exclude', '34,-118,nan'], ['--exclude', 'nan,-118,100'],
    ['--exclude-last-gps', 'nan'], ['--max-h-acc', 'nan'], ['--merge-window', 'nan'],
  ])
  def test_non_finite_privacy_args_refused(self, tmp_path, extra):
    # NaN compares False with everything: '--trim-start-m nan' used to trim nothing and still write the GPX and KML
    root = _route(tmp_path, _spec())
    with pytest.raises(SystemExit):
      _track(tmp_path, root, *extra)
    assert not os.path.exists(tmp_path / 'out')

  def test_non_finite_pick_and_range_refused(self):
    with pytest.raises(argparse.ArgumentTypeError):
      gl.parse_pick('0:10:nan')
    with pytest.raises(SystemExit):
      gl.build_parser().parse_args(['frame', 'r', '--frame', '0:1', '-o', 'x', '--range-m', 'nan'])
    with pytest.raises(SystemExit):
      gl.build_parser().parse_args(['triangulate', 'r', '--pick', '0:1:2', '-o', 'x', '--pick-px-sigma', 'inf'])

  def test_nan_altitude_not_written(self, tmp_path):
    spec = _spec()

    def mutate(segs):
      for _, g in _gps(segs):
        g.altitude = float('nan')
        g.bearingDeg = float('nan')
    root = _route(tmp_path, spec, mutate=mutate)
    rc, prefix = _track(tmp_path, root, '--points')
    assert rc == 0
    for ext in ('gpx', 'kml', 'geojson'):
      with open(f'{prefix}.{ext}', 'rb') as f:
        assert b'nan' not in f.read().lower(), ext
    _, _, pts = _gpx(f'{prefix}.gpx')
    assert pts and all(p.find(f'{GPX}ele') is None for p in pts)

  def test_waypoint_numbers_match_bookmarks_subcommand(self, tmp_path):
    spec = _spec(bookmarks_s=(2.0, 4.0, 15.0))
    root = _route(tmp_path, spec)
    rc, prefix = _track(tmp_path, root)
    assert rc == 0
    wpts = ET.parse(f'{prefix}.gpx').getroot().findall(f'{GPX}wpt')
    assert [w.find(f'{GPX}name').text for w in wpts] == ['bookmark 1', 'bookmark 2']
    t = [timebase.parse_iso_utc(w.find(f'{GPX}time').text) for w in wpts]
    assert t[1] - t[0] == pytest.approx(13.0, abs=0.05)  # bookmark 2 is the press at 15 s, as b02.jpg is

  def test_bad_timebase_file_exits_2(self, tmp_path, capsys):
    root = _route(tmp_path, _spec())
    tbp = tmp_path / 'tb.json'
    tbp.write_text('{"foo": 1}')
    rc, _ = _track(tmp_path, root, '--timebase', str(tbp))
    assert rc == 2 and 'not a timebase.json' in capsys.readouterr().err

  def test_foreign_timebase_warns(self, tmp_path, capsys):
    spec = _spec()
    root = _route(tmp_path, spec)
    fixes = sorted((gnss.normalize(e.which(), e.logMonoTime, g) for e, g in _gps(fx.drive_events(spec))), key=lambda f: f.mono_s)
    tb = timebase.fit_timebase(fixes)
    tb.pieces[0].offset_s += 3600.0  # another drive's timebase
    tbp = tmp_path / 'tb.json'
    tbp.write_text(json.dumps({'timebase': tb.to_json()}))
    rc, _ = _track(tmp_path, root, '--timebase', str(tbp))
    assert rc == 0 and 'disagrees with this drive' in capsys.readouterr().err


class TestSunProjection:
  def test_matches_independent_pinhole(self):
    m = camera.CameraModel('fcamera', 1928, 1208, 2648.0, 2648.0, 964.0, 604.0, False)
    # camera level, looking north: a point 15 deg right and 10 deg up
    u, v = gl.project_direction(m, 0.0, 0.0, 15.0, 10.0)
    assert u == pytest.approx(964 + 2648 * math.tan(math.radians(15)), abs=0.01)
    # the off-axis vertical coordinate is tan(el)/cos(az), not tan(el) (the old shortcut was ~3.5% / 7 px off here)
    assert v == pytest.approx(604 - 2648 * math.tan(math.radians(10)) / math.cos(math.radians(15)), abs=0.01)
    # camera pitched down 5 deg: the horizon straight ahead is 5 deg above the image centre
    u, v = gl.project_direction(m, 90.0, 5.0, 90.0, 0.0)
    assert u == pytest.approx(964, abs=1e-6) and v == pytest.approx(604 - 2648 * math.tan(math.radians(5)), abs=0.01)
    assert gl.project_direction(m, 0.0, 0.0, 180.0, 10.0) is None  # behind
    assert gl.project_direction(m, 0.0, 0.0, 30.0, 0.0) is None  # outside the 40 deg field of view


class TestLandmarkError:
  def test_exact_picks_do_not_shrink_the_ellipse(self):
    # three bearings that meet exactly: chi2 is ~0, which must not shrink the ellipse below the a-priori one
    lat0, lon0 = 34.0, -118.0
    target = geo.from_enu(lat0, lon0, 340.0, 40.0)
    obs = []
    for e in (0.0, 120.0, 240.0):
      la, lo = geo.from_enu(lat0, lon0, e, 0.0)
      obs.append((la, lo, geo.initial_bearing_deg(la, lo, *target), 1.5))
    tri = geo.triangulate(obs)
    assert tri.ok and geo.haversine_m(tri.lat, tri.lon, *target) < 0.5
    assert tri.semi_major_m > 1.0  # geo.triangulate scales by chi2 only upwards
    err = gl.landmark_error(obs, tri, 1.0, 2.0)
    assert err.chi2_per_dof is not None and err.chi2_per_dof < 1e-3
    assert err.semi_major_m >= err.bearing_semi_major_m > 1.0
    # a 1 deg bias shared by all picks moves the estimate; at ~100-340 m that is metres, not centimetres
    assert err.common_bias_shift_m > 1.0
    assert err.semi_minor_m >= 2.0  # never below the observer GNSS error
    # the a-priori bearing part alone, independently: one 1.5 deg bearing at ~120 m from the nearest observer
    assert err.bearing_semi_major_m > 0.5 * 120 * math.radians(1.5)


@needs_ffmpeg
class TestReviewVideo:
  def test_triangulation_ellipse_is_honest(self, tmp_path, hevc):
    spec = _spec(n_segments=3)
    root = _route(tmp_path, spec, video=hevc)
    landmark = geo.from_enu(spec.lat0, spec.lon0, *TestTriangulate.LANDMARK_EN)
    args = []
    for seg, idx in TestTriangulate.PICKS:
      args += ['--pick', f'{seg}:{idx}:{TestTriangulate()._u_for(spec, seg, idx, landmark):.3f}']
    out = str(tmp_path / 'landmark.geojson')
    assert gl.main(['triangulate', root, *args, '-o', out]) == 0
    gj = _geojson(out)
    p = next(f for f in gj['features'] if f['geometry']['type'] == 'Point')['properties']
    eb = p['error_budget']
    # the old output was ±0.4 x 0.0 m for a landmark ~40-340 m away with ±1° calibration
    assert p['semi_major_m'] > 5.0 and p['semi_minor_m'] >= eb['observer_sigma_m'] == 1.5
    assert eb['common_bias_deg'] == 1.0 and eb['common_bias_shift_m'] > 1.0 and eb['observer_sigma_assumed'] is False
    assert 'error_model' in gj['metadata']
    ring = next(f for f in gj['features'] if f['geometry']['type'] == 'Polygon')['geometry']['coordinates'][0]
    lo, la = next(f for f in gj['features'] if f['geometry']['type'] == 'Point')['geometry']['coordinates']
    far = max(geo.haversine_m(la, lo, y, x) for x, y in ring)
    assert far == pytest.approx(p['semi_major_m'], rel=0.02)

  def test_uncalibrated_does_not_roll_overlay(self, tmp_path, hevc):
    spec = _spec()

    def mutate(segs):
      for evs in segs:
        for e in evs:
          if e.which() == 'extrinsicsCalibration':
            e.extrinsicsCalibration.calStatus = 'uncalibrated'
            e.extrinsicsCalibration.rpyCalib = [0.3, 0.2, 0.25]
    root = _route(tmp_path, spec, video=hevc, mutate=mutate)
    out = str(tmp_path / 'fr')
    assert gl.main(['frame', root, '--frame', '1:50', '-o', out, '--no-still']) == 0
    cam = ET.parse(os.path.join(out, 'still.kml')).getroot().find(f'.//{KML}PhotoOverlay/{KML}Camera')
    assert float(cam.find(f'{KML}roll').text) == 0.0 and float(cam.find(f'{KML}tilt').text) == pytest.approx(90.0)
    with open(os.path.join(out, 'still.json')) as f:
      d = json.load(f)
    assert d['calibrated'] is False and d['camera_azimuth_deg'] == pytest.approx(90.0, abs=0.01)

  def test_bookmarks_privacy_zone_withholds_still(self, tmp_path, hevc):
    spec = _spec(bookmarks_s=(2.0, 15.0))
    root = _route(tmp_path, spec, video=hevc)
    zlat, zlon = spec.position(spec.mono0_s + 2.0)
    out = str(tmp_path / 'bm')
    assert gl.main(['bookmarks', root, '-o', out, '--exclude', f'{zlat:.6f},{zlon:.6f},30']) == 0
    gj = _geojson(os.path.join(out, 'bookmarks.geojson'))
    assert [f['properties']['id'] for f in gj['features']] == [2]
    assert sorted(os.listdir(os.path.join(out, 'stills'))) == ['b02.jpg']
    assert gj['metadata']['privacy']['withheld_bookmarks'] == 1
    assert f'{zlat:.5f}' not in json.dumps(gj['metadata'])
    with open(os.path.join(out, 'bookmarks.csv')) as f:
      assert len(list(csv.DictReader(f))) == 1

  def test_bookmark_without_position_withheld_when_zones_set(self, tmp_path, hevc, capsys):
    spec = _spec(bookmarks_s=(2.0, 15.0))
    root = _route(tmp_path, spec, video=hevc, mutate=_drop_gps(100.5, 104.0))
    out = str(tmp_path / 'bm')
    assert gl.main(['bookmarks', root, '-o', out, '--exclude', '0,0,10']) == 0
    gj = _geojson(os.path.join(out, 'bookmarks.geojson'))
    assert [f['properties']['id'] for f in gj['features']] == [2]
    assert 'position unknown while privacy zones are set' in capsys.readouterr().err
