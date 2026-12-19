"""geolocate.py on real recordings only (see common/realdata.py and tests/conftest.py).

- comma2k19 (2018, San Francisco): rlog + the real fcamera.hevc. u-blox GPS that never logged its fix flag, no
  calibration, no deviceMotion (legacy gyro instead), camera frame times from the camera state's end of frame.
- CI drives A and B (January 2021, San Diego): real u-blox GPS, carParams with the real VIN, deviceMotion and
  extrinsicsCalibration, but no video or EncodeIdx. B starts without a fix and its fix flag toggles.

Tamper and failure cases use copies of these recordings changed the way a forger or a damaged log would change them.
No real recording has bookmark presses or thumbnails, so those paths are tested on their real empty case only.
"""
import argparse
import contextlib
import csv
import io
import itertools
import json
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from openpilot.tools.osint import geolocate as gl
from openpilot.tools.osint.common import camera, export, frames, geo, gnss, realdata, segments, solar, timebase

GPX = f'{{{export.GPX_NS}}}'
KML = f'{{{export.KML_NS}}}'
GX = f'{{{export.GX_NS}}}'
OSINT = f'{{{export.OSINT_NS}}}'

C2K19_DONGLE = realdata.C2K19_ROUTE.split('|')[0]
C2K19_SEG = realdata.C2K19_SEGMENT
C2K19_SEG_DIR = f'{realdata.C2K19_ROUTE}--{C2K19_SEG}'
POSE_SERVICES = {'encode', 'calib', 'motion', 'camera', 'imu'}

# A real landmark in comma2k19: the double-arm street light with a traffic signal on the median of Junipero Serra Blvd
# at Holloway Ave (the street sign reads "Holloway" in frame 110), passed on the left while driving north. Columns were
# read from the real fcamera.hevc decoded with frames.extract_still: in each frame the pole's centre was measured on
# rows of open sky below its arms (darkness-weighted centroid per row, straight-line fit along the pole, 0.1-0.3 px
# rms) and the fit evaluated at row 385, the road's vanishing point in this video (uncalibrated: pitch is taken as 0,
# which moves these columns by less than 3 px). The pole leaves the image after frame 120.
POLE_PICKS = {60: 491.6, 70: 477.5, 80: 461.9, 90: 438.6, 100: 401.3, 105: 370.8, 110: 327.0, 115: 260.7, 118: 208.5, 120: 156.9}
VANISHING_ROW = 385  # the road's vanishing point row in this video (measured on the real frames, see above)
FIRST_FIX_DELAY_FRAMES = 2  # the first u-blox fix arrives 0.10 s after frame 0 (camera EOF 46408.555 s, fix 46408.655 s)


def run(*argv) -> tuple[int, str, str]:
  out, err = io.StringIO(), io.StringIO()
  with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
    rc = gl.main([str(a) for a in argv])
  return rc, out.getvalue(), err.getvalue()


def ctx_for(route, services=frozenset(POSE_SERVICES), tb_path=None):
  with contextlib.redirect_stderr(io.StringIO()):
    return gl.load_context(argparse.Namespace(route=[str(route)], prefer='rlog', timebase=tb_path), set(services))


def _geojson(path):
  with open(path, encoding='utf-8') as f:
    return json.load(f)


def _points(fc):
  return [f for f in fc['features'] if f['geometry'] and f['geometry']['type'] == 'Point' and 'utc_gnss_raw' in f['properties']]


def _all_bytes(paths) -> bytes:
  out = b''
  for p in paths:
    with open(p, 'rb') as f:
      out += f.read()
  return out


def _pick_args(frames_):
  out = []
  for n in frames_:
    out += ['--pick', f'{C2K19_SEG}:{n}:{POLE_PICKS[n]}']
  return out


def _write_c2k19_copy(root, events):
  """Write (modified) real comma2k19 events as a route folder keeping the real folder name (and so its dongle id)."""
  realdata.write_events(root / C2K19_SEG_DIR / 'rlog.zst', events)
  return root


def _write_ci_copy(root, which, events):
  realdata.write_events(root / realdata.ci_segment_dir(which) / 'rlog.zst', events)
  return root


# ---------------------------------------------------------------- shared real-data runs

@pytest.fixture(scope='module')
def c2k19(_c2k19_master):
  return _c2k19_master  # read-only: geolocate never writes to its inputs


@pytest.fixture(scope='module')
def ci_a(_ci_masters):
  return _ci_masters['A']


@pytest.fixture(scope='module')
def ci_b(_ci_masters):
  return _ci_masters['B']


@pytest.fixture(scope='module')
def tracks(c2k19, ci_a, ci_b, tmp_path_factory):
  d = tmp_path_factory.mktemp('tracks')
  out = {}
  for name, root in (('c2k19', c2k19), ('A', ci_a), ('B', ci_b)):
    prefix = d / name
    rc, so, se = run('track', root, '-o', prefix, '--points')
    out[name] = {'rc': rc, 'out': so, 'err': se, 'prefix': str(prefix), 'fc': _geojson(f'{prefix}.geojson') if rc == 0 else None}
  return out


@pytest.fixture(scope='module')
def c2k19_ctx(c2k19):
  return ctx_for(c2k19)


@pytest.fixture(scope='module')
def ctx_a(ci_a):
  return ctx_for(ci_a)


@pytest.fixture(scope='module')
def ctx_b(ci_b):
  return ctx_for(ci_b)


@pytest.fixture(scope='module')
def frame600(c2k19, tmp_path_factory):
  d = tmp_path_factory.mktemp('frame600')
  rc, so, se = run('frame', c2k19, '--frame', f'{C2K19_SEG}:600', '-o', d)
  return {'rc': rc, 'out': so, 'err': se, 'dir': d, 'info': _geojson(d / 'still.json'), 'cone': _geojson(d / 'cone.geojson')}


@pytest.fixture(scope='module')
def pole(c2k19, tmp_path_factory):
  p = tmp_path_factory.mktemp('pole') / 'landmark.geojson'
  rc, so, se = run('triangulate', c2k19, *_pick_args(sorted(POLE_PICKS)), '-o', p)
  return {'rc': rc, 'out': so, 'err': se, 'path': p, 'fc': _geojson(p) if rc == 0 else None}


# ---------------------------------------------------------------- track

class TestTrack:
  def test_c2k19_legacy_gps_used_at_10hz(self, tracks):
    t = tracks['c2k19']
    assert t['rc'] == 0, t['err']
    meta = t['fc']['metadata']
    # all 579 u-blox fixes are kept although none logged hasFix (2018), and the console says how they were judged
    assert meta['gps'] == {'service': 'gpsLocationExternal', 'source': 'ublox', 'fix_basis': 'evidence', 'n_logged': 579, 'n_kept': 579}
    assert 'never logged a fix flag' in t['err']
    assert meta['n_points'] == 579 and meta['n_segments'] == 1
    assert meta['timebase']['source'] == 'gnss-ublox' and meta['timebase']['uncertainty_s'] == pytest.approx(0.2)
    seg = t['fc']['features'][0]['properties']
    assert (seg['utc_start'], seg['utc_end']) == ('2018-08-02T16:14:48.300Z', '2018-08-02T16:15:48.027Z')
    assert seg['h_acc_median'] == pytest.approx(0.27)

  @pytest.mark.parametrize('name, box', [
    # comma2k19 was driven in San Francisco and the CI drives in San Diego (realdata.py provenance)
    ('c2k19', (37.70, 37.82, -122.52, -122.35)),
    ('A', (32.5, 33.3, -117.6, -116.9)),
    ('B', (32.5, 33.3, -117.6, -116.9)),
  ])
  def test_tracks_are_where_the_drives_were(self, tracks, name, box):
    pts = _points(tracks[name]['fc'])
    lats = [p['geometry']['coordinates'][1] for p in pts]
    lons = [p['geometry']['coordinates'][0] for p in pts]
    assert box[0] < min(lats) and max(lats) < box[1] and box[2] < min(lons) and max(lons) < box[3]

  @pytest.mark.parametrize('name', ['c2k19', 'A'])
  def test_track_length_matches_receiver_speed(self, tracks, name):
    # the receiver measures speed from Doppler, independently of the positions: on these continuous tracks the length
    # from positions and the integral of speed agree to 0.2% (c2k19 1010.9 / 1009.2 m, A 1848.7 / 1844.7 m)
    pts = _points(tracks[name]['fc'])
    lat = [p['geometry']['coordinates'][1] for p in pts]
    lon = [p['geometry']['coordinates'][0] for p in pts]
    length = float(geo.cumulative_distance_m(lat, lon)[-1])
    t = np.array([timebase.parse_iso_utc(p['properties']['utc']) for p in pts])
    v = np.array([p['properties']['speed_mps'] for p in pts])
    assert length > 900
    assert length == pytest.approx(float(np.trapezoid(v, t)), rel=0.01)

  @pytest.mark.parametrize('name', ['c2k19', 'A', 'B'])
  def test_points_keep_raw_gnss_time(self, tracks, name):
    # the fitted time of every point stays within the timebase uncertainty (0.2 s) of the receiver's own time
    pts = _points(tracks[name]['fc'])
    unc = tracks[name]['fc']['metadata']['timebase']['uncertainty_s']
    d = [abs(timebase.parse_iso_utc(p['properties']['utc']) - p['properties']['utc_gnss_raw'] / 1000) for p in pts]
    assert max(d) <= unc

  def test_gpx_and_kml(self, tracks):
    t = tracks['c2k19']
    gpx = ET.parse(t['prefix'] + '.gpx').getroot()
    segs = gpx.findall(f'{GPX}trk/{GPX}trkseg')
    assert len(segs) == 1
    pts = segs[0].findall(f'{GPX}trkpt')
    assert len(pts) == 579
    times = [timebase.parse_iso_utc(p.find(f'{GPX}time').text) for p in pts]
    assert all(b > a for a, b in itertools.pairwise(times))
    assert all(p.find(f'{GPX}ele') is not None for p in pts)
    assert pts[0].find(f'{GPX}extensions/{OSINT}source').text == 'ublox'
    kml = ET.parse(t['prefix'] + '.kml').getroot()
    tracks_ = kml.iter(f'{GX}Track')
    assert [len(tr.findall(f'{KML}when')) for tr in tracks_] == [579]
    # every u-blox fix of this drive reports 0.27-0.29 m: one 'good' accuracy line
    assert [n.text for n in kml.iter(f'{KML}name') if 'accuracy' in (n.text or '')] == ['segment 1 accuracy good']

  def test_drive_b_no_fix_start_and_flag_gaps(self, tracks):
    t = tracks['B']
    assert t['rc'] == 0, t['err']
    meta = t['fc']['metadata']
    # 443 real no-fix reports (receiver flag) and 5 flagged fixes worse than 50 m are dropped
    assert meta['drops']['gnss'] == {'no_fix': 443, 'zero': 0, 'h_acc': 5, 'jump': 0}
    assert meta['gps']['fix_basis'] == 'flag' and meta['n_points'] == 152
    # the fix flag drops out for 6.4 s after acquisition: the track is split there instead of drawing across the gap
    segs = [f['properties'] for f in t['fc']['features'] if 'segment' in f['properties']]
    assert len(segs) == 2
    gap = timebase.parse_iso_utc(segs[1]['utc_start']) - timebase.parse_iso_utc(segs[0]['utc_end'])
    assert gl.SEG_GAP_S < gap < 7.0
    assert segs[1]['n_points'] == 1  # one isolated fix becomes a point, not a line
    kml = ET.parse(t['prefix'] + '.kml').getroot()
    names = [n.text for n in kml.iter(f'{KML}name')]
    # the first fixes after acquisition are 10-48 m: the line is coloured by accuracy
    assert 'segment 1 accuracy bad' in names and 'segment 1 accuracy warn' in names and 'segment 1 accuracy good' in names
    assert names.count('track 1 (time slider)') == 1 and names.count('track 2 (time slider)') == 1

  def test_no_identifiers_in_outputs(self, tracks, c2k19_ctx, ctx_a):
    # the dongle id of comma2k19 exists only in its folder name; drive A's carParams carry the real VIN
    assert C2K19_DONGLE in c2k19_ctx.identifiers
    assert ctx_a.drive.car_vin and len(ctx_a.drive.car_vin) == 17 and ctx_a.drive.car_vin in ctx_a.identifiers
    for name, ids in (('c2k19', c2k19_ctx.identifiers), ('A', ctx_a.identifiers)):
      data = _all_bytes([tracks[name]['prefix'] + ext for ext in ('.gpx', '.kml', '.geojson')])
      for ident in ids:
        assert ident.encode().lower() not in data.lower()

  def test_identifier_guard_refuses_vin(self, ctx_a, tmp_path):
    with pytest.raises(export.IdentifierLeak):
      gl._write_json(str(tmp_path / 'x.json'), {'caption': f'car {ctx_a.drive.car_vin.lower()}'}, ctx_a.identifiers)
    assert not (tmp_path / 'x.json').exists()

  def test_format_selection(self, c2k19, tmp_path):
    rc, _, _ = run('track', c2k19, '-o', tmp_path / 't', '--format', 'gpx')
    assert rc == 0 and sorted(os.listdir(tmp_path)) == ['t.gpx']
    rc, _, err = run('track', c2k19, '-o', tmp_path / 'u', '--format', 'gpx,shp')
    assert rc == gl.EXIT_NO_DATA and 'shp' in err


class TestTrackPrivacy:
  def test_trim_start_and_end(self, c2k19, tracks, tmp_path):
    full = _points(tracks['c2k19']['fc'])
    first, last = full[0]['geometry']['coordinates'], full[-1]['geometry']['coordinates']
    rc, _out, _ = run('track', c2k19, '-o', tmp_path / 't', '--points', '--format', 'geojson', '--trim-start-m', 150, '--trim-end-m', 150)
    assert rc == 0
    fc = _geojson(tmp_path / 't.geojson')
    kept = _points(fc)
    drops = fc['metadata']['drops']['privacy']
    assert drops['trim_start'] > 0 and drops['trim_end'] > 0
    assert len(kept) + drops['trim_start'] + drops['trim_end'] == 579
    for p in kept:
      lon, lat = p['geometry']['coordinates']
      assert geo.haversine_m(lat, lon, first[1], first[0]) >= 150 and geo.haversine_m(lat, lon, last[1], last[0]) >= 150
    assert fc['metadata']['privacy']['trim_start_m'] == 150

  def test_exclude_zone_splits_and_hides_its_centre(self, c2k19, tracks, tmp_path):
    full = _points(tracks['c2k19']['fc'])
    lon0, lat0 = full[290]['geometry']['coordinates']  # a real position in the middle of the drive
    rc, _, _ = run('track', c2k19, '-o', tmp_path / 't', '--points', '--exclude', f'{lat0},{lon0},60')
    assert rc == 0
    fc = _geojson(tmp_path / 't.geojson')
    assert fc['metadata']['n_segments'] == 2  # no line is drawn through the zone
    assert fc['metadata']['drops']['privacy']['exclude_zone'] > 0
    for p in _points(fc):
      lon, lat = p['geometry']['coordinates']
      assert geo.haversine_m(lat, lon, lat0, lon0) > 60
    assert fc['metadata']['privacy']['exclude_zone_radii_m'] == [60]
    data = _all_bytes([tmp_path / f't.{e}' for e in ('gpx', 'kml', 'geojson')])
    assert f'{lat0:.5f}'.encode() not in data and f'{lon0:.5f}'.encode() not in data

  def test_trim_everything_exits_2(self, c2k19, tmp_path):
    rc, _, err = run('track', c2k19, '-o', tmp_path / 't', '--trim-start-m', 5000)
    assert rc == gl.EXIT_NO_DATA and 'no points left' in err

  @pytest.mark.parametrize('root', ['c2k19', 'ci_a'])
  def test_exclude_last_gps_without_param_warns(self, root, request, tmp_path):
    # neither recording has initData, so there is no LastGPSPosition to exclude: say so, remove nothing
    rc, out, err = run('track', request.getfixturevalue(root), '-o', tmp_path / 't', '--exclude-last-gps', 200)
    assert rc == 0 and 'no LastGPSPosition' in err and 'exclude_last_gps=0' in out

  @pytest.mark.parametrize('extra', [['--trim-start-m', 'nan'], ['--trim-end-m', 'inf'], ['--exclude', '37.72,-122.47,nan'],
                                     ['--exclude', '91,0,10'], ['--exclude-last-gps', '0'], ['--max-h-acc', '-1']])
  def test_bad_privacy_args_refused(self, c2k19, tmp_path, extra):
    with pytest.raises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
      gl.main(['track', str(c2k19), '-o', str(tmp_path / 't'), *extra])
    assert e.value.code == 2

  def test_no_long_stop_warning_on_moving_drives(self, tracks):
    assert all('long stop' not in t['err'] for t in tracks.values())

  def test_long_stops_finds_drive_b_slowdown(self, ctx_b):
    # drive B crawls below 1 m/s for about 2.6 s right after its first fix
    pts = [gl.TPoint(f, None, 0.0) for f in ctx_b.fixes]
    assert gl.long_stops(pts) == []
    stops = gl.long_stops(pts, min_s=2.0, speed=1.0)
    assert len(stops) == 1
    lat, lon, dur = stops[0]
    assert 2.0 < dur < 4.0
    assert geo.haversine_m(lat, lon, ctx_b.fixes[0].lat, ctx_b.fixes[0].lon) < 30


class TestTrackModifiedCopies:
  def test_splice_is_dropped_and_split(self, tmp_path):
    # a copy of real drive A with every fix after 30 s moved 1.1 km north, as a splice of two drives would look
    evs = realdata.ci_events('A')
    t0 = min(e.logMonoTime for e, _ in realdata.gps_events(evs)) / 1e9
    realdata.shift_gps(evs, t0 + 30, 0.01, 0.0)
    root = _write_ci_copy(tmp_path / 'r', 'A', evs)
    rc, _out, err = run('track', root, '-o', tmp_path / 't')
    assert rc == 0
    fc = _geojson(tmp_path / 't.geojson')
    # the fixes after the splice are dropped until the implied speed falls below 90 m/s (1.1 km / 90 m/s = 12 s)
    jumps = fc['metadata']['drops']['gnss']['jump']
    assert 80 <= jumps <= 125
    assert f'{jumps} fix(es) dropped as position jumps' in err
    assert fc['metadata']['n_segments'] == 2

  def test_android_fallback_without_ublox(self, real_files, tmp_path):
    # a copy of comma2k19 with the u-blox receiver's stream removed: the phone's 1 Hz Android fixes are used instead
    evs = realdata.drop_events(realdata.load_events(real_files('c2k19/rlog')), lambda e: e.which() == 'gpsLocationExternal')
    root = _write_c2k19_copy(tmp_path / 'r', evs)
    rc, _out, err = run('track', root, '-o', tmp_path / 't', '--points', '--format', 'geojson')
    assert rc == 0, err
    fc = _geojson(tmp_path / 't.geojson')
    assert fc['metadata']['gps']['source'] == 'android' and fc['metadata']['gps']['n_kept'] == 30
    assert fc['metadata']['timebase'] == {'source': 'gnss-android', 'uncertainty_s': 1.0, 'flags': []}
    haccs = [p['properties']['h_acc_m'] for p in _points(fc)]
    assert 9 <= min(haccs) and max(haccs) <= 15  # the phone reports 10-11 m

  def test_no_time_source(self, tmp_path):
    # a copy of drive A whose GNSS time fields were stripped: positions are kept, times are not invented
    evs = realdata.ci_events('A')
    for _, g in realdata.gps_events(evs):
      g.unixTimestampMillis = 0
    root = _write_ci_copy(tmp_path / 'r', 'A', evs)
    rc, _, err = run('track', root, '-o', tmp_path / 't')
    assert rc == 0 and 'no time source' in err
    assert _geojson(tmp_path / 't.geojson')['metadata']['timebase']['source'] == 'none'
    gpx = ET.parse(tmp_path / 't.gpx').getroot()
    pts = list(gpx.iter(f'{GPX}trkpt'))
    assert len(pts) == 598 and all(p.find(f'{GPX}time') is None for p in pts)
    assert not list(ET.parse(tmp_path / 't.kml').getroot().iter(f'{GX}Track'))

  def test_no_gps_exits_2(self, tmp_path):
    evs = realdata.drop_events(realdata.ci_events('A'), lambda e: e.which() == 'gpsLocationExternal')
    root = _write_ci_copy(tmp_path / 'r', 'A', evs)
    rc, _, err = run('track', root, '-o', tmp_path / 't')
    assert rc == gl.EXIT_NO_DATA and 'no usable GPS' in err

  def test_corrupt_altitude_not_written(self, tmp_path):
    # a copy of drive A with one fix's altitude field corrupted to NaN: never written as 'nan' (invalid GPX/KML/JSON)
    evs = realdata.ci_events('A')
    _, g = next(iter(realdata.gps_events(evs)))
    g.altitude = float('nan')
    root = _write_ci_copy(tmp_path / 'r', 'A', evs)
    rc, _, _ = run('track', root, '-o', tmp_path / 't', '--points')
    assert rc == 0
    data = _all_bytes([tmp_path / f't.{e}' for e in ('gpx', 'kml', 'geojson')])
    assert b'nan' not in data.lower().replace(b'nanos', b'')
    gpx_pts = list(ET.parse(tmp_path / 't.gpx').getroot().iter(f'{GPX}trkpt'))
    assert gpx_pts[0].find(f'{GPX}ele') is None and gpx_pts[1].find(f'{GPX}ele') is not None


class TestTimebaseOption:
  def _tb_file(self, route, path):
    ctx = ctx_for(route, {'gps'})
    with open(path, 'w') as f:
      json.dump({'timebase': ctx.tb.to_json()}, f)
    return path

  def test_own_timebase_same_times(self, c2k19, tracks, tmp_path):
    tb = self._tb_file(c2k19, tmp_path / 'tb.json')
    rc, _, err = run('track', c2k19, '-o', tmp_path / 't', '--points', '--format', 'geojson', '--timebase', tb)
    assert rc == 0 and '--timebase' not in err
    a = [p['properties']['utc'] for p in _points(_geojson(tmp_path / 't.geojson'))]
    assert a == [p['properties']['utc'] for p in _points(tracks['c2k19']['fc'])]

  def test_foreign_timebase_warns(self, c2k19, ci_a, tmp_path):
    tb = self._tb_file(ci_a, tmp_path / 'tbA.json')  # drive A's timebase applied to comma2k19
    rc, _, err = run('track', c2k19, '-o', tmp_path / 't', '--timebase', tb)
    assert rc == 0 and 'is it the timebase of this route?' in err

  def test_wrong_file_as_timebase_exits_2(self, c2k19, frame600, tmp_path):
    # real files that are not a timebase.json: a still.json (whose 'timebase' block is a summary, not a fit) and the rlog
    rc, _, err = run('track', c2k19, '-o', tmp_path / 't', '--timebase', frame600['dir'] / 'still.json')
    assert rc == gl.EXIT_NO_DATA and 'not a timebase.json' in err
    rlog = c2k19 / C2K19_SEG_DIR / 'rlog.bz2'
    rc, _, err = run('track', c2k19, '-o', tmp_path / 'u', '--timebase', rlog)
    assert rc == gl.EXIT_NO_DATA and 'error' in err
    assert not any(tmp_path.glob('t.*')) and not any(tmp_path.glob('u.*'))

  def test_mono_for_utc_inverts_the_real_fit(self, c2k19_ctx):
    tb = c2k19_ctx.tb
    for f in c2k19_ctx.fixes[::25]:
      assert gl.mono_for_utc(tb, tb.utc(f.mono_s)) == pytest.approx(f.mono_s, abs=1e-6)
    # far outside the drive (an hour later) there is no frame to find
    assert gl.mono_for_utc(tb, tb.utc(c2k19_ctx.fixes[-1].mono_s) + 3600) is None


# ---------------------------------------------------------------- bookmarks (no real recording has presses)

class TestBookmarks:
  @pytest.mark.parametrize('root, camera', [('c2k19', 'fcamera'), ('c2k19', 'thumbnail'), ('ci_a', 'fcamera'), ('ci_b', 'qcamera')])
  def test_no_presses(self, request, tmp_path, root, camera):
    rc, out, _ = run('bookmarks', request.getfixturevalue(root), '-o', tmp_path, '--camera', camera)
    assert rc == 0 and '0 bookmark press(es)' in out
    fc = _geojson(tmp_path / 'bookmarks.geojson')
    assert fc['features'] == [] and fc['metadata']['n_presses'] == 0 and fc['metadata']['camera'] == camera
    with open(tmp_path / 'bookmarks.csv', newline='') as f:
      assert list(csv.reader(f)) == [gl.BOOKMARK_HEADER]
    assert not (tmp_path / 'stills').exists()

  def test_no_presses_and_no_gps_exits_2(self, tmp_path):
    evs = realdata.drop_events(realdata.ci_events('B'), lambda e: e.which() == 'gpsLocationExternal')
    root = _write_ci_copy(tmp_path / 'r', 'B', evs)
    rc, _, err = run('bookmarks', root, '-o', tmp_path / 'o')
    assert rc == gl.EXIT_NO_DATA and 'no usable GPS' in err

  def test_no_thumbnails_in_2018_log(self, c2k19):
    assert gl.load_thumbnails(segments.resolve_inputs([str(c2k19)]), 'rlog') == []
    assert gl.nearest_thumb([], 0) is None

  def test_merge_on_real_timestamps(self, ctx_a):
    # the 10 Hz u-blox publication times of drive A as a stream of presses: one kept per window
    monos = [round(f.mono_s * 1e9) for f in ctx_a.fixes]
    kept = gl.merge_bookmarks(list(reversed(monos)), 0.95)
    assert kept == sorted(kept) and kept[0] == monos[0]
    assert all((b - a) / 1e9 > 0.95 for a, b in itertools.pairwise(kept))
    assert all(min(abs(m - k) for k in kept if k <= m) / 1e9 <= 0.95 for m in monos)
    assert 55 <= len(kept) <= 62  # 60 s of fixes
    assert gl.merge_bookmarks(monos, 0) == monos


# ---------------------------------------------------------------- frame

class TestFrame:
  def test_frame_table_of_legacy_log(self, c2k19_ctx):
    t = gl.frame_table(c2k19_ctx, 'fcamera')
    # 1200 road-camera frames out of 3754 EncodeIdx events of three encoders (each logged twice)
    assert [f.frame_idx for f in t] == list(range(1200))
    assert {f.time_basis for f in t} == {'camera_eof'} and {f.time_unc_s for f in t} == {frames.FRAME_PERIOD_S}
    dt = np.diff([f.ts_sof for f in t]) / 1e9
    assert np.median(dt) == pytest.approx(0.05, abs=0.001) and dt.min() > 0.03 and dt.max() < 0.08
    assert len(gl.frame_table(c2k19_ctx, 'qcamera')) == 0

  def test_frame_outputs(self, frame600, c2k19_ctx):
    assert frame600['rc'] == 0, frame600['err']
    info = frame600['info']
    ref = frames.find_frame(gl.frame_table(c2k19_ctx, 'fcamera'), C2K19_SEG, 600)
    fix = gnss.interpolate(c2k19_ctx.fixes, ref.ts_sof / 1e9)
    assert (info['lat'], info['lon']) == (pytest.approx(fix.lat, abs=1e-7), pytest.approx(fix.lon, abs=1e-7))
    assert info['gps'] == {'service': 'gpsLocationExternal', 'source': 'ublox', 'fix_basis': 'evidence', 'n_logged': 579, 'n_kept': 579}
    # uncalibrated 2018 camera: the azimuth is the course over ground, ±4°
    assert info['calibrated'] is False and info['camera_azimuth_deg'] == pytest.approx(info['course_deg'])
    assert info['azimuth_sigma_deg'] == pytest.approx(math.hypot(4.0, fix.course_acc_deg), abs=0.01)
    assert 0 < info['course_deg'] < 5  # driving north on Junipero Serra Blvd
    # the 1164x874 video identifies the EON camera (f = 910 px): hfov 2 atan(582 / 910) = 65.2°
    assert info['hfov_deg'] == pytest.approx(math.degrees(2 * math.atan(582 / 910)), abs=0.01)
    # time from the camera's end of frame (no timestampSof in 2018): the timebase's ±0.2 s and the fallback's ±0.05 s
    assert info['frame_time_basis'] == 'camera_eof'
    assert info['uncertainty_s'] == pytest.approx(math.hypot(0.2, 0.05), abs=1e-3)
    assert info['utc_iso'] == timebase.iso_utc(c2k19_ctx.tb.utc(ref.ts_sof / 1e9))
    # no deviceMotion in 2018: the legacy gyro says the car is not turning (|z| < 0.042 rad/s on the whole drive)
    assert (info['turning'], info['turning_source']) == (False, 'gyro')
    assert info['camera_height_m'] == gl.DEFAULT_CAM_HEIGHT_M

  def test_still_is_the_real_frame(self, frame600):
    info = frame600['info']
    rgb, sha = frames.extract_still(str(realdata.fetch('c2k19/fcamera')), 600)
    assert rgb.shape == (874, 1164, 3) and info['image_sha256'] == sha
    assert info['video_sha256'] == realdata.SOURCES['c2k19/fcamera'].sha256
    data = (frame600['dir'] / 'still.jpg').read_bytes()
    assert data[:2] == gl.JPEG_SOI
    assert b'Lavc' not in data and b'Exif' not in data  # no encoder or camera metadata

  def test_cone_and_overlay(self, frame600):
    info, cone = frame600['info'], frame600['cone']
    ring = cone['features'][0]['geometry']['coordinates'][0]
    apex = ring[0]
    # GeoJSON coordinates are written with 6 decimals (0.1 m)
    assert apex == ring[-1] and apex == [pytest.approx(info['lon'], abs=1e-6), pytest.approx(info['lat'], abs=1e-6)]
    arc = ring[1:-1]
    assert len(arc) == gl.CONE_ARC_POINTS
    for lon, lat in arc:
      assert geo.haversine_m(info['lat'], info['lon'], lat, lon) == pytest.approx(300, rel=0.002)
    edges = [geo.initial_bearing_deg(info['lat'], info['lon'], lat, lon) for lon, lat in (arc[0], arc[-1])]
    half = info['hfov_deg'] / 2
    assert geo.wrap180(edges[0] - (info['camera_azimuth_deg'] - half)) == pytest.approx(0, abs=0.05)
    assert geo.wrap180(edges[1] - (info['camera_azimuth_deg'] + half)) == pytest.approx(0, abs=0.05)
    kml = ET.parse(frame600['dir'] / 'still.kml').getroot()
    cam = next(kml.iter(f'{KML}Camera'))
    # an uncalibrated camera has no measured roll or pitch: the overlay is level and looks along the azimuth
    assert float(cam.find(f'{KML}roll').text) == 0 and float(cam.find(f'{KML}tilt').text) == 90
    assert float(cam.find(f'{KML}heading').text) == pytest.approx(info['camera_azimuth_deg'], abs=0.01)
    assert float(cam.find(f'{KML}altitude').text) == pytest.approx(info['camera_height_m'])
    assert next(kml.iter(f'{KML}href')).text == 'still.jpg'

  def test_sun(self, frame600):
    info, sun = frame600['info'], frame600['info']['sun']
    az, el = solar.sun_position(timebase.parse_iso_utc(info['utc_iso']), info['lat'], info['lon'])
    # 09:15 local time on 2 August: the sun is low in the east, far to the right of a camera looking north
    assert (sun['az'], sun['el']) == (pytest.approx(az, abs=0.01), pytest.approx(el, abs=0.01))
    assert 85 < sun['az'] < 100 and 30 < sun['el'] < 40 and sun['day_phase'] == 'day'
    assert sun['rel_az'] == pytest.approx(float(geo.wrap180(az - info['camera_azimuth_deg'])), abs=0.01)
    assert sun['in_view'] is False and sun['pixel'] is None and abs(sun['rel_az']) > info['hfov_deg'] / 2
    assert sun['shadow_az'] == pytest.approx((sun['az'] + 180) % 360, abs=0.01)
    names = [f['properties'].get('name') for f in frame600['cone']['features']]
    assert names == ['field of view', 'camera', 'toward the sun']

  def test_frame_outputs_carry_no_identifiers(self, frame600, c2k19_ctx):
    names = sorted(os.listdir(frame600['dir']))
    assert names == ['cone.geojson', 'still.jpg', 'still.json', 'still.kml']
    data = _all_bytes([frame600['dir'] / n for n in names])
    assert C2K19_DONGLE in c2k19_ctx.identifiers
    for ident in c2k19_ctx.identifiers:
      assert ident.encode().lower() not in data.lower()

  def test_frozen_gps_heading_unknown(self, real_files, tmp_path):
    # a copy of comma2k19 whose u-blox and Android fixes are all frozen at the first real fix with speed 0, as a GPS
    # spoofer holding a position would leave it: there is no course, so no cone or overlay is drawn, but the still
    # and still.json are written. (The video and carState show the car moving at ~20 m/s; geolocate does not check
    # that, consistency.py does.)
    evs = realdata.load_events(real_files('c2k19/rlog'))
    fixes = [g for _, g in realdata.gps_events(evs)]
    lat0, lon0 = fixes[0].latitude, fixes[0].longitude
    for g in fixes:
      g.latitude, g.longitude, g.speed = lat0, lon0, 0.0
    root = _write_c2k19_copy(tmp_path / 'r', evs)
    (root / C2K19_SEG_DIR / 'fcamera.hevc').symlink_to(real_files('c2k19/fcamera'))
    out = tmp_path / 'o'
    rc, _, err = run('frame', root, '--frame', f'{C2K19_SEG}:600', '-o', out)
    assert rc == gl.EXIT_NO_DATA and 'heading unknown' in err
    assert sorted(os.listdir(out)) == ['still.jpg', 'still.json']
    info = _geojson(out / 'still.json')
    assert info['course_deg'] is None and info['camera_azimuth_deg'] is None and info['image_sha256']
    assert (info['lat'], info['lon']) == (pytest.approx(lat0, abs=1e-7), pytest.approx(lon0, abs=1e-7))

  def test_utc_selects_the_same_frame(self, c2k19, frame600, tmp_path):
    rc, out, _ = run('frame', c2k19, '--utc', frame600['info']['utc_iso'], '-o', tmp_path, '--no-still')
    assert rc == 0 and f'frame {C2K19_SEG}:600 ' in out
    assert not (tmp_path / 'still.jpg').exists()
    assert _geojson(tmp_path / 'still.json')['frame_idx'] == 600

  def test_utc_outside_the_drive(self, c2k19, tmp_path):
    rc, _, err = run('frame', c2k19, '--utc', '2018-08-02T17:00:00Z', '-o', tmp_path)
    assert rc == gl.EXIT_NO_DATA and 'no fcamera frame within' in err

  def test_frame_before_first_fix(self, c2k19, tmp_path):
    # the first GPS fix arrives 0.10 s after the first frame: no position, so no cone, but the still is written
    rc, _, err = run('frame', c2k19, '--frame', f'{C2K19_SEG}:0', '-o', tmp_path)
    assert rc == gl.EXIT_NO_DATA and 'no GPS position at this frame' in err
    assert sorted(os.listdir(tmp_path)) == ['still.jpg', 'still.json']
    info = _geojson(tmp_path / 'still.json')
    assert info['lat'] is None and info['camera_azimuth_deg'] is None
    rc, _, _ = run('frame', c2k19, '--frame', f'{C2K19_SEG}:{FIRST_FIX_DELAY_FRAMES + 1}', '-o', tmp_path / 'next', '--no-still')
    assert rc == 0

  def test_frame_not_found(self, c2k19, ci_a, tmp_path):
    rc, _, err = run('frame', c2k19, '--frame', f'{C2K19_SEG}:1200', '-o', tmp_path)
    assert rc == gl.EXIT_NO_DATA and 'frame indices 0-1199' in err
    rc, _, err = run('frame', ci_a, '--frame', '0:10', '-o', tmp_path)
    assert rc == gl.EXIT_NO_DATA and 'no fcamera EncodeIdx' in err

  def test_cameras_refused(self, c2k19, tmp_path):
    rc, _, err = run('frame', c2k19, '--frame', f'{C2K19_SEG}:600', '--camera', 'dcamera', '-o', tmp_path)
    assert rc == gl.EXIT_NO_DATA and 'cabin camera' in err
    rc, _, err = run('frame', c2k19, '--frame', f'{C2K19_SEG}:600', '--camera', 'ecamera', '-o', tmp_path)
    assert rc == gl.EXIT_NO_DATA and '--fisheye-approximate' in err
    rc, _, err = run('frame', c2k19, '--frame', f'{C2K19_SEG}:600', '--camera', 'qcamera', '-o', tmp_path)
    assert rc == gl.EXIT_NO_DATA and 'no qcamera EncodeIdx' in err
    assert os.listdir(tmp_path) == []

  def test_caption_with_identifier_refused_before_writing(self, c2k19, tmp_path):
    out = tmp_path / 'o'
    rc, _, err = run('frame', c2k19, '--frame', f'{C2K19_SEG}:600', '-o', out, '--caption', f'from {C2K19_DONGLE}')
    assert rc == gl.EXIT_NO_DATA and 'identifier' in err
    assert not out.exists()

  def test_caption_kept(self, c2k19, tmp_path):
    rc, _, _ = run('frame', c2k19, '--frame', f'{C2K19_SEG}:600', '-o', tmp_path, '--no-still', '--caption', 'Junipero Serra Blvd')
    assert rc == 0 and _geojson(tmp_path / 'still.json')['caption'] == 'Junipero Serra Blvd'

  @pytest.mark.parametrize('extra', [['--range-m', 'nan'], ['--range-m', '0'], ['--frame', '40'], ['--frame', 'a:b']])
  def test_bad_args_refused(self, c2k19, tmp_path, extra):
    argv = ['frame', str(c2k19), '-o', str(tmp_path), *extra]
    if '--frame' not in extra:
      argv += ['--frame', f'{C2K19_SEG}:600']
    with pytest.raises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
      gl.main(argv)
    assert e.value.code == 2


class TestPose:
  """Camera pose on the CI drives, which have real calibration and deviceMotion but no video."""

  def test_uncalibrated_start_of_drive_a(self, ctx_a):
    # calibrationd reports 'uncalibrated' for the first 37 s of drive A
    fp = gl.pose_at(ctx_a, round(ctx_a.fixes[100].mono_s * 1e9), 'fcamera')
    assert fp.calib.status == 'uncalibrated' and not fp.calibrated
    assert fp.cam_az == pytest.approx(fp.course) and fp.pitch_down == 0.0 and fp.pose_sigma == 4.0
    assert any('not calibrated' in n for n in fp.notes)

  def test_calibrated_drive_a(self, ctx_a):
    f = ctx_a.fixes[500]
    fp = gl.pose_at(ctx_a, round(f.mono_s * 1e9), 'fcamera')
    cal = fp.calib
    assert fp.calibrated and cal.status == 'calibrated'
    # optical axis = course - calibrated yaw (-0.055° on drive A), pitch from calibration, ±1°
    assert fp.cam_az == pytest.approx(float(geo.wrap360(fp.course - math.degrees(cal.rpy[2]))), abs=1e-9)
    assert abs(fp.cam_az - fp.course) == pytest.approx(0.055, abs=0.01)
    assert fp.pitch_down == pytest.approx(math.degrees(cal.rpy[1])) and fp.pose_sigma == 1.0
    assert gl.camera_height(cal) == pytest.approx(1.209, abs=0.001)
    assert (fp.turning, fp.turning_source) == (False, 'deviceMotion')  # |yaw rate| <= 0.046 rad/s on drive A
    # no initData and no video: the device, and so the lens, is unknown
    assert fp.model is None and any('no camera model' in n for n in fp.notes)
    assert not any('not calibrated' in n for n in fp.notes)

  def test_turning_on_drive_b(self, ctx_b):
    turning = [f for f in ctx_b.fixes if gl.is_turning(ctx_b.drive.motion, f.mono_s)]
    assert turning  # drive B turns at up to 0.44 rad/s near the end of its fixes
    fp = gl.pose_at(ctx_b, round(turning[0].mono_s * 1e9), 'fcamera')
    assert fp.turning and fp.turning_source == 'deviceMotion' and gl.TURNING_CAVEAT in fp.notes

  def test_slow_course_from_track_chord(self, ctx_b):
    kinds = set()
    for f in ctx_b.fixes:
      fp = gl.pose_at(ctx_b, round(f.mono_s * 1e9), 'fcamera')
      if f.speed >= gnss.MIN_COURSE_SPEED:
        assert fp.course_sigma == f.course_acc_deg
        kinds.add('gnss')
      elif fp.cam_az is None:
        assert fp.course_sigma == 180.0
        kinds.add('unknown')
      else:
        assert fp.course_sigma == 5.0  # bearing of a 15 m chord of the track
        kinds.add('chord')
    assert kinds == {'gnss', 'chord', 'unknown'}

  def test_no_fix_no_pose(self, ctx_b):
    # drive B's first 34 s have no fix
    fp = gl.pose_at(ctx_b, round((ctx_b.fixes[0].mono_s - 10) * 1e9), 'fcamera')
    assert fp.fix is None and fp.cam_az is None and fp.course is None

  def test_turning_sources(self, c2k19_ctx, ctx_a):
    m = c2k19_ctx.fixes[100].mono_s
    assert gl.turning_at(c2k19_ctx.drive.motion, m, gyro=c2k19_ctx.drive.gyro) == (False, 'gyro')
    assert gl.turning_at(c2k19_ctx.drive.motion, m) == (None, None)
    assert gl.is_turning(ctx_a.drive.motion, ctx_a.fixes[100].mono_s) is False


# ---------------------------------------------------------------- triangulate

class TestTriangulate:
  def test_real_pole(self, pole, c2k19_ctx):
    assert pole['rc'] == 0, pole['err']
    lm = pole['fc']['features'][0]
    p = lm['properties']
    lon, lat = lm['geometry']['coordinates']
    assert p['n_picks'] == len(POLE_PICKS)
    # 10 picks over 3 s agree to 0.35 m, and chi2/dof ~0.4-1 says the stated 2 px and course errors are honest
    assert max(abs(r) for r in p['residuals_m']) < 0.5
    assert 0.1 < p['error_budget']['chi2_per_dof'] < 2.0
    # the shared ±4° calibration bias (uncalibrated 2018 camera) dominates, along the line of sight
    eb = p['error_budget']
    assert eb['common_bias_deg'] == 4.0 and eb['common_bias_shift_m'] > 3 * eb['bearing_only_semi_major_m']
    assert p['semi_major_m'] >= eb['common_bias_shift_m'] and p['semi_minor_m'] < 1.0
    assert eb['observer_sigma_m'] == pytest.approx(0.27, abs=0.02) and eb['observer_sigma_assumed'] is False
    # the pole is on the median: 3-7 m left of the car's track, ahead of where the last pick was taken
    last = next(f for f in pole['fc']['features'][1:] if f['properties'].get('frame_idx') == 120)['properties']
    e, n = geo.to_enu(last['lat'], last['lon'], lat, lon)
    course = math.radians(c2k19_ctx.fixes[60].course_deg)
    ahead = e * math.sin(course) + n * math.cos(course)
    left = -(e * math.cos(course) - n * math.sin(course))
    assert 0 < ahead < 15 and 3 < left < 7
    assert 'outer 15%' in pole['err'] and 'pick 40:120' in pole['err']  # the last pick is near the image edge

  def test_outputs(self, pole):
    feats = pole['fc']['features']
    lines = [f for f in feats if f['geometry']['type'] == 'LineString']
    assert [ln['properties']['frame_idx'] for ln in lines] == sorted(POLE_PICKS)
    for ln in lines:
      q = ln['properties']
      assert q['u'] == POLE_PICKS[q['frame_idx']] and 0.25 < q['sigma_deg'] < 0.45 and q['turning'] is False
    # bearings swing left as the pole is approached
    bearings = [float(geo.wrap180(ln['properties']['bearing_deg'])) for ln in lines]
    assert all(b < a for a, b in itertools.pairwise(bearings))
    assert feats[-1]['properties']['name'] == '1-sigma uncertainty ellipse'
    # the drawn ellipse is the one reported: its farthest vertex is the semi-major axis
    lon0, lat0 = feats[0]['geometry']['coordinates']
    ring = feats[-1]['geometry']['coordinates'][0]
    assert max(geo.haversine_m(lat0, lon0, la, lo) for lo, la in ring) == pytest.approx(feats[0]['properties']['semi_major_m'], rel=0.02)
    assert C2K19_DONGLE.encode() not in pole['path'].read_bytes()

  def test_leave_one_out_prediction(self, c2k19_ctx):
    # locate the pole without one pick, then predict the column where it must appear in that frame. Inside the image
    # the prediction is within 8 px (0.5°) of the measured column at 12-54 m; the error is the camera's unknown yaw
    # (no calibration in 2018) seen from changing angles. At frame 120 (outer 15%, where the tool warns) the ignored
    # lens distortion makes it 19 px.
    table = gl.frame_table(c2k19_ctx, 'fcamera')
    fps = {n: gl.frame_pose(c2k19_ctx, frames.find_frame(table, C2K19_SEG, n), 'fcamera') for n in POLE_PICKS}
    err = {}
    for n in POLE_PICKS:
      obs = [(fps[k].fix.lat, fps[k].fix.lon, float(geo.wrap360(fps[k].cam_az + fps[k].model.bearing_offset_deg(POLE_PICKS[k]))), 0.3)
             for k in POLE_PICKS if k != n]
      tri = geo.triangulate(obs)
      assert tri.ok
      fp = fps[n]
      az = geo.initial_bearing_deg(fp.fix.lat, fp.fix.lon, tri.lat, tri.lon)
      u, v = gl.project_direction(fp.model, fp.cam_az, fp.pitch_down, az, 0.0)
      assert v == pytest.approx(fp.model.cy)  # on the horizon of an uncalibrated (level) camera
      err[n] = u - POLE_PICKS[n]
    inner = [abs(e) for n, e in err.items() if n != 120]
    assert max(inner) < 10.0
    assert abs(err[120]) > max(inner)

  def test_pick_bearing_round_trip(self, c2k19_ctx):
    # the bearing written for a pick and the projection used for the sun are inverses: each real pick's bearing projects
    # back onto its measured column, on the horizon row of the level (uncalibrated) camera
    table = gl.frame_table(c2k19_ctx, 'fcamera')
    for n, u in POLE_PICKS.items():
      fp = gl.frame_pose(c2k19_ctx, frames.find_frame(table, C2K19_SEG, n), 'fcamera')
      b = float(geo.wrap360(fp.cam_az + fp.model.bearing_offset_deg(u)))
      pu, pv = gl.project_direction(fp.model, fp.cam_az, fp.pitch_down, b, 0.0)
      assert (pu, pv) == (pytest.approx(u, abs=1e-6), pytest.approx(fp.model.cy, abs=1e-6))

  def test_nearly_parallel_rejected(self, c2k19, tmp_path):
    # three real picks only 1.5 s apart: the bearings differ by less than 10°
    rc, _, err = run('triangulate', c2k19, *_pick_args([60, 80, 100]), '-o', tmp_path / 'x.geojson')
    assert rc == gl.EXIT_TRIANGULATION and 'nearly parallel' in err and 'farther apart' in err
    assert not (tmp_path / 'x.geojson').exists()

  def test_single_pick_rejected(self, c2k19, tmp_path):
    rc, _, err = run('triangulate', c2k19, *_pick_args([90]), '-o', tmp_path / 'x.geojson')
    assert rc == gl.EXIT_TRIANGULATION and 'at least 2' in err

  @pytest.mark.parametrize('pick, msg', [(f'{C2K19_SEG}:90:1200', 'outside the image'), (f'{C2K19_SEG}:1300:500', 'not found'),
                                         (f'{C2K19_SEG}:0:500', 'no GPS position')])
  def test_bad_picks(self, c2k19, tmp_path, pick, msg):
    rc, _, err = run('triangulate', c2k19, '--pick', pick, *_pick_args([120]), '-o', tmp_path / 'x.geojson')
    assert rc == gl.EXIT_NO_DATA and msg in err

  def test_pick_on_drive_without_video(self, ci_a, tmp_path):
    rc, _, err = run('triangulate', ci_a, '--pick', '0:10:500', '--pick', '0:50:600', '-o', tmp_path / 'x.geojson')
    assert rc == gl.EXIT_NO_DATA and 'no fcamera EncodeIdx' in err

  def test_dcamera_refused(self, c2k19, tmp_path):
    rc, _, err = run('triangulate', c2k19, *_pick_args([60, 120]), '--camera', 'dcamera', '-o', tmp_path / 'x.geojson')
    assert rc == gl.EXIT_NO_DATA and 'cabin camera' in err

  def test_error_never_shrinks_below_prior(self, c2k19_ctx):
    # with chi2/dof < 1 (real picks agreeing better than stated) the bearing part stays the a-priori covariance
    table = gl.frame_table(c2k19_ctx, 'fcamera')
    obs = []
    for n in sorted(POLE_PICKS):
      fp = gl.frame_pose(c2k19_ctx, frames.find_frame(table, C2K19_SEG, n), 'fcamera')
      obs.append((fp.fix.lat, fp.fix.lon, float(geo.wrap360(fp.cam_az + fp.model.bearing_offset_deg(POLE_PICKS[n]))),
                  math.hypot(math.degrees(2.0 / fp.model.fx), fp.course_sigma)))
    tri = geo.triangulate(obs)
    assert tri.ok
    err = gl.landmark_error(obs, tri, 4.0, 0.27)
    no_bias = gl.landmark_error(obs, tri, 0.0, 0.0)
    assert err.chi2_per_dof < 1
    assert no_bias.semi_major_m == pytest.approx(err.bearing_semi_major_m, rel=1e-6)
    assert err.semi_major_m > no_bias.semi_major_m and err.common_bias_shift_m > 3.0


# ---------------------------------------------------------------- helpers on real data and CLI input parsing

class TestHelpers:
  def test_accuracy_runs_of_drive_b(self, ctx_b):
    pts = [gl.TPoint(f, None, 0.0) for f in ctx_b.fixes]
    seg = gl.split_segments(pts)[0]
    runs = gl.acc_runs(seg)
    assert [c for c, _ in runs][:2] == ['bad', 'warn']  # 48 m, then 10-30 m after acquisition
    assert runs[-1][0] == 'good'
    for (_, a), (_, b) in itertools.pairwise(runs):
      assert a[-1] is b[0]  # adjacent runs share a point, so the line has no hole
    assert gl.acc_class(None) == 'neutral'

  def test_split_segments_by_jump(self, ctx_a):
    pts = [gl.TPoint(f, None, 0.0) for f in ctx_a.fixes]
    assert len(gl.split_segments(pts)) == 1
    # at 30 m/s, 0.1 s between fixes: a 2 m jump limit splits at every fix
    assert len(gl.split_segments(pts, jump_m=2.0)) == len(pts)

  def test_parse_cli_values(self):
    assert gl.parse_zone('37.7217,-122.4723,50') == gl.Zone(37.7217, -122.4723, 50.0)
    assert gl.parse_pick('40:110:327.0') == (40, 110, 327.0)
    assert gl._parse_frame('40:600') == (40, 600)
    for bad in ('1,2', '37,-122,0', '37,-122,-5', '91,0,5', '37,-181,5', '37,-122,inf', 'a,b,c'):
      with pytest.raises(argparse.ArgumentTypeError):
        gl.parse_zone(bad)
    for bad in ('40:110', '40:110:nan', '40:x:3', '40:110:inf'):
      with pytest.raises(argparse.ArgumentTypeError):
        gl.parse_pick(bad)

  def test_project_direction_matches_pinhole(self, c2k19_ctx, ctx_a, frame600):
    # the EON camera model of the real 2018 video, drive A's real calibrated pitch and the real sun elevation of frame
    # 600, checked against the textbook pinhole projection (Hartley & Zisserman, Multiple View Geometry, 6.1):
    # level camera, direction at relative azimuth a and elevation e: u = cx + f tan(a), v = cy - f tan(e) / cos(a)
    m = camera.camera_model('', '', 'fcamera', c2k19_ctx.video_size(c2k19_ctx.video_path('fcamera', C2K19_SEG)))
    el = frame600['info']['sun']['el'] * 0.5  # half the sun's elevation: inside the 51° vertical field of view
    for rel in (-20.0, 0.0, 20.0):
      u, v = gl.project_direction(m, 10.0, 0.0, 10.0 + rel, el)
      assert u == pytest.approx(m.cx + m.fx * math.tan(math.radians(rel)), abs=1e-6)
      # the off-axis vertical coordinate is tan(e)/cos(a), not tan(e) (18 px apart at a = 20° here)
      assert v == pytest.approx(m.cy - m.fy * math.tan(math.radians(el)) / math.cos(math.radians(rel)), abs=1e-6)
    # a camera pitched down by p sees the horizon straight ahead f tan(p) above the image centre. Real pitches: the road's
    # vanishing point in this video is at row 385 (see POLE_PICKS), 52 px above cy, i.e. 3.3° down; drive A's
    # calibrationd pitch is 0.064°
    cal_a = next(c for c in ctx_a.drive.calib if c.status == 'calibrated')
    for pitch in (math.degrees(math.atan((m.cy - VANISHING_ROW) / m.fy)), math.degrees(cal_a.rpy[1])):
      u, v = gl.project_direction(m, 10.0, pitch, 10.0, 0.0)
      assert u == pytest.approx(m.cx, abs=1e-6) and v == pytest.approx(m.cy - m.fy * math.tan(math.radians(pitch)), abs=1e-6)
    assert gl.project_direction(m, 10.0, math.degrees(math.atan((m.cy - VANISHING_ROW) / m.fy)), 10.0, 0.0)[1] == pytest.approx(VANISHING_ROW)
    # behind the camera, and outside the 65° horizontal field of view: not in view
    assert gl.project_direction(m, 10.0, 0.0, 190.0, 0.0) is None
    assert gl.project_direction(m, 10.0, 0.0, 10.0 + m.hfov_deg / 2 + 1, 0.0) is None
    # the real sun at frame 600 (az 93°, camera looking north) is out of view
    info = frame600['info']
    assert gl.project_direction(m, info['camera_azimuth_deg'], 0.0, info['sun']['az'], info['sun']['el']) is None

  def test_camera_model_of_2018_video(self, c2k19_ctx):
    path = c2k19_ctx.video_path('fcamera', C2K19_SEG)
    assert c2k19_ctx.video_size(path) == (1164, 874)
    m = camera.camera_model('', '', 'fcamera', c2k19_ctx.video_size(path))
    assert (m.fx, m.cx, m.cy, m.fisheye) == (910.0, 582.0, 437.0, False)
    assert gl.frame_time_uncertainty(c2k19_ctx.tb, gl.frame_table(c2k19_ctx, 'fcamera')[0]) == pytest.approx(math.hypot(0.2, 0.05))
