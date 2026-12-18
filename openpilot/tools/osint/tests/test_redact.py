import bz2
import csv
import hashlib
import io
import json
import os
import re
import shutil
import struct
import xml.etree.ElementTree as ET
from collections import Counter

import pytest
import zstandard

from openpilot.cereal import log
from openpilot.tools.osint import redact
from openpilot.tools.osint.common import evidence as ev
from openpilot.tools.osint.common import fixtures as fx
from openpilot.tools.osint.common import frames, geo, gnss, segments
from openpilot.tools.osint.common.logio import iter_timed, load_drive, read_log

HAVE_FFMPEG = shutil.which('ffmpeg') is not None and shutil.which('ffprobe') is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason='ffmpeg/ffprobe not installed')

SPEC = fx.DriveSpec(sensitive=True, n_segments=3, seg_len_s=30.0, speed_mps=10.0, ublox_gnss=True)
SECRETS = ['0123456789abcdef', 'SERIAL123456', 'octo-tester', 'SN98765432', 'SOM42', SPEC.vin, 'TestTel', SPEC.route_id]
BASE = ['--trim-m', '100', '--exclude-last-gps', '100']
N_VIDEO = 40


def _cabin_event(mono_ns: int):
  e = log.Event.new_message()
  e.logMonoTime = mono_ns
  c = e.init('cabinCameraState')
  c.frameId = 1
  return e


def build_src(root: str, spec: fx.DriveSpec = SPEC, video: bool = True) -> str:
  segs = fx.drive_events(spec)
  for n, evs in enumerate(segs):
    t0 = spec.mono0_s + n * spec.seg_len_s
    for k in range(3):
      e = _cabin_event(round((t0 + 1 + k) * 1e9))
      i = next(j for j, x in enumerate(evs) if x.logMonoTime > e.logMonoTime and x.which() != 'initData')
      evs.insert(i, e)
  fx.write_route(root, spec, segs, kinds=('rlog', 'qlog'))
  if video:
    for n in range(spec.n_segments):
      d = os.path.join(root, f'{spec.route_id}--{n}')
      fx.make_ts(os.path.join(d, 'qcamera.ts'), N_VIDEO, audio=True)
      fx.make_hevc(os.path.join(d, 'fcamera.hevc'), N_VIDEO)
      shutil.copyfile(os.path.join(d, 'fcamera.hevc'), os.path.join(d, 'dcamera.hevc'))
  return root


def decompressed(path: str) -> bytes:
  with open(path, 'rb') as f:
    raw = f.read()
  if raw.startswith(b'\x28\xb5\x2f\xfd'):
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw), read_across_frames=True) as r:
      return r.read()
  if raw.startswith(b'BZh'):
    return bz2.decompress(raw)
  return raw


def all_files(d: str) -> list[str]:
  return sorted(os.path.join(dp, f) for dp, _, fs in os.walk(d) for f in fs)


def log_files(d: str) -> list[str]:
  return [p for p in all_files(d) if p.endswith(('rlog.zst', 'qlog.zst', 'rlog', 'qlog', 'rlog.bz2', 'qlog.bz2'))]


def service_counts(d: str) -> Counter:
  c: Counter = Counter()
  for p in log_files(d):
    c.update(e.which() for e in read_log(p).events)
  return c


def output_fixes(d: str) -> list[gnss.GpsFix]:
  out = []
  for p in log_files(d):
    for mono, w, g in iter_timed(read_log(p).events):
      if w in ('gpsLocationExternal', 'gpsLocation'):
        out.append(gnss.normalize(w, mono, g))
  return out


def redaction(d: str) -> dict:
  with open(os.path.join(d, redact.REDACTION), encoding='utf-8') as f:
    return json.load(f)


def run_logs(src: str, out: str, *extra: str, seed: str = 's1') -> int:
  return redact.main(['logs', src, out, '--seed', seed, *BASE, *extra])


@pytest.fixture(scope='module')
def src(tmp_path_factory):
  return build_src(str(tmp_path_factory.mktemp('src')), video=HAVE_FFMPEG)


@pytest.fixture(scope='module')
def out_s1(src, tmp_path_factory):
  out = str(tmp_path_factory.mktemp('red') / 'out')
  assert run_logs(src, out, *(['--keep-video'] if HAVE_FFMPEG else [])) == 0
  return out


@pytest.fixture(scope='module')
def orig_fixes(src):
  fixes, _ = gnss.filter_fixes(load_drive(segments.resolve_inputs([src]), services={'gps'}).gps)
  return fixes


# ---------------------------------------------------------------- logs

def test_no_identifiers_in_any_output(out_s1):
  files = all_files(out_s1)
  assert any(p.endswith('rlog.zst') for p in files) and any(p.endswith('qlog.zst') for p in files)
  for p in files:
    data = decompressed(p).lower()
    for s in SECRETS:
      assert s.lower().encode() not in data, f'{s} found in {os.path.relpath(p, out_s1)}'
  for p in files:
    assert SPEC.route_id not in os.path.relpath(p, out_s1)


def test_no_gps_near_start_end_or_last_position(out_s1, orig_fixes):
  fixes = output_fixes(out_s1)
  assert len(fixes) > 100
  protected = [(orig_fixes[0].lat, orig_fixes[0].lon), (orig_fixes[-1].lat, orig_fixes[-1].lon), (SPEC.lat0, SPEC.lon0)]
  for f in fixes:
    for lat, lon in protected:
      assert geo.haversine_m(f.lat, f.lon, lat, lon) > 100.0
  # the middle of the route survives
  mid = SPEC.position(SPEC.mono0_s + 45)
  assert min(geo.haversine_m(f.lat, f.lon, *mid) for f in fixes) < 5.0


def test_dropped_services_and_counts_match(src, out_s1):
  before, after = service_counts(src), service_counts(out_s1)
  assert before['cabinCameraState'] > 0 and before['ubloxGnss'] > 0
  assert after['cabinCameraState'] == 0
  assert after['ubloxGnss'] == 0
  red = redaction(out_s1)
  ps = red['per_service']
  for svc in set(before) | set(after):
    rec = ps.get(svc, {'kept': 0, 'dropped': 0, 'modified': 0})
    assert rec['kept'] + rec['modified'] == after[svc], svc
    assert rec['dropped'] == before[svc] - after[svc], svc
  assert red['gps_removed']['n_points'] == ps['gpsLocationExternal']['dropped'] > 0
  assert ps['initData']['modified'] == before['initData']
  assert 'cabinCameraState' in red['policy']['drop_services'] and 'ubloxGnss' in red['policy']['drop_services']
  assert red['dropped_residual_identifier'] == {}
  assert 'HardwareSerial' in red['params_removed'] and 'LastGPSPosition' in red['params_removed']
  assert red['commands_removed'] == 2


def test_public_init_data_is_clean(out_s1):
  p = [x for x in log_files(out_s1) if x.endswith('rlog.zst')][0]
  init = next(e.initData for e in read_log(p).events if e.which() == 'initData')
  assert str(init.dongleId) == ''
  assert {str(e.key) for e in init.params.entries} <= set(redact.privacy.PUBLIC_PARAM_ALLOWLIST)
  assert len(init.commands.entries) == 0
  assert str(init.gitRemote) == 'github.com'
  assert all('serial' not in str(a) for a in init.kernelArgs)
  cp = next(e.carParams for e in read_log(p).events if e.which() == 'carParams')
  assert str(cp.carVin) == '' and len(cp.carFw) == 0


@needs_ffmpeg
def test_video_rules(src, out_s1):
  red = redaction(out_s1)
  assert red['video']['written'] is True
  seg_dirs = sorted(d for d in os.listdir(out_s1) if os.path.isdir(os.path.join(out_s1, d)))
  for d in seg_dirs:
    names = set(os.listdir(os.path.join(out_s1, d)))
    assert 'dcamera.hevc' not in names
    assert {'qcamera.ts', 'fcamera.hevc'} <= names
    info = frames.ffprobe_stream(os.path.join(out_s1, d, 'qcamera.ts'))
    assert info['has_audio'] is False and info['codec_name'] == 'h264'
  assert frames.ffprobe_stream(os.path.join(src, f'{SPEC.route_id}--0', 'qcamera.ts'))['has_audio'] is True
  assert ev.sha256_file(os.path.join(out_s1, seg_dirs[0], 'fcamera.hevc')) == \
         ev.sha256_file(os.path.join(src, f'{SPEC.route_id}--0', 'fcamera.hevc'))
  # frames recorded inside removed windows are listed, not cut
  vf = red['video_frames_in_trim_zones']['fcamera']
  assert vf[0][0] == 0 and vf[0][1] == 0 and vf[0][2] > 100
  assert vf[-1][0] == 2


def test_no_video_by_default(src, tmp_path):
  out = str(tmp_path / 'o')
  assert run_logs(src, out) == 0
  assert not [p for p in all_files(out) if p.endswith(('.hevc', '.ts'))]
  assert redaction(out)['video']['written'] is False
  assert 'no video written' in redaction(out)['video']['note']


def test_output_layout_and_inventory(out_s1):
  from openpilot.tools.osint import evidence as evidence_tool
  dirs = [d for d in os.listdir(out_s1) if os.path.isdir(os.path.join(out_s1, d))]
  assert len(dirs) == 3
  assert all(re.match(segments.DEVICE_SEG_DIR, d) for d in dirs)
  routes = segments.discover(out_s1)
  assert len(routes) == 1 and routes[0].route_id == redaction(out_s1)['route_id']
  assert evidence_tool.main(['inventory', out_s1, '--no-video']) in (0, 1)
  man = json.load(open(os.path.join(out_s1, redact.MANIFEST)))
  assert man['schema'] == 'osint-manifest/1' and man['route_id'] == routes[0].route_id
  for s in man['segments']:
    for f in s['files']:
      assert ev.sha256_file(os.path.join(out_s1, f['relpath'])) == f['sha256']
  with open(os.path.join(out_s1, redact.MANIFEST_SHA)) as f:
    assert f.read().split()[0] == ev.sha256_file(os.path.join(out_s1, redact.MANIFEST))
  led = ev.Ledger(os.path.join(out_s1, redact.CUSTODY))
  assert led.verify()[0] and led.entries()[0]['action'] == 'derived by redaction'


def test_redaction_record_has_no_coordinates(src, out_s1):
  red = redaction(out_s1)
  assert red['schema'] == redact.SCHEMA
  txt = json.dumps(red)
  assert f'{SPEC.lat0:.3f}' not in txt and f'{SPEC.lon0:.3f}' not in txt
  assert red['policy']['exclude_radii_m'] == [] and red['policy']['exclude_last_gps_m'] == 100.0
  assert red['seed_check'] == redact.seed_check(b's1')
  n_orig = sum(len(s.files) for s in segments.resolve_inputs([src]).segments)
  assert len(red['original']['file_commitments']) == n_orig == (15 if HAVE_FFMPEG else 6)
  assert red['limitations'] == redact.LIMITATIONS


def test_determinism_and_seed(src, out_s1, tmp_path):
  out2 = str(tmp_path / 'again')
  assert run_logs(src, out2, *(['--keep-video'] if HAVE_FFMPEG else [])) == 0
  a, b = redaction(out_s1), redaction(out2)
  assert a['outputs'] == b['outputs']
  assert ev.sha256_file(os.path.join(out_s1, redact.REDACTION)) == ev.sha256_file(os.path.join(out2, redact.REDACTION))
  out3 = str(tmp_path / 'other')
  assert run_logs(src, out3, seed='s2') == 0
  assert redaction(out3)['route_id'] != a['route_id']
  assert redaction(out3)['seed_check'] != a['seed_check']


def test_verify_lineage(src, out_s1, tmp_path, capsys):
  assert redact.main(['verify-lineage', src, out_s1, '--seed', 's1']) == 0
  assert 'LINEAGE CONFIRMED' in capsys.readouterr().out
  bad = str(tmp_path / 'bad')
  shutil.copytree(out_s1, bad)
  rl = [p for p in log_files(bad) if p.endswith('rlog.zst')][1]
  fx.flip_byte(rl, os.path.getsize(rl) // 2)
  assert redact.main(['verify-lineage', src, bad, '--seed', 's1']) == 4
  out = capsys.readouterr().out
  assert 'DIFFERS' in out and os.path.relpath(rl, bad) in out
  assert redact.main(['verify-lineage', src, out_s1, '--seed', 'wrong']) == 64


def test_verify_lineage_needs_same_zones(src, tmp_path):
  out = str(tmp_path / 'z')
  mid = SPEC.position(SPEC.mono0_s + 45)
  zone = f'{mid[0]},{mid[1]},50'
  assert run_logs(src, out, '--exclude', zone) == 0
  assert redact.main(['verify-lineage', src, out, '--seed', 's1']) == 64
  assert redact.main(['verify-lineage', src, out, '--seed', 's1', '--exclude', zone]) == 0
  # coordinates of the zone are never stored, only radius and an HMAC commitment
  txt = open(os.path.join(out, redact.REDACTION)).read()
  assert f'{mid[0]:.4f}' not in txt
  assert all(geo.haversine_m(f.lat, f.lon, *mid) > 50 for f in output_fixes(out))


def test_verify_lineage_detects_changed_original(src, out_s1, tmp_path):
  orig = str(tmp_path / 'orig')
  shutil.copytree(src, orig)
  q = os.path.join(orig, f'{SPEC.route_id}--1', 'qlog.zst')
  fx.flip_byte(q, 40)
  assert redact.main(['verify-lineage', orig, out_s1, '--seed', 's1']) == 4


def test_sealed_source_ledger(tmp_path):
  from openpilot.tools.osint import evidence as evidence_tool
  s = build_src(str(tmp_path / 'src'), video=False)
  assert evidence_tool.main(['seal', s, '--case', 'c1', '--operator', 'analyst']) in (0, 1)
  out = str(tmp_path / 'out')
  assert run_logs(s, out, '--operator', 'analyst') == 0
  led = ev.Ledger(os.path.join(s, 'CUSTODY.jsonl'))
  ok, _, _ = led.verify()
  assert ok
  ents = led.entries()
  assert ents[-1]['action'] == 'redacted export' and ents[-1]['tool'] == 'redact'
  assert ents[-1]['extra']['redaction_sha256'] == hashlib.sha256(ev.canonical_json(redaction(out))).hexdigest()
  assert redaction(out)['original']['manifest_sha256'] == ev.sha256_file(os.path.join(s, 'MANIFEST.json'))
  o0 = ev.Ledger(os.path.join(out, 'CUSTODY.jsonl')).entries()[0]
  assert o0['extra']['original_manifest_sha256'] == ev.sha256_file(os.path.join(s, 'MANIFEST.json'))
  assert evidence_tool.main(['verify', s]) == 0   # the original stays verifiable


def test_leak_scan_deletes_output(src, tmp_path, monkeypatch, capsys):
  orig_edit = redact.edit_init

  def leaky(i, ctx):
    dongle = str(i.dongleId)
    orig_edit(i, ctx)
    i.dongleId = dongle

  monkeypatch.setattr(redact, 'edit_init', leaky)
  # layer 1 (per-event residual check) drops the event; the output is still clean
  out1 = str(tmp_path / 'layer1')
  assert run_logs(src, out1) == 0
  assert redaction(out1)['dropped_residual_identifier']['initData'] > 0
  assert service_counts(out1)['initData'] == 0
  # disable layer 1: the final leak scan must catch it, delete OUT and exit 2
  monkeypatch.setattr(redact, 'residual_identifier', lambda data, needles: False)
  out2 = str(tmp_path / 'layer2')
  assert run_logs(src, out2) == 2
  assert not os.path.exists(out2)
  err = capsys.readouterr().err
  assert 'dongle_id' in err and '0123456789abcdef' not in err


def test_internal_level(src, tmp_path):
  out = str(tmp_path / 'internal')
  assert run_logs(src, out, '--level', 'internal') == 0
  p = [x for x in log_files(out) if x.endswith('rlog.zst')][0]
  init = next(e.initData for e in read_log(p).events if e.which() == 'initData')
  params = {str(e.key): bytes(e.value) for e in init.params.entries}
  assert params['IsMetric'] == b'1' and 'RecordFront' in params
  assert not set(params) & set(redact.privacy.SENSITIVE_PARAMS)
  d = str(init.dongleId)
  assert re.fullmatch(r'[0-9a-f]{16}', d) and d != SPEC.dongle_id
  assert d == redact.dongle_pseudonym(b's1', SPEC.dongle_id)
  assert str(init.gitRemote) == 'https://github.com/commaai/openpilot.git'
  for f in all_files(out):
    data = decompressed(f).lower()
    for s in SECRETS:
      assert s.lower().encode() not in data
  assert redaction(out)['level'] == 'internal'


def test_grid_snapping(src, tmp_path):
  out = str(tmp_path / 'grid')
  assert run_logs(src, out, '--grid-m', '50') == 0
  fixes = output_fixes(out)
  assert fixes
  for f in fixes:
    lat, lon = redact.snap(f.lat, f.lon, 50.0)
    assert geo.haversine_m(lat, lon, f.lat, f.lon) < 0.01
  assert len({(round(f.lat, 7), round(f.lon, 7)) for f in fixes}) < len(fixes) / 10
  assert redaction(out)['per_service']['gpsLocationExternal']['modified'] == len(fixes)


def test_truncated_input_is_recorded(tmp_path):
  s = build_src(str(tmp_path / 'src'), video=False)
  rl = os.path.join(s, f'{SPEC.route_id}--1', 'rlog.zst')
  fx.truncate_file(rl, 0.5)
  out = str(tmp_path / 'out')
  assert run_logs(s, out) == 0
  tr = redaction(out)['truncated_inputs']
  assert [(t['seg'], t['role']) for t in tr] == [(1, 'rlog')]
  assert tr[0]['events_parsed'] > 0
  n_out = sum(1 for _ in read_log([p for p in log_files(out) if f'--1{os.sep}rlog' in p][0]).events)
  assert 0 < n_out <= tr[0]['events_parsed']


def test_no_last_gps_and_no_trim(tmp_path, capsys):
  spec = fx.DriveSpec(sensitive=False, n_segments=2, seg_len_s=30.0, route_id='0000002b--abcdef1234')
  s = str(tmp_path / 'src')
  fx.write_route(s, spec)
  out = str(tmp_path / 'out')
  assert redact.main(['logs', s, out, '--seed', 'x', '--trim-m', '0']) == 0
  red = redaction(out)
  assert red['gps_removed']['n_points'] == 0 and red['gps_removed']['last_gps_position_found'] is False
  assert any('LastGPSPosition' in w for w in red['warnings'])
  assert 'LastGPSPosition' in capsys.readouterr().err


def test_usage_errors(src, out_s1, tmp_path):
  assert redact.main(['logs', src, str(tmp_path / 'o')]) == 64                    # --seed is required
  assert redact.main(['logs', src, out_s1, '--seed', 's']) == 64                  # OUT not empty
  assert redact.main(['logs', src, os.path.join(src, 'inside'), '--seed', 's']) == 64
  assert redact.main(['logs', str(tmp_path / 'nope'), str(tmp_path / 'o2'), '--seed', 's']) == 64
  assert redact.main(['logs', src, str(tmp_path / 'o3'), '--seed', 's', '--exclude', '91,0,10']) == 64
  assert redact.main(['logs', src, str(tmp_path / 'o4'), '--seed', 's', '--grid-m', '0.5']) == 64
  bad = tmp_path / 'x.kml'
  bad.write_text('<kml/>')
  assert redact.main(['geo', str(bad), '--out-dir', str(tmp_path / 'g')]) == 64
  assert redact.main(['verify-lineage', src, str(tmp_path), '--seed', 's1']) == 64


# ---------------------------------------------------------------- unit helpers

def test_pseudonymous_route_id():
  a = redact.pseudonymous_route_id(b's1', SPEC.route_id)
  assert re.fullmatch(segments.ROUTE_PART, a)
  assert a == redact.pseudonymous_route_id(b's1', SPEC.route_id)
  assert a != redact.pseudonymous_route_id(b's2', SPEC.route_id)
  assert re.match(segments.DEVICE_SEG_DIR, f'{a}--0')


def test_remove_windows_catches_pass_between_samples():
  # two fixes 200 m apart on either side of a zone of 30 m: the straight line passes through it
  lat0, lon0 = 34.0, -118.0
  a = geo.from_enu(lat0, lon0, -100.0, 0.0)
  b = geo.from_enu(lat0, lon0, 100.0, 0.0)

  def mk(t, ll):
    return gnss.GpsFix(t, ll[0], ll[1], 0, 10, 90, None, 1.0, None, None, 'ublox', True, 'gpsLocationExternal', 10)

  fixes = [mk(10.0, a), mk(30.0, b)]
  w = redact.remove_windows(fixes, [redact.Zone('user', lat0, lon0, 30.0)], 0.0, 0.0, 100.0)
  assert len(w) == 1 and 16.9 < w[0][0] < 17.1 and 22.9 < w[0][1] < 23.1
  # a trim longer than half the route removes everything
  assert redact.remove_windows(fixes, [], 150.0, 0.0, 100.0) == [[0.0, 100.0]]
  # no fixes at all: everything is removed
  assert redact.remove_windows([], [], 0.0, 5.0, 50.0) == [[5.0, 50.0]]
  # first fix inside a zone extends the window to the start of the route
  w = redact.remove_windows(fixes, [redact.Zone('start', *a, 10.0)], 0.0, 0.0, 100.0)
  assert w[0][0] == 0.0


def test_merge_and_in_windows():
  w = redact.merge_windows([(5, 6), (1, 2), (1.5, 3), (6, 7)])
  assert w == [[1, 3], [5, 7]]
  starts = [x[0] for x in w]
  assert redact.in_windows(2.5, w, starts) and not redact.in_windows(4, w, starts) and redact.in_windows(7, w, starts)


def test_snap_is_idempotent_and_bounded():
  for lat, lon in ((34.01234, -118.98765), (-33.9, 151.2), (0.05, 0.05)):
    s = redact.snap(lat, lon, 100.0)
    assert geo.haversine_m(lat, lon, *s) <= 100.0 * 0.7072 + 0.5
    assert geo.haversine_m(*s, *redact.snap(*s, 100.0)) < 0.01


def test_scan_bytes_classes_and_coordinates():
  n = redact.Needles()
  n.add_text('vin', '1HGCM82633A004352')
  n.add_text('short', 'abc')   # under 6 chars: ignored
  n.add_coord('home_coordinates', 34.123456, -118.654321, 100)
  assert redact.scan_bytes(b'xx1hgcm82633a004352yy', n) == ['vin']
  assert redact.scan_bytes(b'abc', n) == []
  assert redact.scan_bytes(b'[-118.654301, 34.123460]', n) == ['home_coordinates']
  assert redact.scan_bytes(b'..' + struct.pack('<dd', 34.123456, -118.654321) + b'..', n) == ['home_coordinates']
  assert redact.scan_bytes(b'34.1235 ' + b' ' * 200 + b'-118.6543', n) == []


def test_build_needles_include_command_serials(tmp_path):
  init = load_drive(segments.resolve_inputs([fx.write_route(str(tmp_path), fx.DriveSpec(n_segments=1))]), services={'gps'}).init
  n = redact.build_needles(init, SPEC.vin, SPEC.route_id)
  classes = {c for c, _ in n.text}
  assert {'dongle_id', 'hardware_serial', 'github_username', 'vin', 'route_id', 'command_serial'} <= classes
  assert b'sn98765432' in [b for _, b in n.text]


# ---------------------------------------------------------------- geo

def _all_coords(x):
  if isinstance(x, list) and len(x) >= 2 and all(isinstance(v, (int, float)) for v in x[:2]):
    yield x
  elif isinstance(x, list):
    for y in x:
      yield from _all_coords(y)


def test_geo_geojson_from_geolocate_track(src, tmp_path):
  from openpilot.tools.osint import geolocate
  prefix = str(tmp_path / 'track')
  assert geolocate.main(['track', src, '-o', prefix, '--points', '--format', 'geojson,gpx']) == 0
  with open(f'{prefix}.geojson') as f:
    fc = json.load(f)
  for ft in fc['features']:
    ft['properties'].update({'route': SPEC.route_id, 'dongle_id': SPEC.dongle_id, 'note': f'car {SPEC.vin}', 'keep': 'yes'})
  fc['metadata']['vin'] = SPEC.vin
  gj = str(tmp_path / 'in.geojson')
  with open(gj, 'w') as f:
    json.dump(fc, f)
  mid = SPEC.position(SPEC.mono0_s + 45)
  od = str(tmp_path / 'geo')
  rc = redact.main(['geo', gj, f'{prefix}.gpx', '--out-dir', od, '--exclude', f'{mid[0]},{mid[1]},100',
                    '--identifiers-from', src])
  assert rc == 0
  with open(os.path.join(od, 'in.geojson')) as f:
    out = json.load(f)
  coords = [c for ft in out['features'] for c in _all_coords(ft['geometry']['coordinates'])]
  assert len(coords) > 100
  assert all(geo.haversine_m(c[1], c[0], *mid) > 100 for c in coords)
  for ft in out['features']:
    p = ft['properties']
    assert 'route' not in p and 'dongle_id' not in p and 'note' not in p and p['keep'] == 'yes'
  assert 'vin' not in out['metadata']
  # the line across the zone is split, never drawn through it
  assert any(ft['geometry']['type'] == 'MultiLineString' for ft in out['features'])
  # GPX: no trkpt or wpt within the zone, segments split
  root = ET.parse(os.path.join(od, 'track.gpx')).getroot()
  pts = [e for e in root.iter() if e.tag.endswith(('trkpt', 'wpt'))]
  assert pts and all(geo.haversine_m(float(e.get('lat')), float(e.get('lon')), *mid) > 100 for e in pts)
  assert len([e for e in root.iter() if e.tag.endswith('trkseg')]) >= 2
  rec = json.load(open(os.path.join(od, redact.GEO_REDACTION)))
  assert rec['schema'] == redact.GEO_SCHEMA and rec['policy']['exclude_radii_m'] == [100.0]
  c = {f['input']: f['counts'] for f in rec['files']}
  assert c['in.geojson']['exclude_zone'] > 0 and c['in.geojson']['properties_stripped'] >= 3
  for p in all_files(od):
    data = open(p, 'rb').read().lower()
    for s in (SPEC.dongle_id, SPEC.vin.lower(), SPEC.route_id):
      assert s.lower().encode() not in data


def test_geo_trim_and_grid(tmp_path):
  spec = fx.DriveSpec(n_segments=1, seg_len_s=60.0)
  coords = [spec.position(spec.mono0_s + t) for t in range(60)]
  from openpilot.tools.osint.common import export
  fc = export.feature_collection([export.line_feature(coords[:30], {'a': 1}), export.line_feature(coords[30:], {'a': 2}),
                                  export.point_feature(*coords[0], {'name': 'start'}),
                                  export.polygon_feature([coords[1], coords[5], coords[3]], {'name': 'near start'}),
                                  export.polygon_feature([coords[25], coords[28], coords[27]], {'name': 'middle'})], {})
  gj = tmp_path / 't.geojson'
  gj.write_text(json.dumps(fc))
  od = str(tmp_path / 'o')
  assert redact.main(['geo', str(gj), '--out-dir', od, '--trim-m', '100', '--grid-m', '20']) == 0
  out = json.load(open(os.path.join(od, 't.geojson')))
  names = [f['properties'].get('name') for f in out['features']]
  assert 'start' not in names and 'near start' not in names and 'middle' in names
  pts = [c for ft in out['features'] for c in _all_coords(ft['geometry']['coordinates'])]
  for c in pts:
    assert geo.haversine_m(c[1], c[0], *coords[0]) >= 100 and geo.haversine_m(c[1], c[0], *coords[-1]) >= 100
    s = redact.snap(c[1], c[0], 20.0)
    assert geo.haversine_m(c[1], c[0], *s) < 0.05


def test_geo_csv(tmp_path):
  spec = fx.DriveSpec(n_segments=1, seg_len_s=60.0)
  rows = []
  for t in range(0, 60, 2):
    lat, lon = spec.position(spec.mono0_s + t)
    rows.append([t, f'{lat:.7f}', f'{lon:.7f}', 'SERIAL123456' if t == 30 else 'ok', '1HGCM82633A004352'])
  p = tmp_path / 'b.csv'
  with open(p, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['id', 'lat', 'lon', 'note', 'vin'])
    w.writerows(rows)
  mid = spec.position(spec.mono0_s + 30)
  od = str(tmp_path / 'o')
  assert redact.main(['geo', str(p), '--out-dir', od, '--exclude', f'{mid[0]},{mid[1]},60']) == 0
  with open(os.path.join(od, 'b.csv')) as f:
    out = list(csv.reader(f))
  assert out[0] == ['id', 'lat', 'lon', 'note']
  assert all(geo.haversine_m(float(r[1]), float(r[2]), *mid) > 60 for r in out[1:])
  assert 0 < len(out) - 1 < len(rows)
  # SERIAL123456 is not known without --identifiers-from, but its row is inside the zone and is dropped
  assert b'SERIAL123456' not in open(os.path.join(od, 'b.csv'), 'rb').read()


def test_geo_leak_scan_deletes_outputs(src, tmp_path, monkeypatch):
  monkeypatch.setattr(redact.GeoRules, 'tainted', lambda self, v: False)
  fc = {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'geometry': None, 'properties': {'x': SPEC.dongle_id}}]}
  p = tmp_path / 'l.geojson'
  p.write_text(json.dumps(fc))
  od = tmp_path / 'o'
  assert redact.main(['geo', str(p), '--out-dir', str(od), '--identifiers-from', src]) == 2
  assert not os.listdir(od)


# ---------------------------------------------------------------- regressions (adversarial review)

def _set_init(segs, seg: int | None = None, params: dict | None = None, git_remote: str | None = None) -> None:
  """Edit the initData event(s) of the given segment (all segments when seg is None) in place."""
  for n, evs in enumerate(segs):
    if seg is not None and n != seg:
      continue
    for e in evs:
      if e.which() != 'initData':
        continue
      i = e.initData
      if params:
        cur = {str(x.key): bytes(x.value) for x in i.params.entries}
        cur.update(params)
        pe = i.params.init('entries', len(cur))
        for k, (key, val) in enumerate(sorted(cur.items())):
          pe[k].key = key
          pe[k].value = val
      if git_remote is not None:
        i.gitRemote = git_remote


def _insert(evs, e) -> None:
  i = next(j for j, x in enumerate(evs) if x.logMonoTime > e.logMonoTime and x.which() != 'initData')
  evs.insert(i, e)


def test_truncated_rlog_does_not_hide_qlog_endpoint(tmp_path):
  # the last rlog is cut at 30 %; its complete qlog still holds GPS up to the real end of the drive
  spec = fx.DriveSpec(sensitive=True, n_segments=3, seg_len_s=30.0, speed_mps=10.0)
  s = fx.write_route(str(tmp_path / 'src'), spec, kinds=('rlog', 'qlog'))
  fx.truncate_file(os.path.join(s, f'{spec.route_id}--2', 'rlog.zst'), 0.3)
  out = str(tmp_path / 'out')
  assert run_logs(s, out) == 0
  end = spec.position(spec.end_mono_s)
  fixes = output_fixes(out)
  assert fixes and all(geo.haversine_m(f.lat, f.lon, *end) > 100.0 for f in fixes)


def test_deprecated_driver_and_audio_services_dropped(tmp_path):
  spec = fx.DriveSpec(sensitive=True, n_segments=1, seg_len_s=30.0)
  segs = fx.drive_events(spec)
  names = ('driverStateDEPRECATED', 'driverMonitoringStateDEPRECATED', 'audioFeedbackDEPRECATED', 'livestreamCabinEncodeData')
  for k, name in enumerate(names):
    e = log.Event.new_message()
    e.logMonoTime = round((spec.mono0_s + 10 + k) * 1e9)
    e.init(name)
    _insert(segs[0], e)
  s = fx.write_route(str(tmp_path / 'src'), spec, segs)
  assert all(service_counts(s)[n] == 1 for n in names)
  for level in ('public', 'internal'):
    out = str(tmp_path / level)
    assert run_logs(s, out, '--level', level) == 0
    after = service_counts(out)
    assert all(after[n] == 0 for n in names), level
    assert all(n in redaction(out)['policy']['drop_services'] for n in names)


def test_grid_snapping_never_publishes_inside_a_zone(src, tmp_path, orig_fixes):
  # a 300 m grid moves points by up to ~212 m: a point 150 m from the start must not snap to within 100 m of it
  out = str(tmp_path / 'grid300')
  assert run_logs(src, out, '--grid-m', '300') == 0
  protected = [(orig_fixes[0].lat, orig_fixes[0].lon), (orig_fixes[-1].lat, orig_fixes[-1].lon), (SPEC.lat0, SPEC.lon0)]
  for f in output_fixes(out):
    for lat, lon in protected:
      assert geo.haversine_m(f.lat, f.lon, lat, lon) > 100.0


def test_internal_level_strips_credentials_and_location_params(tmp_path):
  spec = fx.DriveSpec(sensitive=True, n_segments=2, seg_len_s=30.0)
  segs = fx.drive_events(spec)
  _set_init(segs, params={'ApiCache_NavDestinations': b'[{"label":"home","latitude":34.05,"longitude":-118.25}]',
                          'CarParamsCache': b'cached-car-params', 'NavPastDestinations': b'[]'},
            git_remote='https://octo-tester:ghp_SECRETTOKEN123@github.com/octo-tester/openpilot.git')
  # a later segment's initData carries an identifier the first segment does not have
  _set_init(segs, seg=1, params={'GithubUsername': b'second-user-xyz'})
  lm = log.Event.new_message()
  lm.logMonoTime = round((spec.mono0_s + 40) * 1e9)
  lm.logMessage = '{"msg": "uploading for second-user-xyz"}'
  _insert(segs[1], lm)
  s = fx.write_route(str(tmp_path / 'src'), spec, segs)
  out = str(tmp_path / 'out')
  assert run_logs(s, out, '--level', 'internal') == 0
  p = [x for x in log_files(out) if x.endswith('rlog.zst')][0]
  init = next(e.initData for e in read_log(p).events if e.which() == 'initData')
  params = {str(e.key) for e in init.params.entries}
  assert not params & {'ApiCache_NavDestinations', 'CarParamsCache', 'NavPastDestinations'}
  assert 'IsMetric' in params
  assert str(init.gitRemote) == 'github.com'   # the path names the GitHub user: only the host is kept
  for f in all_files(out):
    data = decompressed(f).lower()
    assert b'ghp_secrettoken123' not in data and b'second-user-xyz' not in data
  assert redaction(out)['dropped_residual_identifier'] == {'logMessage': 1}


def test_road_frame_images_cleared_without_keep_video(tmp_path):
  spec = fx.DriveSpec(sensitive=False, n_segments=1, seg_len_s=30.0)
  segs = fx.drive_events(spec)
  n = 0
  for e in segs[0]:
    if e.which() == 'narrowRoadCameraState':
      e.narrowRoadCameraState.image = b'\xff\xd8JPEGROADFRAME'
      n += 1
  assert n > 0
  s = fx.write_route(str(tmp_path / 'src'), spec, segs)
  out = str(tmp_path / 'out')
  assert redact.main(['logs', s, out, '--seed', 'a-long-enough-seed', '--trim-m', '50']) == 0
  imgs = [bytes(e.narrowRoadCameraState.image) for p in log_files(out) for e in read_log(p).events
          if e.which() == 'narrowRoadCameraState']
  assert imgs and all(x == b'' for x in imgs)
  assert redaction(out)['per_service']['narrowRoadCameraState']['modified'] == len(imgs)


def test_geo_bbox_and_gpx_bounds_removed(tmp_path):
  spec = fx.DriveSpec(n_segments=1, seg_len_s=60.0)
  coords = [spec.position(spec.mono0_s + t) for t in range(60)]
  lats, lons = [c[0] for c in coords], [c[1] for c in coords]
  bbox = [min(lons), min(lats), max(lons), max(lats)]
  fc = {'type': 'FeatureCollection', 'bbox': bbox,
        'features': [{'type': 'Feature', 'bbox': bbox, 'properties': {},
                      'geometry': {'type': 'LineString', 'coordinates': [[lo, la] for la, lo in coords]}}]}
  gj = tmp_path / 'b.geojson'
  gj.write_text(json.dumps(fc))
  pts = ''.join(f'<trkpt lat="{la:.7f}" lon="{lo:.7f}"/>' for la, lo in coords)
  bounds = f'<bounds minlat="{min(lats)}" minlon="{min(lons)}" maxlat="{max(lats)}" maxlon="{max(lons)}"/>'
  gpx = f'<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1"><metadata>{bounds}</metadata>' + \
        f'<trk><trkseg>{pts}</trkseg></trk></gpx>'
  gp = tmp_path / 'b.gpx'
  gp.write_text(gpx)
  od = str(tmp_path / 'o')
  assert redact.main(['geo', str(gj), str(gp), '--out-dir', od, '--trim-m', '100']) == 0
  out = json.load(open(os.path.join(od, 'b.geojson')))
  assert 'bbox' not in out and all('bbox' not in f for f in out['features'])
  assert b'bounds' not in open(os.path.join(od, 'b.gpx'), 'rb').read()


def test_geo_grid_snapping_never_lands_in_zone(tmp_path):
  spec = fx.DriveSpec(n_segments=1, seg_len_s=120.0)
  coords = [spec.position(spec.mono0_s + t) for t in range(120)]
  fc = {'type': 'FeatureCollection', 'features': [
    {'type': 'Feature', 'properties': {}, 'geometry': {'type': 'LineString', 'coordinates': [[lo, la] for la, lo in coords]}}]}
  gj = tmp_path / 'g.geojson'
  gj.write_text(json.dumps(fc))
  mid = coords[60]
  od = str(tmp_path / 'o')
  assert redact.main(['geo', str(gj), '--out-dir', od, '--exclude', f'{mid[0]},{mid[1]},100', '--grid-m', '200']) == 0
  out = json.load(open(os.path.join(od, 'g.geojson')))
  pts = [c for ft in out['features'] for c in _all_coords(ft['geometry']['coordinates'])]
  assert pts and all(geo.haversine_m(c[1], c[0], *mid) > 100 for c in pts)


def test_geo_csv_with_unpaired_position_column_is_refused(tmp_path):
  p = tmp_path / 'x.csv'
  p.write_text('t,lat,longitude_deg\n0,34.0,-118.0\n')
  assert redact.main(['geo', str(p), '--out-dir', str(tmp_path / 'o')]) == 64
  assert not os.path.exists(tmp_path / 'o' / 'x.csv')


def test_seed_must_not_be_empty(src, tmp_path, capsys):
  assert redact.main(['logs', src, str(tmp_path / 'o'), '--seed', '']) == 64
  assert not os.path.exists(tmp_path / 'o')
  capsys.readouterr()
  assert run_logs(src, str(tmp_path / 'o2'), seed='short') == 0
  assert 'shorter than' in capsys.readouterr().err


def test_verify_lineage_rejects_paths_outside_redacted_dir(src, out_s1, tmp_path, capsys):
  bad = str(tmp_path / 'esc')
  shutil.copytree(out_s1, bad)
  red = redaction(bad)
  red['outputs'][0]['relpath'] = os.path.join('..', '..', 'etc', 'passwd')
  ev.write_canonical(os.path.join(bad, redact.REDACTION), red)
  assert redact.main(['verify-lineage', src, bad, '--seed', 's1']) == 4
  assert 'outside the redacted folder' in capsys.readouterr().out


def test_last_gps_positions_rejects_non_finite():
  def init_with(raw: bytes):
    return redact.InitInfo('', '', '', '', '', '', False, '', '', 0, {'LastGPSPosition': raw}, {}, [], b'')
  nan = json.dumps({'latitude': float('nan'), 'longitude': 1.0}).encode()
  ok = json.dumps({'latitude': 34.5, 'longitude': -118.5}).encode()
  assert redact.last_gps_positions([init_with(nan)]) == []
  assert redact.last_gps_positions([init_with(ok), init_with(ok)]) == [(34.5, -118.5)]


def test_command_serial_tokens_ignore_plain_block_counts():
  init = redact.InitInfo('', '', '', '', '', '', False, '', '', 0, {}, {
    'df -h': b'/dev/sda1 25671908 1234567 Avail', 'lsblk -o NAME,SERIAL': b'mmcblk0 SN98765432 nvme0 123456789012'}, [], b'')
  toks = {b for c, b in redact.build_needles(init, None, None).text if c == 'command_serial'}
  assert toks == {b'sn98765432', b'123456789012'}


def test_strip_userinfo():
  assert redact.strip_userinfo('https://u:tok@github.com:8443/a/b.git') == 'https://github.com:8443/a/b.git'
  assert redact.strip_userinfo('https://github.com/a/b.git') == 'https://github.com/a/b.git'
  assert redact.strip_userinfo('git@github.com:a/b.git') == 'git@github.com:a/b.git'
  assert redact.git_host('https://u:tok@github.com/a/b.git') == 'github.com'


def test_route_without_gps_and_with_empty_log(tmp_path):
  spec = fx.DriveSpec(sensitive=True, n_segments=2, seg_len_s=20.0)
  segs = [[e for e in evs if e.which() not in ('gpsLocationExternal', 'gpsLocation')] for evs in fx.drive_events(spec)]
  s = fx.write_route(str(tmp_path / 'src'), spec, segs, kinds=('rlog', 'qlog'))
  open(os.path.join(s, f'{spec.route_id}--1', 'rlog.zst'), 'wb').close()
  out = str(tmp_path / 'out')
  assert run_logs(s, out) == 0
  red = redaction(out)
  assert any('no usable GPS' in w for w in red['warnings'])
  assert [(t['seg'], t['role'], t['events_parsed']) for t in red['truncated_inputs']] == [(1, 'rlog', 0)]
  assert red['gps_removed']['last_gps_position_found'] is True
