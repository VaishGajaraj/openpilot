import hashlib
import json
import os
import shutil

import pytest

from openpilot.tools.osint import evidence as E
from openpilot.tools.osint.common import evidence as ev
from openpilot.tools.osint.common import fixtures as fx
from openpilot.tools.osint.common import frames, segments
from openpilot.tools.osint.common.report import Status

HAVE_FFMPEG = shutil.which('ffmpeg') is not None and shutil.which('ffprobe') is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason='ffmpeg/ffprobe not installed')
DONGLE = '0123456789abcdef'
VIDEO_SIZE = (1344, 760)   # tici + os04c10 road camera, expected GOP 20
N_FRAMES = 100             # 5 s at 20 fps


def _spec(**kw):
  return fx.DriveSpec(**{'n_segments': 3, 'seg_len_s': 5, 'sensor': 'os04c10', **kw})


@pytest.fixture(autouse=True)
def short_segments(monkeypatch):
  # synthetic segments are 5 s long, real ones 60 s
  monkeypatch.setitem(E.THRESHOLDS, 'SEG_DURATION_MIN_S', 1.0)


@pytest.fixture(scope='module')
def hevc(tmp_path_factory):
  if not HAVE_FFMPEG:
    pytest.skip('ffmpeg/ffprobe not installed')
  p = str(tmp_path_factory.mktemp('video') / 'base.hevc')
  fx.make_hevc(p, N_FRAMES, gop=20, size=VIDEO_SIZE)
  return p, frames.index_hevc(p)


def build(root, hevc=None, mutate=None, kinds=('rlog',), spec=None, video_segs=None):
  """Write a synthetic route; with hevc, every segment gets fcamera.hevc and EncodeIdx aligned to it."""
  spec = spec or _spec()
  segs = fx.drive_events(spec)
  if hevc is not None:
    for s in range(spec.n_segments):
      fx.encode_entries_for_video(hevc[1], segs, s, spec=spec)
  if mutate:
    mutate(segs)
  fx.write_route(str(root), spec, segs, kinds=kinds)
  if hevc is not None:
    for s in (range(spec.n_segments) if video_segs is None else video_segs):
      shutil.copy(hevc[0], seg_dir(root, s, spec) + '/fcamera.hevc')
  return str(root)


def seg_dir(root, n, spec=None):
  return os.path.join(str(root), f'{(spec or _spec()).route_id}--{n}')


def run(root, **kw):
  route = segments.resolve_inputs([str(root)])
  return E.analyze(route, route.root, **kw)


def find(a, check_id, scope=None):
  return [c for c in a.report.checks if c.check_id == check_id and (scope is None or c.scope == scope)]


def status(a, check_id, scope=None):
  cs = find(a, check_id, scope)
  assert cs, f'no {check_id} {scope}'
  return max((c.status for c in cs), key=lambda s: E._RANK[s])


def seal(root, *extra):
  return E.main(['seal', str(root), '--case', 'CASE-1', '--operator', 'analyst A', *extra])


# ---------------------------------------------------------------- clean route

@needs_ffmpeg
class TestClean:
  def test_inventory_seal_verify(self, tmp_path, hevc, capsys):
    root = build(tmp_path / 'r', hevc)
    a = run(root)
    bad = [(c.check_id, c.scope, c.status, c.summary) for c in a.report.checks if c.status not in (Status.PASS, Status.SKIP, Status.INFO)]
    assert not bad
    ids = {c.check_id for c in a.report.checks}
    for cid in ('SEG_GAP', 'LOCK_PRESENT', 'LOG_TRUNCATED', 'START_SENTINEL', 'END_SENTINEL', 'MONO_ORDER', 'INITDATA_CONSISTENT',
                'CROSS_SEG_GAP', 'SEG_DURATION', 'SERVICE_GAPS', 'ENCODE_CONTINUITY', 'VIDEO_FRAME_COUNT', 'VIDEO_KEYFRAMES',
                'VIDEO_SIZES', 'VIDEO_RESOLUTION', 'QCAM_PTS', 'SUSPEND_DIVERGENCE', 'INVENTORY'):
      assert cid in ids
    assert status(a, 'VIDEO_SIZES') == Status.PASS and status(a, 'VIDEO_RESOLUTION') == Status.PASS
    inv = find(a, 'INVENTORY')[0]
    assert inv.evidence['km_usable_gps'] > 0.1 and inv.evidence['utc_span'][0].startswith('2026-05-28T')
    assert a.report.limitations == E.LIMITATIONS
    assert a.report.params['thresholds']['SEG_DURATION_MAX_S'] == 75.0

    out_json, out_md = str(tmp_path / 'inv.json'), str(tmp_path / 'inv.md')
    assert E.main(['inventory', root, '--json', out_json, '--md', out_md]) == 0
    d = json.load(open(out_json))
    assert d['tool'] == 'evidence' and d['counts']['FAIL'] == 0 and all(i['sha256'] for i in d['inputs'])
    assert 'SEG_GAP' in open(out_md).read()

    assert seal(root) == 0
    out = capsys.readouterr().out
    digest = ev.sha256_file(os.path.join(root, E.MANIFEST))
    assert digest in out and E.DIGEST_ADVICE in out
    assert open(os.path.join(root, E.MANIFEST_SHA)).read() == f'{digest}  MANIFEST.json\n'
    man = json.load(open(os.path.join(root, E.MANIFEST)))
    assert man['schema'] == 'osint-manifest/1' and man['case_id'] == 'CASE-1' and man['route_id'] == _spec().route_id
    assert [s['seg_num'] for s in man['segments']] == [0, 1, 2]
    s0 = man['segments'][0]
    assert s0['start_sentinel'] == 'startOfRoute' and s0['end_sentinel'] == 'endOfSegment'
    assert s0['events_parsed']['rlog'] > 0 and s0['events_parsed']['qlog'] is None
    assert [f['relpath'] for f in s0['files']] == sorted(f['relpath'] for f in s0['files'])
    fh = {f['role']: f for f in s0['files']}
    assert fh['fcamera']['sha256'] == ev.sha256_file(os.path.join(root, fh['fcamera']['relpath']))
    assert man['provenance']['git_remote_host_only'] == 'github.com' and man['provenance']['device_type'] == 'tici'
    assert man['integrity_summary']['SEG_GAP'] == 'PASS'
    ents = ev.Ledger(os.path.join(root, E.CUSTODY)).entries()
    assert len(ents) == 1 and ents[0]['action'] == 'seal' and ents[0]['inputs'] == []
    assert [o['path'] for o in ents[0]['outputs']] == [E.MANIFEST, E.REPORT]
    assert ents[0]['extra']['manifest_sha256'] == digest

    assert E.main(['verify', root]) == 0
    assert 'VERIFIED: files unchanged since sealing at ' + man['sealed_utc'] in capsys.readouterr().out

  def test_flip_byte_in_video(self, tmp_path, hevc, capsys):
    root = build(tmp_path / 'r', hevc)
    assert seal(root) == 0
    fx.flip_byte(os.path.join(seg_dir(root, 1), 'fcamera.hevc'), 500)
    capsys.readouterr()
    assert E.main(['verify', root]) == 2
    out = capsys.readouterr().out
    lines = [x for x in out.splitlines() if 'MODIFIED' in x]
    assert len(lines) == 1 and 'seg 1' in lines[0] and 'fcamera.hevc' in lines[0]

  def test_ledger_edit(self, tmp_path, hevc, capsys):
    root = build(tmp_path / 'r', hevc)
    assert seal(root) == 0
    out_file = tmp_path / 'r' / 'clip.mp4'
    out_file.write_bytes(b'clip')
    assert E.main(['log', root, '--operator', 'analyst B', '--action', 'export-clip', '--inputs',
                   os.path.join(seg_dir(root, 0), 'fcamera.hevc'), '--outputs', str(out_file), '--note', 'for report']) == 0
    assert E.main(['verify', root]) == 0
    led = os.path.join(root, E.CUSTODY)
    lines = open(led).read().splitlines()
    e1 = json.loads(lines[1])
    assert e1['outputs'][0]['path'] == 'clip.mp4' and e1['outputs'][0]['sha256'] == hashlib.sha256(b'clip').hexdigest()
    e1['operator'] = 'someone else'
    lines[1] = ev.canonical_json(e1).decode()
    open(led, 'w').write('\n'.join(lines) + '\n')
    capsys.readouterr()
    assert E.main(['verify', root]) == 2
    assert 'LEDGER BROKEN at seq 1' in capsys.readouterr().out

  def test_extra_and_missing_files(self, tmp_path, hevc, capsys):
    root = build(tmp_path / 'r', hevc)
    assert seal(root, '--no-video') == 0
    (tmp_path / 'r' / f'{_spec().route_id}--2' / 'planted.txt').write_text('x')
    os.remove(os.path.join(seg_dir(root, 0), 'rlog.zst'))
    capsys.readouterr()
    assert E.main(['verify', root]) == 2
    out = capsys.readouterr().out
    assert 'EXTRA: seg 2' in out and 'planted.txt' in out
    assert 'MISSING: seg 0' in out and 'rlog.zst' in out

  def test_manifest_swap_detected(self, tmp_path, hevc, capsys):
    root = build(tmp_path / 'r', hevc)
    assert seal(root, '--no-video') == 0
    mp = os.path.join(root, E.MANIFEST)
    man = json.load(open(mp))
    man['operator'] = 'forged'
    ev.write_canonical(mp, man)
    capsys.readouterr()
    assert E.main(['verify', root]) == 2
    out = capsys.readouterr().out
    assert 'MANIFEST CHANGED' in out and 'entry 0 manifest_sha256' in out

  def test_report_edit_detected(self, tmp_path, hevc, capsys):
    root = build(tmp_path / 'r', hevc)
    assert seal(root, '--no-video') == 0
    rp = os.path.join(root, E.REPORT)
    d = json.load(open(rp))
    d['checks'][0]['status'] = 'FAIL'
    json.dump(d, open(rp, 'w'))
    capsys.readouterr()
    assert E.main(['verify', root]) == 2
    assert f'MODIFIED: {E.REPORT}' in capsys.readouterr().out


# ---------------------------------------------------------------- structural faults

class TestStructure:
  def test_segment_gap(self, tmp_path):
    root = build(tmp_path / 'r')
    shutil.rmtree(seg_dir(root, 1))
    a = run(root, no_video=True)
    c = find(a, 'SEG_GAP')[0]
    assert c.status == Status.FAIL and c.evidence['missing'] == [1] and 'deleter' in c.caveat
    assert a.report.exit_code() == 2

  def test_route_starting_late_is_warn(self, tmp_path):
    root = build(tmp_path / 'r')
    shutil.rmtree(seg_dir(root, 0))
    a = run(root, no_video=True)
    assert status(a, 'SEG_GAP') == Status.WARN
    # seg 1 is not seg 0, so startOfSegment is right
    assert status(a, 'START_SENTINEL') == Status.PASS

  def test_lock(self, tmp_path):
    root = build(tmp_path / 'r')
    open(os.path.join(seg_dir(root, 2), 'rlog.lock'), 'w').close()
    a = run(root, no_video=True)
    assert status(a, 'LOCK_PRESENT', 'seg 2') == Status.WARN
    assert status(a, 'LOCK_PRESENT', 'seg 0') == Status.PASS
    assert E.main(['inventory', root, '--no-video']) == 1

  def test_truncated_log(self, tmp_path):
    root = build(tmp_path / 'r')
    fx.truncate_file(os.path.join(seg_dir(root, 0), 'rlog.zst'), 0.5)
    fx.truncate_file(os.path.join(seg_dir(root, 2), 'rlog.zst'), 0.5)
    a = run(root, no_video=True)
    c = find(a, 'LOG_TRUNCATED', 'seg 0 rlog')[0]
    assert c.status == Status.FAIL and c.evidence['decompress_complete'] is False and c.evidence['events_parsed'] > 0
    assert status(a, 'LOG_TRUNCATED', 'seg 2 rlog') == Status.WARN   # final segment: power loss
    assert status(a, 'LOG_TRUNCATED', 'seg 1 rlog') == Status.PASS
    assert status(a, 'END_SENTINEL', 'seg 0 rlog') == Status.FAIL
    assert status(a, 'END_SENTINEL', 'seg 2 rlog') == Status.WARN

  def test_missing_end_sentinel(self, tmp_path):
    def mut(segs):
      fx.drop_events(segs, 0, lambda e: e.which() == 'sentinel' and str(e.sentinel.type) == 'endOfSegment')
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    assert status(a, 'END_SENTINEL', 'seg 0 rlog') == Status.FAIL
    assert status(a, 'END_SENTINEL', 'seg 1 rlog') == Status.PASS

  def test_bad_start_sentinel_and_early_end_of_route(self, tmp_path):
    def mut(segs):
      for e in segs[1]:
        if e.which() == 'sentinel':
          e.sentinel.type = 'startOfRoute' if str(e.sentinel.type) == 'startOfSegment' else 'endOfRoute'
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    assert status(a, 'START_SENTINEL', 'seg 1 rlog') == Status.FAIL
    assert status(a, 'END_SENTINEL', 'seg 1 rlog') == Status.WARN

  def test_mono_order(self, tmp_path):
    def mut(segs):
      g = [e for e in segs[1] if e.which() == 'gpsLocationExternal']
      a, b = g[3], g[23]   # 10 Hz: 2 s apart
      a.logMonoTime, b.logMonoTime = b.logMonoTime, a.logMonoTime
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    c = find(a, 'MONO_ORDER', 'seg 1 rlog')[0]
    assert c.status == Status.FAIL and 'gpsLocationExternal' in c.evidence['service_backsteps']
    assert c.evidence['service_backsteps']['gpsLocationExternal']['max_back_s'] == pytest.approx(2.0, abs=0.01)
    assert status(a, 'MONO_ORDER', 'seg 0 rlog') == Status.PASS

  def test_mono_interleave_warn(self, tmp_path):
    def mut(segs):
      d = [e for e in segs[1] if e.which() == 'deviceState']
      d[3].logMonoTime = d[3].logMonoTime - 200_000_000   # logged 0.2 s late relative to its neighbours
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    assert status(a, 'MONO_ORDER', 'seg 1 rlog') == Status.WARN

  def test_initdata_changed(self, tmp_path):
    def mut(segs):
      assert segs[2][0].which() == 'initData'
      segs[2][0].initData.gitCommit = 'f00dbabe'
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    c = find(a, 'INITDATA_CONSISTENT')[0]
    assert c.status == Status.FAIL and 'git_commit' in c.summary and c.evidence['differs'] == {'seg 2 rlog': ['git_commit']}
    assert 'f00dbabe' not in json.dumps(a.report.to_dict())

  def test_cross_segment_gap_and_overlap(self, tmp_path):
    def mut(segs):
      for e in segs[2]:
        if e.which() != 'initData':
          e.logMonoTime = e.logMonoTime + 3_000_000_000
      for e in segs[1]:
        if e.which() != 'initData':
          e.logMonoTime = e.logMonoTime + 7_000_000_000
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    c = find(a, 'CROSS_SEG_GAP')[0]
    st = {(b['from_seg'], b['to_seg']): b['status'] for b in c.evidence['boundaries']}
    assert st == {(0, 1): 'WARN', (1, 2): 'FAIL'} and c.status == Status.FAIL

  def test_segment_duration_default_threshold(self, tmp_path, monkeypatch):
    monkeypatch.setitem(E.THRESHOLDS, 'SEG_DURATION_MIN_S', 30.0)
    a = run(build(tmp_path / 'r'), no_video=True)
    assert status(a, 'SEG_DURATION', 'seg 0') == Status.WARN
    assert status(a, 'SEG_DURATION', 'seg 2') == Status.INFO   # final segment may be short

  def test_service_gap(self, tmp_path):
    def mut(segs):
      t0 = (100 + 5 + 1.0) * 1e9
      fx.drop_events(segs, 1, lambda e: e.which() == 'gpsLocationExternal' and t0 <= e.logMonoTime < t0 + 2.5e9)
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    c = find(a, 'SERVICE_GAPS', 'seg 1')[0]
    assert c.status == Status.WARN and 'tunnels' in c.caveat
    g = c.evidence['services']['gpsLocationExternal']
    assert g['max_gap_s'] == pytest.approx(2.6, abs=0.05) and g['expected_hz'] == 10.0
    assert status(a, 'SERVICE_GAPS', 'seg 0') == Status.PASS

  def test_qlog_preferred(self, tmp_path):
    root = build(tmp_path / 'r', kinds=('rlog', 'qlog'))
    a = run(root, prefer='qlog', no_video=True)
    assert a.report.exit_code() == 0, [(c.check_id, c.scope, c.summary) for c in a.report.checks if c.status == Status.WARN]
    assert {c.scope for c in find(a, 'START_SENTINEL')} == {f'seg {n} {k}' for n in range(3) for k in ('rlog', 'qlog')}
    assert find(a, 'SERVICE_GAPS', 'seg 0')[0].evidence['log'] == 'qlog'
    assert len(find(a, 'CROSS_SEG_GAP')) == 2

  def test_suspend_divergence(self, tmp_path):
    def mut(segs):
      for n in (1, 2):
        for e in segs[n]:
          if e.which() == 'narrowRoadEncodeIdx':
            e.logMonoTime = e.logMonoTime + 5_000_000_000   # BOOTTIME jumped ahead of MONOTONIC
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    c = find(a, 'SUSPEND_DIVERGENCE')[0]
    assert c.status == Status.WARN and c.evidence['steps'][0]['step_s'] == pytest.approx(-5.0, abs=0.1)

  def test_no_logs_and_no_gps(self, tmp_path):
    root = build(tmp_path / 'r', spec=_spec(gps_hz=0.0001, n_segments=1))
    a = run(root, no_video=True)
    assert status(a, 'SUSPEND_DIVERGENCE') == Status.SKIP
    assert 'no GNSS time' in find(a, 'INVENTORY')[0].summary


# ---------------------------------------------------------------- encode / video

class TestEncodeVideo:
  def test_camera_drop_is_warn(self, tmp_path):
    def mut(segs):
      # the camera skipped 5 frames: frameId jumps, encoder counters stay continuous
      enc = [e for e in segs[1] if e.which() == 'narrowRoadEncodeIdx']
      f0 = enc[0].narrowRoadEncodeIdx.frameId
      for e in enc:
        if e.narrowRoadEncodeIdx.segmentId >= 40:
          e.narrowRoadEncodeIdx.frameId = e.narrowRoadEncodeIdx.frameId + 5
      fx.drop_events(segs, 1, lambda e: e.which() == 'narrowRoadCameraState' and f0 + 40 <= e.narrowRoadCameraState.frameId < f0 + 45)
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    c = find(a, 'ENCODE_CONTINUITY', 'seg 1 fcamera')[0]
    assert c.status == Status.WARN and c.evidence['frame_id_missing'] == 5

  @needs_ffmpeg
  def test_removed_encode_rows(self, tmp_path, hevc):
    def mut(segs):
      fx.drop_events(segs, 1, lambda e: e.which() == 'narrowRoadEncodeIdx' and 40 <= e.narrowRoadEncodeIdx.segmentId < 50)
    a = run(build(tmp_path / 'r', hevc, mutate=mut))
    c = find(a, 'ENCODE_CONTINUITY', 'seg 1 fcamera')[0]
    assert c.status == Status.FAIL and c.evidence['segment_id_gaps'] == [[40, 49]] and c.evidence['encode_id_gaps']
    assert len(c.evidence['missing_frames_seen_by_camera']) == 1
    fc = find(a, 'VIDEO_FRAME_COUNT', 'seg 1 fcamera')[0]
    assert fc.status == Status.FAIL and fc.evidence['n_frames'] == 100 and fc.evidence['encode_rows'] == 90
    assert status(a, 'VIDEO_FRAME_COUNT', 'seg 0 fcamera') == Status.PASS

  @needs_ffmpeg
  def test_reencoded_video(self, tmp_path, hevc):
    root = build(tmp_path / 'r', hevc)
    fx.make_hevc(os.path.join(seg_dir(root, 1), 'fcamera.hevc'), N_FRAMES, gop=10, size=VIDEO_SIZE)
    a = run(root)
    k = find(a, 'VIDEO_KEYFRAMES', 'seg 1 fcamera')[0]
    assert k.status == Status.FAIL and k.evidence['only_in_file'] == [10, 30, 50, 70, 90]
    s = find(a, 'VIDEO_SIZES', 'seg 1 fcamera')[0]
    assert s.status == Status.FAIL and s.evidence['match_ratio'] < 0.5
    assert status(a, 'VIDEO_SIZES', 'seg 0 fcamera') == Status.PASS

  @needs_ffmpeg
  def test_gop_and_resolution_mismatch_warn(self, tmp_path):
    p = str(tmp_path / 'small.hevc')
    fx.make_hevc(p, N_FRAMES, gop=25, size=(320, 240))
    root = build(tmp_path / 'r', (p, frames.index_hevc(p)), spec=_spec(n_segments=1))
    a = run(root)
    assert status(a, 'VIDEO_KEYFRAMES') == Status.WARN
    r = find(a, 'VIDEO_RESOLUTION')[0]
    assert r.status == Status.WARN and r.evidence['expected'] == [1344, 760]

  @needs_ffmpeg
  def test_resolution_skip_for_unknown_sensor(self, tmp_path, hevc):
    a = run(build(tmp_path / 'r', hevc, spec=_spec(n_segments=1, sensor='unknown', device_type='pc')))
    assert status(a, 'VIDEO_RESOLUTION') == Status.SKIP

  @needs_ffmpeg
  @pytest.mark.parametrize('shift_ns, want', [(0, Status.PASS), (5_000_000, Status.FAIL)])
  def test_qcamera_pts(self, tmp_path, shift_ns, want):
    spec = _spec(n_segments=1)
    ts = str(tmp_path / 'q.ts')
    fx.make_ts(ts, N_FRAMES)
    tsi = frames.index_ts(ts)

    def mut(segs):
      fx.encode_entries_for_video(tsi, segs, 0, 'qNarrowRoadEncodeIdx', spec)
      q = [e for e in segs[0] if e.which() == 'qNarrowRoadEncodeIdx']
      q[37].qNarrowRoadEncodeIdx.timestampEof = q[37].qNarrowRoadEncodeIdx.timestampEof + shift_ns
    root = build(tmp_path / 'r', mutate=mut, spec=spec)
    shutil.copy(ts, os.path.join(seg_dir(root, 0, spec), 'qcamera.ts'))
    a = run(root)
    c = find(a, 'QCAM_PTS', 'seg 0 qcamera')[0]
    assert c.status == want
    if want == Status.FAIL:
      assert c.evidence['worst_index'] == 37 and c.evidence['max_err_us'] == pytest.approx(5000, abs=20)
    assert status(a, 'VIDEO_KEYFRAMES', 'seg 0 qcamera') == Status.PASS
    assert status(a, 'VIDEO_RESOLUTION', 'seg 0 qcamera') == Status.PASS
    assert status(a, 'VIDEO_FRAME_COUNT', 'seg 0 qcamera') == Status.PASS

  def test_no_video_skips(self, tmp_path):
    a = run(build(tmp_path / 'r'), no_video=True, do_hash=False)
    for cid in E.VIDEO_CHECKS:
      assert status(a, cid) == Status.SKIP
    assert all(i['sha256'] is None for i in a.report.inputs)


# ---------------------------------------------------------------- seal / privacy / CLI

class TestSealCli:
  def test_identifiers(self, tmp_path):
    root = build(tmp_path / 'r')
    assert seal(root, '--no-video') == 0
    data = open(os.path.join(root, E.MANIFEST)).read()
    assert DONGLE not in data and 'SERIAL123456' not in data
    assert DONGLE not in open(os.path.join(root, E.REPORT)).read()
    man = json.loads(data)
    salt = open(os.path.join(root, E.SALT), 'rb').read()
    assert man['dongle_id_hash'] == ev.salted_hash(DONGLE, salt)
    assert os.stat(os.path.join(root, E.SALT)).st_mode & 0o777 == 0o600
    assert E.main(['verify', root]) == 0   # the salt and own outputs are not "extra" files

    root2 = build(tmp_path / 'r2')
    out = str(tmp_path / 'case')
    assert seal(root2, '--no-video', '--include-identifiers', '--out', out) == 0
    man2 = json.load(open(os.path.join(out, E.MANIFEST)))
    assert man2['dongle_id'] == DONGLE and 'dongle_id_hash' not in man2
    assert not os.path.exists(os.path.join(out, E.SALT))
    assert man2['segments'][0]['dir'] == os.path.join('..', 'r2', f'{_spec().route_id}--0')
    assert E.main(['verify', out]) == 0

  def test_seal_twice(self, tmp_path, capsys):
    root = build(tmp_path / 'r')
    assert seal(root, '--no-video') == 0
    assert seal(root, '--no-video') == 64
    assert 'already exists' in capsys.readouterr().err

  def test_deterministic(self, tmp_path):
    salt = str(tmp_path / 'salt')
    mans = []
    for i, (case, op) in enumerate((('A', 'one'), ('B', 'two'))):
      root = build(tmp_path / f'copy{i}')
      assert E.main(['seal', root, '--case', case, '--operator', op, '--salt-file', salt, '--no-video']) == 0
      m = json.load(open(os.path.join(root, E.MANIFEST)))
      for k in ('sealed_utc', 'operator', 'case_id'):
        m.pop(k)
      mans.append(m)
    assert mans[0] == mans[1]

  def test_sha256sum_compatible(self, tmp_path):
    root = build(tmp_path / 'r')
    assert seal(root, '--no-video') == 0
    digest = hashlib.sha256(open(os.path.join(root, E.MANIFEST), 'rb').read()).hexdigest()
    assert open(os.path.join(root, E.MANIFEST_SHA)).read().split()[0] == digest

  def test_seal_failing_route_still_seals(self, tmp_path):
    root = build(tmp_path / 'r')
    shutil.rmtree(seg_dir(root, 1))
    assert seal(root, '--no-video') == 2
    man = json.load(open(os.path.join(root, E.MANIFEST)))
    assert man['missing_segments'] == [1] and man['integrity_summary']['SEG_GAP'] == 'FAIL'
    assert E.main(['verify', root]) == 0

  def test_connect_layout(self, tmp_path):
    spec = _spec(n_segments=2)
    src = build(tmp_path / 'src', spec=spec)
    dst = tmp_path / 'connect'
    for n in range(2):
      shutil.copytree(seg_dir(src, n, spec), dst / f'{DONGLE}|{spec.route_id}--{n}')
    a = run(dst, no_video=True)
    assert a.report.exit_code() == 0

  def test_usage_errors(self, tmp_path, capsys):
    root = build(tmp_path / 'r')
    assert E.main([]) == 64
    assert E.main(['inventory']) == 64
    assert E.main(['seal', root, '--operator', 'x']) == 64          # --case missing
    assert E.main(['inventory', str(tmp_path / 'nope')]) == 64
    assert E.main(['inventory', str(tmp_path / 'r'), '--route', 'ffffffff--0000000000']) == 64
    assert E.main(['log', root, '--operator', 'x', '--action', 'y']) == 64   # not sealed
    assert E.main(['verify', str(tmp_path / 'nope')]) == 64
    os.makedirs(tmp_path / 'empty')
    assert E.main(['verify', str(tmp_path / 'empty')]) == 2

  def test_several_routes_need_route_flag(self, tmp_path):
    root = tmp_path / 'multi'
    build(root, spec=_spec(n_segments=1))
    build(root, spec=_spec(n_segments=1, route_id='0000002b--abcdef1234'))
    assert E.main(['inventory', str(root), '--no-video']) == 64
    assert E.main(['inventory', str(root), '--no-video', '--route', '0000002b--abcdef1234']) == 0


# ---------------------------------------------------------------- regressions (adversarial review)

class TestReviewRegressions:
  def test_empty_log_is_not_complete(self, tmp_path):
    root = build(tmp_path / 'r')
    open(os.path.join(seg_dir(root, 0), 'rlog.zst'), 'wb').close()
    a = run(root, no_video=True)
    c = find(a, 'LOG_TRUNCATED', 'seg 0 rlog')[0]
    assert c.status == Status.FAIL and 'empty' in c.summary

  def test_segment_without_any_log(self, tmp_path):
    root = build(tmp_path / 'r')
    d = seg_dir(root, 1)
    os.remove(os.path.join(d, 'rlog.zst'))
    open(os.path.join(d, 'fcamera.hevc'), 'wb').write(b'\x00\x00\x00\x01')
    a = run(root, no_video=True)
    c = find(a, 'LOG_TRUNCATED', 'seg 1')
    assert c and c[0].status == Status.FAIL and 'no rlog or qlog' in c[0].summary

  @pytest.mark.parametrize('lag_s, want', [(0.15, Status.PASS), (2.0, Status.WARN)])
  def test_encode_idx_queued_at_rotation(self, tmp_path, lag_s, want):
    # loggerd re-emits EncodeIdx with encoderd's logMonoTime and queues them across rotation:
    # they trail other services at a segment start without being out of order themselves
    def mut(segs):
      enc = [e for e in segs[1] if e.which() == 'narrowRoadEncodeIdx']
      for e in enc[:3]:
        e.logMonoTime = e.logMonoTime - int(lag_s * 1e9)
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    c = find(a, 'MONO_ORDER', 'seg 1 rlog')[0]
    assert c.status == want, c.summary
    assert c.evidence['encode_idx_max_lag_s'] == pytest.approx(lag_s, abs=0.06)
    assert c.evidence['cross_service_back_warn'] == 0

  def test_encode_idx_out_of_order_still_fails(self, tmp_path):
    def mut(segs):
      enc = [e for e in segs[1] if e.which() == 'narrowRoadEncodeIdx']
      enc[10].logMonoTime, enc[30].logMonoTime = enc[30].logMonoTime, enc[10].logMonoTime
    a = run(build(tmp_path / 'r', mutate=mut), no_video=True)
    c = find(a, 'MONO_ORDER', 'seg 1 rlog')[0]
    assert c.status == Status.FAIL and 'narrowRoadEncodeIdx' in c.evidence['service_backsteps']

  def test_route_start_keyframe_drop_is_warn(self, tmp_path):
    def drop(segs, n):
      fx.drop_events(segs, n, lambda e: e.which() == 'narrowRoadEncodeIdx' and e.narrowRoadEncodeIdx.segmentId < 20)

    a = run(build(tmp_path / 'a', mutate=lambda s: drop(s, 0)), no_video=True)
    c = find(a, 'ENCODE_CONTINUITY', 'seg 0 fcamera')[0]
    assert c.status == Status.WARN and c.evidence['route_start_skipped_segment_ids'] == [0, 19]
    # the same gap at the start of a later segment needs explanation
    a = run(build(tmp_path / 'b', mutate=lambda s: drop(s, 1)), no_video=True)
    assert status(a, 'ENCODE_CONTINUITY', 'seg 1 fcamera') == Status.FAIL

  def test_last_segment_continues(self, tmp_path):
    root = build(tmp_path / 'r')
    shutil.rmtree(seg_dir(root, 2))
    a = run(root, no_video=True)
    c = find(a, 'SEG_GAP')[0]
    assert c.status == Status.WARN and c.evidence['route_continues_after'] == 1
    assert status(a, 'SEG_DURATION', 'seg 1') == Status.PASS   # not treated as the final, possibly short, segment
    # interior gap plus a continued tail: still FAIL, and the summary says both
    root = build(tmp_path / 'r2', spec=_spec(n_segments=4))
    shutil.rmtree(seg_dir(root, 1))
    shutil.rmtree(seg_dir(root, 3))
    c = find(run(root, no_video=True), 'SEG_GAP')[0]
    assert c.status == Status.FAIL and 'later segments' in c.summary and 'preserved' in c.caveat

  def test_km_ignores_parked_jitter_and_outages(self, tmp_path):
    a = run(build(tmp_path / 'parked', spec=_spec(speed_mps=0.0, gps_noise_m=2.0)), no_video=True)
    inv = find(a, 'INVENTORY')[0].evidence
    assert inv['km_usable_gps'] == 0.0 and inv['km_steps_excluded']['parked'] > 100

    def mut(segs):
      fx.drop_events(segs, 1, lambda e: e.which() == 'gpsLocationExternal')
    exact = _spec(gps_noise_m=0.0)
    a = run(build(tmp_path / 'full', spec=exact), no_video=True)
    # 10 m/s, fixes every 0.1 s over 15 s: 149 steps of 1 m
    assert find(a, 'INVENTORY')[0].evidence['km_usable_gps'] == pytest.approx(0.149, abs=0.002)
    a = run(build(tmp_path / 'outage', mutate=mut, spec=exact), no_video=True)
    inv = find(a, 'INVENTORY')[0].evidence
    # seg 1 (5 s) has no fixes: the 5.1 s straight line across the outage is not counted
    assert inv['km_steps_excluded']['outage'] == 1
    assert inv['km_usable_gps'] == pytest.approx(0.098, abs=0.002)

  def test_qcam_pts_wrap(self, tmp_path, monkeypatch):
    spec = _spec(n_segments=1)
    n = N_FRAMES
    wrap_ticks = 1 << 33
    base = wrap_ticks - round(2.5 * 90000)   # pts wraps 2.5 s into the segment
    # rows: timestampEof = t0 + k/20 s + 10 ms
    pts = [round(((base + round(k * 0.05 * 90000)) % wrap_ticks) / 90000 * 1e6) for k in range(n)]
    vidx = frames.VideoIndex('qcamera.ts', 'h264-ts', n, keyframes=list(range(0, n, 15)), frame_sizes=[1000] * n,
                             width=526, height=330, pts_us=pts)

    def mut(segs):
      fx.encode_entries_for_video(vidx, segs, 0, 'qNarrowRoadEncodeIdx', spec)
    root = build(tmp_path / 'r', mutate=mut, spec=spec)
    open(os.path.join(seg_dir(root, 0, spec), 'qcamera.ts'), 'wb').write(b'x')
    monkeypatch.setattr(E.frames, 'index_ts', lambda p: vidx)
    a = run(root)
    c = find(a, 'QCAM_PTS', 'seg 0 qcamera')[0]
    assert c.status == Status.PASS and c.evidence['max_err_us'] < 20

  def test_unknown_video_size_skips_resolution(self, tmp_path, monkeypatch):
    vidx = frames.VideoIndex('fcamera.hevc', 'hevc', N_FRAMES, keyframes=list(range(0, N_FRAMES, 20)), frame_sizes=[1000] * N_FRAMES)

    def mut(segs):
      fx.encode_entries_for_video(vidx, segs, 0, spec=_spec(n_segments=1))
    root = build(tmp_path / 'r', mutate=mut, spec=_spec(n_segments=1))
    open(os.path.join(seg_dir(root, 0), 'fcamera.hevc'), 'wb').write(b'x')
    monkeypatch.setattr(E.frames, 'index_hevc', lambda p: vidx)
    a = run(root)
    assert status(a, 'VIDEO_RESOLUTION', 'seg 0 fcamera') == Status.SKIP
    assert status(a, 'VIDEO_FRAME_COUNT', 'seg 0 fcamera') == Status.PASS

  def test_scrub_path(self, tmp_path):
    p = str(tmp_path / 'home' / 'someone' / 'qcamera.ts')
    assert E._scrub_path(f'{p}: Invalid data found', p) == 'qcamera.ts: Invalid data found'
    assert E._scrub_path(None, p) is None

  def test_report_time_and_ledger_outputs_bound(self, tmp_path, capsys):
    root = build(tmp_path / 'r')
    assert seal(root, '--no-video') == 0
    rp = os.path.join(root, E.REPORT)
    d = json.load(open(rp))
    d['generated_utc'] = '2001-01-01T00:00:00Z'
    with open(rp, 'w') as f:
      json.dump(d, f, indent=1, sort_keys=True)
      f.write('\n')
    capsys.readouterr()
    assert E.main(['verify', root]) == 2
    out = capsys.readouterr().out
    assert 'generated_utc' in out and f'entry 0 recorded {E.REPORT}' in out

  def test_malformed_manifest_does_not_crash(self, tmp_path, capsys):
    root = build(tmp_path / 'r')
    assert seal(root, '--no-video') == 0
    mp = os.path.join(root, E.MANIFEST)
    man = json.load(open(mp))
    man['segments'][0]['files'][0] = {'role': 'rlog'}
    man['segments'][1] = 'junk'
    ev.write_canonical(mp, man)
    capsys.readouterr()
    assert E.main(['verify', root]) == 2
    assert 'MANIFEST MALFORMED' in capsys.readouterr().out
    with open(mp, 'w') as f:
      f.write('[1, 2]\n')
    assert E.main(['verify', root]) == 2

  def test_unreadable_ledger(self, tmp_path, capsys):
    root = build(tmp_path / 'r')
    with open(os.path.join(root, E.CUSTODY), 'w') as f:
      f.write('not json\n')
    assert seal(root, '--no-video') == 64
    os.remove(os.path.join(root, E.CUSTODY))
    assert seal(root, '--no-video') == 0
    with open(os.path.join(root, E.CUSTODY), 'a') as f:
      f.write('{broken\n')
    assert E.main(['log', root, '--operator', 'x', '--action', 'y']) == 64
    assert 'cannot be read' in capsys.readouterr().err

  def test_inventory_never_writes_into_evidence(self, tmp_path):
    root = build(tmp_path / 'r')
    assert E.main(['inventory', root, '--no-video', '--json', os.path.join(seg_dir(root, 0), 'inv.json')]) == 64
    assert E.main(['inventory', root, '--no-video', '--md', str(tmp_path / 'nope' / 'inv.md')]) == 64
    assert not os.path.exists(os.path.join(seg_dir(root, 0), 'inv.json'))
    assert E.main(['inventory', root, '--no-video', '--json', str(tmp_path / 'inv.json')]) == 0

  def test_verify_says_sealing_time_is_self_asserted(self, tmp_path, capsys):
    root = build(tmp_path / 'r')
    assert seal(root, '--no-video') == 0
    capsys.readouterr()
    assert E.main(['verify', root]) == 0
    assert 'self-asserted' in capsys.readouterr().out
