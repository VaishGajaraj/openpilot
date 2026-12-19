"""evidence.py on real recordings only (see common/realdata.py and conftest.py). Nothing here is generated.

- comma2k19: an unedited 2018 segment (rlog.bz2 + fcamera.hevc). Every structural check must hold on it, and every
  tamper test starts from a copy of it, changed the way a forger would (truncate, flip, delete, rename, reorder,
  drop or move real events, cut real video).
- CI drives A and B: real 2021 GPS/carState, assembled from openpilot process-replay outputs. They are NOT raw
  device logs, so they are used for the GPS/time inventory and to show that such an assembled log is not accepted
  as loggerd output; never to expect a structural PASS.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from openpilot.tools.osint import evidence as E
from openpilot.tools.osint.common import frames, logio, realdata, segments
from openpilot.tools.osint.common.report import Status

C2K19_SEG = f'{realdata.C2K19_ROUTE}--{realdata.C2K19_SEGMENT}'
C2K19_DONGLE = realdata.C2K19_ROUTE.split('|')[0]
N_FRAMES = 1200       # fcamera.hevc of the comma2k19 segment: 60 s at 20 fps
N_EVENTS = 75966      # events in its rlog
HAVE_FFMPEG = shutil.which('ffprobe') is not None or os.path.exists('/usr/bin/ffprobe')


# ---------------------------------------------------------------- helpers

def seg_dir(root, n: int = realdata.C2K19_SEGMENT) -> str:
  return os.path.join(str(root), f'{realdata.C2K19_ROUTE}--{n}')


def run(root, **kw) -> E.Analysis:
  route = segments.resolve_inputs([str(root)])
  return E.analyze(route, route.root, **kw)


def find(a, check_id, scope=None):
  return [c for c in a.report.checks if c.check_id == check_id and (scope is None or c.scope == scope)]


def one(a, check_id, scope=None):
  cs = find(a, check_id, scope)
  assert len(cs) == 1, f'{check_id} {scope}: {[(c.scope, c.status) for c in cs]}'
  return cs[0]


def worst(a, check_id):
  cs = find(a, check_id)
  assert cs, check_id
  return max((c.status for c in cs), key=lambda s: E._RANK[s])


def c2k19_events(real_files) -> list:
  """Mutable copies of every real event of the comma2k19 rlog."""
  return realdata.load_events(real_files('c2k19/rlog'))


def replace_log(root, events, n: int = realdata.C2K19_SEGMENT) -> None:
  """Swap the segment's rlog.bz2 for an (uncompressed) rlog holding these real, edited events."""
  os.remove(os.path.join(seg_dir(root, n), 'rlog.bz2'))
  realdata.write_events(os.path.join(seg_dir(root, n), 'rlog'), events)


def is_encode(e, etype=None) -> bool:
  return e.which() == 'narrowRoadEncodeIdx' and (etype is None or str(e.narrowRoadEncodeIdx.type) == etype)


def seal(root, *extra) -> int:
  return E.main(['seal', str(root), '--case', 'CASE-1', '--operator', 'analyst A', *extra])


# ---------------------------------------------------------------- the genuine 2018 segment

@pytest.fixture(scope='module')
def genuine(_c2k19_master):
  """Full analysis (hashes and video) of the unedited comma2k19 segment, shared by the read-only tests."""
  return run(_c2k19_master)


class TestGenuine2018:
  def test_no_false_alarms(self, genuine):
    # an unedited original: nothing may need explanation. The only WARN is true: segments 0-39 are not in the copy.
    st = {c.check_id: c.status for c in genuine.report.checks if c.status in (Status.FAIL, Status.WARN)}
    assert st == {'SEG_GAP': Status.WARN}
    assert one(genuine, 'SEG_GAP').summary == 'route starts at segment 40'
    assert genuine.report.exit_code() == 1

  def test_legacy_format_skips_sentinels_and_initdata(self, genuine):
    for cid in ('START_SENTINEL', 'END_SENTINEL'):
      c = one(genuine, cid, 'seg 40 rlog')
      assert c.status == Status.SKIP and c.summary == '2018 log format: no sentinels'
      assert 'sensorEventsDEPRECATED' in c.evidence['legacy_markers']
    c = one(genuine, 'INITDATA_CONSISTENT')
    assert c.status == Status.SKIP and c.summary.startswith('2018 log format')
    st = genuine.stats[0]
    assert st.legacy and st.n_sentinels == 0 and st.init is None and st.current_markers == []
    # 2018 EncodeIdx never carried keyframe flags, sizes or start-of-frame times: none of the 3754 rows has any
    assert st.encode_meta_rows == 0
    assert (st.first_which, st.second_which) == ('sensorEventsDEPRECATED', 'controlsState')

  def test_log_complete(self, genuine):
    c = one(genuine, 'LOG_TRUNCATED', 'seg 40 rlog')
    assert c.status == Status.PASS
    assert c.evidence['events_parsed'] == N_EVENTS and c.evidence['compression'] == 'bz2'

  def test_mono_order_per_encoder_type(self, genuine):
    # three encoders interleave in one EncodeIdx service; each is in order on its own, and every road and driver
    # event was written twice (1200 + 627 exact duplicates), the lossless clip encoder's once
    c = one(genuine, 'MONO_ORDER', 'seg 40 rlog')
    assert c.status == Status.PASS
    assert c.evidence['service_backsteps'] == {}
    assert c.evidence['encode_idx_exact_duplicates'] == {'narrowRoadEncodeIdx (fullHEVC)': 1200, 'narrowRoadEncodeIdx (frontDEPRECATED)': 627}
    # procLog is stamped before proclogd walks /proc: it trails other services by up to 0.10 s on this drive
    assert 0.05 < c.evidence['late_stamped_max_lag_s']['procLog'] < 0.2
    assert c.evidence['max_cross_service_back_s'] < E.THRESHOLDS['MONO_INTERLEAVE_TOL_S']

  def test_encode_continuity_per_encoder(self, genuine):
    road = one(genuine, 'ENCODE_CONTINUITY', 'seg 40 fcamera')
    drv = one(genuine, 'ENCODE_CONTINUITY', 'seg 40 dcamera')
    clip = one(genuine, 'ENCODE_CONTINUITY', 'seg 40 fcamera fullLosslessClipDEPRECATED')
    for c, rows, dups in ((road, N_FRAMES, 1200), (drv, 627, 627), (clip, 100, 0)):
      assert c.status == Status.PASS, c.summary
      assert c.evidence['rows'] == rows and c.evidence['exact_duplicates_dropped'] == dups
      assert c.evidence['segment_id_start'] == {40: 0}
    # every road frame the camera captured is in the encoder index
    assert road.evidence['camera_state'] == 'narrowRoadCameraState' and road.evidence['frame_id_missing'] == 0

  def test_segment_duration(self, genuine):
    c = one(genuine, 'SEG_DURATION', 'seg 40')
    assert c.status == Status.PASS and abs(c.evidence['duration_s'] - 60.0) < 0.5

  @pytest.mark.skipif(not HAVE_FFMPEG, reason='ffprobe not installed')
  def test_video(self, genuine):
    c = one(genuine, 'VIDEO_FRAME_COUNT', 'seg 40 fcamera')
    assert c.status == Status.PASS and c.evidence['n_frames'] == N_FRAMES == c.evidence['encode_rows']
    k = one(genuine, 'VIDEO_KEYFRAMES', 'seg 40 fcamera')
    # the EON encoder wrote an I picture every 15 frames; the log has no keyframe flags to compare them with
    assert k.status == Status.INFO and k.evidence['file_keyframes'] == 80 and k.evidence['keyframe_intervals'] == [15]
    assert k.evidence['random_access_points'] == 1
    assert one(genuine, 'VIDEO_SIZES', 'seg 40 fcamera').status == Status.SKIP
    r = one(genuine, 'VIDEO_RESOLUTION', 'seg 40 fcamera')
    assert r.status == Status.INFO and r.evidence['file'] == [1164, 874] and r.evidence['inferred_from_size'][0] == 'neo'

  def test_inventory_uses_ublox(self, genuine):
    inv = one(genuine, 'INVENTORY').evidence
    # the 10 Hz u-blox stream (fix flag never logged, judged by evidence) is chosen over the 1 Hz Android one
    assert inv['gps_service'] == 'gpsLocationExternal' and inv['gps_fix_basis'] == 'evidence'
    assert inv['gps_fixes_by_service'] == {'gpsLocationExternal': 579, 'gpsLocation': 30}
    assert inv['gps_usable'] == 579
    assert inv['timebase']['source'] == 'gnss-ublox' and inv['timebase']['uncertainty_s'] <= 0.25
    assert inv['utc_span'][0].startswith('2018-08-02T16:14:4') and inv['utc_span'][1].startswith('2018-08-02T16:15:4')
    assert inv['utc_span_basis'] == 'logs'
    assert inv['bytes_total'] == realdata.SOURCES['c2k19/rlog'].size + realdata.SOURCES['c2k19/fcamera'].size

  def test_distance_matches_wheel_speed(self, genuine, _c2k19_master):
    # GNSS distance against the car's own wheel-speed odometry (independent of GPS); wheel speed scale is
    # typically within 1-3 % of true speed, so 3 % bounds the difference
    km = one(genuine, 'INVENTORY').evidence['km_usable_gps']
    d = logio.load_drive(segments.resolve_inputs([str(_c2k19_master)]), services={'car'})
    t = np.array([c.mono for c in d.car]) / 1e9
    v = np.array([c.v_ego for c in d.car])
    car_km = float(np.sum(v[:-1] * np.diff(t))) / 1000
    assert 0.9 < km < 1.1
    assert abs(km - car_km) / car_km < 0.03

  def test_suspend_divergence_steady(self, genuine):
    c = one(genuine, 'SUSPEND_DIVERGENCE')
    # GPS fixes and road EncodeIdx interleave in the file; their offset never steps
    assert c.status == Status.PASS and abs(c.evidence['median_offset_s']) < 0.1 and c.evidence['pairs'] > 500
    assert c.evidence['steps'] == []

  def test_service_gaps(self, genuine):
    c = one(genuine, 'SERVICE_GAPS', 'seg 40')
    assert c.status == Status.PASS
    assert c.evidence['services']['narrowRoadEncodeIdx']['observed_hz'] == pytest.approx(20.0, abs=0.2)
    # 579 u-blox fixes in 60 s: a 10 Hz receiver that skipped some epochs, never for longer than the gap limit
    assert 9.5 < c.evidence['services']['gpsLocationExternal']['observed_hz'] <= 10.0
    assert c.evidence['services']['gpsLocationExternal']['max_gap_s'] < c.evidence['services']['gpsLocationExternal']['gap_limit_s']


# ---------------------------------------------------------------- assembled (non-device) logs

@pytest.fixture(scope='module')
def ci(_ci_masters):
  return {k: run(v, no_video=True) for k, v in _ci_masters.items()}


class TestAssembledLogs:
  """CI drives are process-replay outputs: no initData, no sentinels. They must never pass as loggerd output."""

  def test_not_loggerd_output(self, ci):
    for a in ci.values():
      c = one(a, 'START_SENTINEL', 'seg 0 rlog')
      assert c.status == Status.FAIL and 'not loggerd output' in c.caveat
      assert c.evidence['current_only_services']          # selfdriveState etc.: never the 2018 format
      assert one(a, 'INITDATA_CONSISTENT').status == Status.FAIL
      assert not a.stats[0].legacy
      assert a.report.exit_code() == 2

  def test_inventory_drive_a(self, ci, _ci_masters):
    inv = one(ci['A'], 'INVENTORY').evidence
    assert inv['gps_fix_basis'] == 'flag' and inv['gps_fixes'] == inv['gps_usable'] == 598
    assert inv['timebase']['source'] == 'gnss-ublox'
    assert inv['utc_span'][0].startswith('2021-01-05T01:26:2')
    d = logio.load_drive(segments.resolve_inputs([str(_ci_masters['A'])]), services={'car'})
    t = np.array([c.mono for c in d.car]) / 1e9
    v = np.array([c.v_ego for c in d.car])
    car_km = float(np.sum(v[:-1] * np.diff(t))) / 1000
    assert abs(inv['km_usable_gps'] - car_km) / car_km < 0.03   # wheel-speed scale, see the comma2k19 test

  def test_inventory_drive_b_without_fix(self, ci):
    # B starts with ~44 s without a fix: the receiver's own flag rejects 443 of 600 fixes
    inv = one(ci['B'], 'INVENTORY').evidence
    assert inv['gps_fixes'] == 600 and inv['gps_dropped']['no_fix'] == 443
    assert inv['gps_usable'] == 152 and inv['gps_fix_basis'] == 'flag'
    assert inv['utc_span'] is not None and inv['utc_span'][0].startswith('2021-01-02T')


def test_drive_without_gps(model_events, tmp_path):
  # the real model replay has no GPS: no GNSS time, nothing to compare the log clock with
  realdata.write_events(tmp_path / 'r' / '000001d4--2648a9a404--0' / 'rlog', model_events)
  a = run(tmp_path / 'r', no_video=True)
  assert one(a, 'SUSPEND_DIVERGENCE').status == Status.SKIP
  inv = one(a, 'INVENTORY')
  assert 'no GNSS time' in inv.summary and inv.evidence['gps_fixes'] == 0 and inv.evidence['gps_service'] is None
  # modelV2 is current-only: never excused as the 2018 format
  assert not a.stats[0].legacy and 'modelV2' in a.stats[0].current_markers


# ---------------------------------------------------------------- tampered copies of the real log

class TestLogTamper:
  def test_truncated_final_segment_is_warn(self, c2k19_route):
    realdata.truncate_file(os.path.join(seg_dir(c2k19_route), 'rlog.bz2'), 0.5)
    a = run(c2k19_route, do_hash=False, no_video=True)
    c = one(a, 'LOG_TRUNCATED', 'seg 40 rlog')
    # power loss truncates the last segment legitimately; bz2 compresses evenly, so about half the events remain
    assert c.status == Status.WARN and not c.evidence['decompress_complete']
    assert 0.3 * N_EVENTS < c.evidence['events_parsed'] < 0.7 * N_EVENTS
    assert one(a, 'SEG_DURATION', 'seg 40').status == Status.WARN

  def test_truncated_earlier_segment_is_fail(self, c2k19_route):
    shutil.copytree(seg_dir(c2k19_route), seg_dir(c2k19_route, 41))
    realdata.truncate_file(os.path.join(seg_dir(c2k19_route), 'rlog.bz2'), 0.5)
    a = run(c2k19_route, do_hash=False, no_video=True)
    assert one(a, 'LOG_TRUNCATED', 'seg 40 rlog').status == Status.FAIL
    assert one(a, 'LOG_TRUNCATED', 'seg 41 rlog').status == Status.PASS

  def test_flipped_byte(self, c2k19_route):
    p = os.path.join(seg_dir(c2k19_route), 'rlog.bz2')
    realdata.flip_byte(p, os.path.getsize(p) // 2)
    c = one(run(c2k19_route, do_hash=False, no_video=True), 'LOG_TRUNCATED', 'seg 40 rlog')
    assert c.status == Status.WARN and c.evidence['decompress_error'].startswith('bz2')
    assert c.evidence['events_parsed'] < N_EVENTS

  def test_empty_log(self, c2k19_route):
    open(os.path.join(seg_dir(c2k19_route), 'rlog.bz2'), 'wb').close()
    a = run(c2k19_route, do_hash=False, no_video=True)
    assert one(a, 'LOG_TRUNCATED', 'seg 40 rlog').summary == 'rlog.bz2 is empty (0 events)'
    # an empty file shows no 2018 format, so it is not excused from the sentinel and initData checks
    assert one(a, 'START_SENTINEL', 'seg 40 rlog').status == Status.FAIL

  def test_deleted_log(self, c2k19_route):
    os.remove(os.path.join(seg_dir(c2k19_route), 'rlog.bz2'))
    c = one(run(c2k19_route, do_hash=False, no_video=True), 'LOG_TRUNCATED')
    assert c.status == Status.FAIL and c.summary == 'no rlog or qlog files found'

  def test_deleted_log_in_one_segment(self, c2k19_route):
    shutil.copytree(seg_dir(c2k19_route), seg_dir(c2k19_route, 41))
    os.remove(os.path.join(seg_dir(c2k19_route), 'rlog.bz2'))
    a = run(c2k19_route, do_hash=False, no_video=True)
    c = one(a, 'LOG_TRUNCATED', 'seg 40')
    assert c.status == Status.FAIL and 'no rlog or qlog' in c.summary and c.evidence['files'] == ['fcamera']
    assert one(a, 'LOG_TRUNCATED', 'seg 41 rlog').status == Status.PASS

  def test_duplicated_segment_overlaps(self, c2k19_route):
    # the same real segment presented again as segment 41: both logs claim the same 60 s
    shutil.copytree(seg_dir(c2k19_route), seg_dir(c2k19_route, 41))
    a = run(c2k19_route, do_hash=False, no_video=True)
    c = one(a, 'CROSS_SEG_GAP')
    assert c.status == Status.FAIL and c.evidence['boundaries'][0]['gap_s'] == pytest.approx(-60.0, abs=0.5)
    assert one(a, 'SEG_GAP').status == Status.WARN   # starts at 40, 40-41 consecutive

  def test_missing_segment(self, c2k19_route):
    shutil.copytree(seg_dir(c2k19_route), seg_dir(c2k19_route, 42))
    a = run(c2k19_route, do_hash=False, no_video=True)
    c = one(a, 'SEG_GAP')
    assert c.status == Status.FAIL and c.evidence['missing'] == [41]

  def test_lock_file(self, c2k19_route):
    open(os.path.join(seg_dir(c2k19_route), 'rlog.lock'), 'wb').close()
    c = one(run(c2k19_route, do_hash=False, no_video=True), 'LOCK_PRESENT', 'seg 40')
    assert c.status == Status.WARN and c.evidence['locks'] == ['rlog.lock']

  def test_encode_event_moved_back(self, c2k19_route, real_files):
    # both logged copies of road frame 600 restamped 0.5 s earlier, as an editor shifting a frame would
    evs = c2k19_events(real_files)
    moved = [e for e in evs if is_encode(e, 'fullHEVC') and e.narrowRoadEncodeIdx.segmentId == 600]
    assert len(moved) == 2
    for e in moved:
      e.logMonoTime -= 500_000_000
    replace_log(c2k19_route, evs)
    c = one(run(c2k19_route, do_hash=False, no_video=True), 'MONO_ORDER', 'seg 40 rlog')
    assert c.status == Status.FAIL
    back = c.evidence['service_backsteps']
    assert list(back) == ['narrowRoadEncodeIdx (fullHEVC)'] and back['narrowRoadEncodeIdx (fullHEVC)']['count'] == 1
    assert back['narrowRoadEncodeIdx (fullHEVC)']['max_back_s'] == pytest.approx(0.45, abs=0.03)   # 0.5 s minus one frame

  def test_gps_events_reordered(self, c2k19_route, real_files):
    evs = c2k19_events(real_files)
    idx = [i for i, e in enumerate(evs) if e.which() == 'gpsLocationExternal']
    i, j = idx[100], idx[101]
    evs[i], evs[j] = evs[j], evs[i]
    replace_log(c2k19_route, evs)
    c = one(run(c2k19_route, do_hash=False, no_video=True), 'MONO_ORDER', 'seg 40 rlog')
    assert c.status == Status.FAIL and 'gpsLocationExternal' in c.evidence['service_backsteps']
    # u-blox fixes come at 10 Hz, so the swapped pair steps back by one period
    assert c.evidence['service_backsteps']['gpsLocationExternal']['max_back_s'] == pytest.approx(0.1, abs=0.02)

  @pytest.mark.skipif(not HAVE_FFMPEG, reason='ffprobe not installed')
  def test_encode_rows_removed(self, c2k19_route, real_files):
    # 50 road frames (2.5 s) deleted from the encoder index, as when a clip is cut out of a drive
    evs = realdata.drop_events(c2k19_events(real_files),
                               lambda e: is_encode(e, 'fullHEVC') and 500 <= e.narrowRoadEncodeIdx.segmentId < 550)
    replace_log(c2k19_route, evs)
    a = run(c2k19_route, do_hash=False)
    c = one(a, 'ENCODE_CONTINUITY', 'seg 40 fcamera')
    assert c.status == Status.FAIL
    assert c.evidence['frame_id_missing'] == 50 and c.evidence['encode_id_gaps'] == [[48491, 48540]]
    assert c.evidence['segment_id_gaps'] == [[500, 549]]
    assert sum(b - a_ + 1 for a_, b in c.evidence['missing_frames_seen_by_camera']) == 50
    v = one(a, 'VIDEO_FRAME_COUNT', 'seg 40 fcamera')
    assert v.status == Status.FAIL and (v.evidence['n_frames'], v.evidence['encode_rows']) == (N_FRAMES, N_FRAMES - 50)
    # the other encoders are untouched
    assert one(a, 'ENCODE_CONTINUITY', 'seg 40 dcamera').status == Status.PASS

  def test_start_cut_off(self, c2k19_route, real_files):
    # no sentinels in the 2018 format: a log whose first 35 s were cut is caught by its duration and by the encoder
    # segmentId, which starts at ~700 (35 s at 20 fps) instead of 0
    evs = c2k19_events(real_files)
    t0 = min(e.logMonoTime for e in evs)
    evs = realdata.drop_events(evs, lambda e: e.logMonoTime < t0 + 35_000_000_000)
    replace_log(c2k19_route, evs)
    a = run(c2k19_route, do_hash=False, no_video=True)
    d = one(a, 'SEG_DURATION', 'seg 40')
    assert d.status == Status.WARN and d.evidence['duration_s'] == pytest.approx(25.0, abs=0.5)
    c = one(a, 'ENCODE_CONTINUITY', 'seg 40 fcamera')
    assert c.status == Status.FAIL and 'segmentId gaps' in c.summary
    assert 690 <= c.evidence['segment_id_start'][40] <= 710   # EncodeIdx is logged 45-105 ms after the frame

  def test_stripping_2018_services_loses_the_exemption(self, c2k19_route, real_files):
    # a log without the 2018-only services is judged as a current log: no sentinels, no initData and doubled
    # EncodeIdx events all need explanation
    evs = realdata.drop_events(c2k19_events(real_files), lambda e: e.which() in logio.LEGACY_MARKERS or (
      is_encode(e) and str(e.narrowRoadEncodeIdx.type) in logio.LEGACY_ENCODE_TYPES))
    replace_log(c2k19_route, evs)
    a = run(c2k19_route, do_hash=False, no_video=not HAVE_FFMPEG)
    assert not a.stats[0].legacy
    assert one(a, 'START_SENTINEL', 'seg 40 rlog').status == Status.FAIL
    assert one(a, 'INITDATA_CONSISTENT').status == Status.FAIL
    c = one(a, 'ENCODE_CONTINUITY', 'seg 40 fcamera')
    assert c.status == Status.FAIL and '1200 exact duplicate events' in c.summary
    if HAVE_FFMPEG:
      # a current-format log must carry keyframe flags and frame sizes; zero metadata is not excused as 'unknown'
      for cid in ('VIDEO_KEYFRAMES', 'VIDEO_SIZES'):
        v = one(a, cid, 'seg 40 fcamera')
        assert v.status == Status.FAIL and v.evidence['log_format'] == 'current', (cid, v.summary)

  def test_current_encoder_metadata_loses_the_exemption(self, c2k19_route, real_files):
    # the real frame sizes of fcamera.hevc written into the real fullHEVC rows, as current loggerd logs them: a log
    # with that metadata is not a 2018 log, whatever deprecated services it also carries
    sizes = frames.index_hevc(str(real_files('c2k19/fcamera'))).frame_sizes
    evs = c2k19_events(real_files)
    n = 0
    for e in evs:
      if is_encode(e, 'fullHEVC'):
        e.narrowRoadEncodeIdx.len = int(sizes[e.narrowRoadEncodeIdx.segmentId])
        n += 1
    assert n == 2 * N_FRAMES
    replace_log(c2k19_route, evs)
    a = run(c2k19_route, do_hash=False, no_video=True)
    st = a.stats[0]
    assert st.legacy_markers and not st.current_markers and st.encode_meta_rows == n and not st.legacy
    assert one(a, 'START_SENTINEL', 'seg 40 rlog').status == Status.FAIL
    assert one(a, 'ENCODE_CONTINUITY', 'seg 40 fcamera').status == Status.FAIL

  def test_one_copy_of_a_doubled_row_removed(self, c2k19_route, real_files):
    # the 2018 logger doubled every fullHEVC row; a log where one row appears once was edited event by event
    evs = c2k19_events(real_files)
    i = next(i for i, e in enumerate(evs) if is_encode(e, 'fullHEVC') and e.narrowRoadEncodeIdx.segmentId == 600)
    del evs[i]
    replace_log(c2k19_route, evs)
    c = one(run(c2k19_route, do_hash=False, no_video=True), 'ENCODE_CONTINUITY', 'seg 40 fcamera')
    assert c.status == Status.WARN and c.evidence['exact_duplicates_dropped'] == N_FRAMES - 1
    assert c.evidence['rows'] == N_FRAMES and f'{N_FRAMES - 1} of {N_FRAMES} rows logged twice' in c.summary

  def test_event_logged_late_is_warn(self, c2k19_route, real_files):
    # one real deviceState (1 Hz in this log: 60 in 60 s) restamped 0.2 s earlier: still after the previous deviceState, so its own order holds,
    # but it now trails the services logged around it by 0.2 s, more than normal interleaving and less than the FAIL limit
    evs = c2k19_events(real_files)
    ds = [e for e in evs if e.which() == 'deviceState']
    assert len(ds) == 60
    gap = (ds[51].logMonoTime - ds[50].logMonoTime) / 1e9
    assert gap > 0.3
    ds[51].logMonoTime -= 200_000_000
    replace_log(c2k19_route, evs)
    c = one(run(c2k19_route, do_hash=False, no_video=True), 'MONO_ORDER', 'seg 40 rlog')
    assert c.status == Status.WARN and c.evidence['service_backsteps'] == {}
    assert c.evidence['cross_service_back_warn'] >= 1 and c.evidence['max_cross_service_back_s'] == pytest.approx(0.2, abs=0.02)

  def test_splice_with_current_log_loses_the_exemption(self, c2k19_route, real_files):
    # real 2021 selfdriveState events (drive A) restamped into the 2018 log: a mix of formats is not the 2018 format
    evs = c2k19_events(real_files)
    t0 = min(e.logMonoTime for e in evs)
    sd = [e for e in realdata.ci_events('A', ['selfdrived']) if e.which() == 'selfdriveState'][:100]
    s0 = sd[0].logMonoTime
    for e in sd:
      e.logMonoTime = e.logMonoTime - s0 + t0 + 1_000_000_000
    evs = sorted(evs + sd, key=lambda e: e.logMonoTime)
    replace_log(c2k19_route, evs)
    a = run(c2k19_route, do_hash=False, no_video=True)
    c = one(a, 'START_SENTINEL', 'seg 40 rlog')
    assert c.status == Status.FAIL and c.evidence['current_only_services'] == ['selfdriveState']


# ---------------------------------------------------------------- tampered copies of the real video

@pytest.mark.skipif(not HAVE_FFMPEG, reason='ffprobe not installed')
class TestVideoTamper:
  def test_truncated_video(self, c2k19_route):
    realdata.truncate_file(os.path.join(seg_dir(c2k19_route), 'fcamera.hevc'), 0.5)
    c = one(run(c2k19_route, do_hash=False), 'VIDEO_FRAME_COUNT', 'seg 40 fcamera')
    # every GOP is 15 frames with one I picture, so bytes are spread evenly: about half the frames remain
    assert c.status == Status.FAIL and 0.4 * N_FRAMES < c.evidence['n_frames'] < 0.6 * N_FRAMES
    assert 'Power loss' in c.caveat

  def test_frames_cut_from_bitstream(self, c2k19_route, real_files):
    # access units 20-29 removed from the real HEVC bitstream without re-encoding: the next I picture moves from
    # frame 30 to 20, breaking the encoder's fixed 15-frame interval
    p = os.path.join(seg_dir(c2k19_route), 'fcamera.hevc')
    vidx = frames.index_hevc(str(real_files('c2k19/fcamera')))
    off = np.concatenate([[0], np.cumsum(vidx.frame_sizes)])
    dat = open(p, 'rb').read()
    open(p, 'wb').write(dat[:off[20]] + dat[off[30]:])
    a = run(c2k19_route, do_hash=False, no_video=False)
    c = one(a, 'VIDEO_FRAME_COUNT', 'seg 40 fcamera')
    assert c.status == Status.FAIL and c.evidence['n_frames'] == N_FRAMES - 10
    k = one(a, 'VIDEO_KEYFRAMES', 'seg 40 fcamera')
    assert k.status == Status.WARN and k.evidence['keyframe_intervals'] == [5, 15]

  def test_reencoded_video(self, c2k19_route, real_files):
    # the real video decoded and re-encoded with libx265 at a 30-frame keyframe interval: every frame is still there,
    # so the frame count passes, but the EON encoder's fixed 15-frame interval is gone
    p = os.path.join(seg_dir(c2k19_route), 'fcamera.hevc')
    r = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'hevc', '-i', str(real_files('c2k19/fcamera')),
                        '-c:v', 'libx265', '-preset', 'ultrafast', '-x265-params', 'keyint=30:min-keyint=30:scenecut=0:log-level=error',
                        '-f', 'hevc', p], capture_output=True, text=True, check=False)
    if r.returncode != 0:
      pytest.skip(f'ffmpeg has no libx265: {r.stderr[-200:]}')
    a = run(c2k19_route, do_hash=False)
    assert one(a, 'VIDEO_FRAME_COUNT', 'seg 40 fcamera').status == Status.PASS
    k = one(a, 'VIDEO_KEYFRAMES', 'seg 40 fcamera')
    # x265 places the keyframes 29-30 frames apart (its own GOP accounting); never at the EON's 15
    assert k.status == Status.WARN and 15 not in k.evidence['keyframe_intervals'] and max(k.evidence['keyframe_intervals']) == 30
    assert abs(k.evidence['file_keyframes'] - N_FRAMES // 30) <= 1

  def test_no_video_flag(self, c2k19_route):
    a = run(c2k19_route, do_hash=False, no_video=True)
    for cid in E.VIDEO_CHECKS:
      assert one(a, cid).status == Status.SKIP and one(a, cid).summary == '--no-video given'


# ---------------------------------------------------------------- seal, verify, custody on the real files

@pytest.fixture(scope='module')
def salt_file(tmp_path_factory):
  return str(tmp_path_factory.mktemp('salt') / 'salt')


@pytest.fixture(scope='module')
def sealed_master(_c2k19_master, tmp_path_factory, salt_file):
  d = tmp_path_factory.mktemp('sealed') / 'case'
  shutil.copytree(_c2k19_master, d)
  assert seal(d, '--salt-file', salt_file) == 1   # exit 1: the true SEG_GAP WARN
  return d


@pytest.fixture
def sealed(sealed_master, tmp_path):
  d = tmp_path / 'case'
  shutil.copytree(sealed_master, d)
  return d


def verify(d, capsys):
  capsys.readouterr()
  rc = E.main(['verify', str(d)])
  return rc, capsys.readouterr().out


class TestSealVerify:
  def test_manifest(self, sealed):
    man = json.loads((sealed / E.MANIFEST).read_text())
    seg = man['segments'][0]
    assert man['schema'] == E.MANIFEST_SCHEMA and man['route_id'] == '2018-08-02--08-34-47'
    assert seg['seg_num'] == 40 and seg['events_parsed'] == {'rlog': N_EVENTS, 'qlog': None}
    got = {f['role']: (f['sha256'], f['bytes']) for f in seg['files']}
    # the manifest hashes must be the pinned SHA-256 of the real files
    for role, key in (('rlog', 'c2k19/rlog'), ('fcamera', 'c2k19/fcamera')):
      assert got[role] == (realdata.SOURCES[key].sha256, realdata.SOURCES[key].size)
    assert man['integrity_summary']['START_SENTINEL'] == 'SKIP' and 'FAIL' not in man['integrity_summary'].values()
    # no initData: the hashed dongle comes from the folder name, which the manifest must say
    assert man['dongle_id_source'] == 'folder name (not in the logs)'

  def test_failing_route_still_seals(self, c2k19_route, capsys):
    # a route with a missing segment is still sealed as received, its FAIL recorded in the manifest
    shutil.copytree(seg_dir(c2k19_route), seg_dir(c2k19_route, 42))
    assert seal(c2k19_route, '--no-video') == 2
    man = json.loads((c2k19_route / E.MANIFEST).read_text())
    assert man['missing_segments'] == [41] and man['integrity_summary']['SEG_GAP'] == 'FAIL'
    rc, out = verify(c2k19_route, capsys)
    assert rc == 0 and '4 files in 2 segments checked' in out

  def test_verify_clean(self, sealed, capsys):
    rc, out = verify(sealed, capsys)
    assert rc == 0 and 'VERIFIED' in out and '2 files in 1 segments checked' in out
    assert 'self-asserted' in out

  def test_sha256sum_compatible(self, sealed):
    if shutil.which('sha256sum') is None:
      pytest.skip('sha256sum not installed')
    r = subprocess.run(['sha256sum', '-c', E.MANIFEST_SHA], cwd=sealed, capture_output=True, text=True, check=False)
    assert r.returncode == 0 and 'OK' in r.stdout

  def test_flipped_video_byte(self, sealed, capsys):
    p = os.path.join(seg_dir(sealed), 'fcamera.hevc')
    realdata.flip_byte(p, 12_345_678)
    rc, out = verify(sealed, capsys)
    assert rc == 2 and 'MODIFIED: seg 40' in out and 'fcamera.hevc' in out

  def test_deleted_renamed_and_extra_files(self, sealed, capsys):
    d = seg_dir(sealed)
    os.rename(os.path.join(d, 'rlog.bz2'), os.path.join(d, 'rlog.bz2.orig'))
    rc, out = verify(sealed, capsys)
    assert rc == 2 and 'MISSING: seg 40' in out and 'EXTRA: seg 40' in out and 'rlog.bz2.orig' in out

  def test_renamed_segment_folder(self, sealed, capsys):
    os.rename(seg_dir(sealed), seg_dir(sealed, 41))
    rc, out = verify(sealed, capsys)
    assert rc == 2 and 'MISSING: seg 40 directory' in out

  def test_manifest_edit(self, sealed, capsys):
    p = sealed / E.MANIFEST
    p.write_text(p.read_text().replace('"operator":"analyst A"', '"operator":"analyst B"'))
    rc, out = verify(sealed, capsys)
    assert rc == 2 and 'MANIFEST CHANGED' in out and 'LEDGER: entry 0 manifest_sha256' in out

  def test_manifest_and_digest_swapped_together(self, sealed, capsys):
    # a forger who also rewrites MANIFEST.json.sha256 is still caught by the ledger's seal entry
    p = sealed / E.MANIFEST
    p.write_text(p.read_text().replace('"operator":"analyst A"', '"operator":"analyst B"'))
    from openpilot.tools.osint.common import evidence as ev
    (sealed / E.MANIFEST_SHA).write_text(f'{ev.sha256_file(str(p))}  {E.MANIFEST}\n')
    rc, out = verify(sealed, capsys)
    assert rc == 2 and 'MANIFEST CHANGED' not in out and 'LEDGER: entry 0' in out

  def test_report_edit(self, sealed, capsys):
    p = sealed / E.REPORT
    r = json.loads(p.read_text())
    r['checks'][0]['status'] = 'PASS'
    p.write_text(json.dumps(r))
    rc, out = verify(sealed, capsys)
    assert rc == 2 and f'MODIFIED: {E.REPORT}' in out

  def test_report_time_edit(self, sealed, capsys):
    p = sealed / E.REPORT
    r = json.loads(p.read_text())
    r['generated_utc'] = '2018-08-02T17:00:00Z'
    p.write_text(json.dumps(r))
    rc, out = verify(sealed, capsys)
    assert rc == 2 and 'generated_utc' in out

  def test_ledger_edit(self, sealed, capsys):
    p = sealed / E.CUSTODY
    p.write_text(p.read_text().replace('analyst A', 'analyst B'))
    rc, out = verify(sealed, capsys)
    assert rc == 2 and 'LEDGER BROKEN' in out

  def test_malformed_manifest_and_ledger(self, sealed, capsys):
    (sealed / E.MANIFEST).write_text('{"segments": 5}')
    rc, out = verify(sealed, capsys)
    assert rc == 2 and 'MANIFEST MALFORMED' in out
    (sealed / E.MANIFEST).write_bytes(b'\xff\xfe')
    rc, out = verify(sealed, capsys)
    assert rc == 2 and 'MANIFEST UNREADABLE' in out

  def test_custody_log(self, sealed, capsys):
    rlog = os.path.join(seg_dir(sealed), 'rlog.bz2')
    assert E.main(['log', str(sealed), '--operator', 'analyst B', '--action', 'copied to case drive', '--inputs', rlog,
                   '--note', 'second copy']) == 0
    rc, out = verify(sealed, capsys)
    assert rc == 0 and 'ledger: 2 entries, chain intact' in out and 'analyst B: copied to case drive second copy' in out
    led = [json.loads(x) for x in (sealed / E.CUSTODY).read_text().splitlines()]
    assert led[1]['inputs'][0]['sha256'] == realdata.SOURCES['c2k19/rlog'].sha256

  def test_log_refuses_unsealed_or_unreadable(self, sealed, c2k19_route, capsys):
    assert E.main(['log', str(c2k19_route), '--operator', 'x', '--action', 'y']) == E.EX_USAGE
    (sealed / E.CUSTODY).write_bytes(b'\xff\xfe not json')
    assert E.main(['log', str(sealed), '--operator', 'x', '--action', 'y']) == E.EX_USAGE

  def test_seal_twice_refused(self, sealed, capsys):
    assert seal(sealed) == E.EX_USAGE
    assert 'already exists' in capsys.readouterr().err

  def test_deterministic(self, sealed_master, c2k19_route, salt_file):
    # the same real files sealed again (another copy, same salt) give the same report digest and file hashes
    assert seal(c2k19_route, '--salt-file', salt_file) == 1
    m1 = json.loads((sealed_master / E.MANIFEST).read_text())
    m2 = json.loads((c2k19_route / E.MANIFEST).read_text())
    for k in ('report_sha256', 'segments', 'integrity_summary', 'dongle_id_hash'):
      assert m1[k] == m2[k], k


# ---------------------------------------------------------------- identifiers and privacy

class TestPrivacy:
  def test_dongle_hashed_from_folder_name(self, sealed_master, capsys):
    # no initData in the 2018 log: the dongle id exists only in the connect folder name, and is still hashed
    man = (sealed_master / E.MANIFEST).read_text()
    m = json.loads(man)
    assert 'dongle_id' not in m and len(m['dongle_id_hash']) == 64 and m['dongle_id_hash'] != C2K19_DONGLE
    # the only occurrences are the relative paths of the evidence files themselves
    assert man.count(C2K19_DONGLE) == man.count(f'{C2K19_DONGLE}|')

  def test_seal_warns_about_identifier_in_folder_names(self, c2k19_route, capsys):
    assert seal(c2k19_route) == 1
    assert 'device identifier(s) appear in file or folder names' in capsys.readouterr().err

  def test_device_layout_copy_carries_no_dongle(self, c2k19_route, capsys):
    os.rename(seg_dir(c2k19_route), os.path.join(c2k19_route, '2018-08-02--08-34-47--40'))
    assert seal(c2k19_route) == 1
    assert 'device identifier' not in capsys.readouterr().err
    for f in (E.MANIFEST, E.REPORT, E.CUSTODY):
      assert C2K19_DONGLE not in (c2k19_route / f).read_text()
    assert json.loads((c2k19_route / E.MANIFEST).read_text())['dongle_id_hash'] is None

  def test_include_identifiers(self, c2k19_route):
    assert seal(c2k19_route, '--include-identifiers') == 1
    m = json.loads((c2k19_route / E.MANIFEST).read_text())
    assert m['dongle_id'] == C2K19_DONGLE and 'dongle_id_hash' not in m
    assert not (c2k19_route / E.SALT).exists()

  def test_report_has_no_local_paths(self, sealed_master):
    rep = (sealed_master / E.REPORT).read_text()
    assert str(sealed_master) not in rep and os.path.realpath(sealed_master) not in rep

  def test_scrub_path(self):
    p = '/home/someone/case/seg/fcamera.hevc'
    assert E._scrub_path(f'cannot open {p}: bad', p) == 'cannot open fcamera.hevc: bad'


# ---------------------------------------------------------------- CLI

class TestCli:
  def test_inventory_outputs(self, c2k19_route, tmp_path, capsys):
    j, md = tmp_path / 'r.json', tmp_path / 'r.md'
    rc = E.main(['inventory', str(c2k19_route), '--json', str(j), '--md', str(md), '--no-hash'])
    assert rc == 1
    out = capsys.readouterr().out
    assert 'START_SENTINEL' in out and '2018 log format: no sentinels' in out
    r = json.loads(j.read_text())
    assert r['counts']['FAIL'] == 0 and r['params']['hashed'] is False and r['inputs'][0]['sha256'] is None
    assert r['params']['thresholds'] == E.THRESHOLDS
    assert '2018 log format' in md.read_text()
    # inventory is read-only: nothing was written into the evidence
    assert sorted(os.listdir(seg_dir(c2k19_route))) == ['fcamera.hevc', 'rlog.bz2']

  def test_inventory_exit_code_fail(self, c2k19_route):
    realdata.truncate_file(os.path.join(seg_dir(c2k19_route), 'fcamera.hevc'), 0.5)
    assert E.main(['inventory', str(c2k19_route), '--no-hash']) == 2

  def test_inventory_never_writes_into_evidence(self, c2k19_route, capsys):
    for out in (os.path.join(seg_dir(c2k19_route), 'r.json'), os.path.join(seg_dir(c2k19_route), 'rlog.bz2')):
      assert E.main(['inventory', str(c2k19_route), '--json', out]) == E.EX_USAGE
    assert E.main(['inventory', str(c2k19_route), '--md', str(c2k19_route / 'nope' / 'r.md')]) == E.EX_USAGE
    assert sorted(os.listdir(seg_dir(c2k19_route))) == ['fcamera.hevc', 'rlog.bz2']

  def test_usage_errors(self, tmp_path, capsys):
    assert E.main(['inventory', str(tmp_path / 'missing')]) == E.EX_USAGE
    assert E.main(['bogus']) == E.EX_USAGE
    assert E.main(['seal', str(tmp_path)]) == E.EX_USAGE          # --case and --operator required
    assert E.main(['verify', str(tmp_path / 'missing')]) == E.EX_USAGE
    rc = E.main(['verify', str(tmp_path)])
    assert rc == 2 and 'folder not sealed' in capsys.readouterr().out

  def test_several_routes_need_route_flag(self, c2k19_route, _ci_masters, capsys):
    shutil.copytree(_ci_masters['A'], c2k19_route, dirs_exist_ok=True)
    assert E.main(['inventory', str(c2k19_route), '--no-hash', '--no-video']) == E.EX_USAGE
    assert 'route' in capsys.readouterr().err
    assert E.main(['inventory', str(c2k19_route), '--route', '2018-08-02--08-34-47', '--no-hash', '--no-video']) == 1

  def test_cli_subprocess(self, _c2k19_master):
    env = {**os.environ}
    r = subprocess.run([sys.executable, E.__file__, 'inventory', str(_c2k19_master), '--no-hash', '--no-video'],
                       capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 1, r.stderr
    assert 'INVENTORY' in r.stdout
