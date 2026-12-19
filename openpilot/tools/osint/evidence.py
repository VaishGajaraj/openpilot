#!/usr/bin/env python3
"""evidence: inventory, integrity-check and seal a copied openpilot drive.

The first step for any case:
  inventory  read-only report of every segment, log and video file and of the
             structural invariants that loggerd and encoderd always produce
  seal       hash every file into a deterministic MANIFEST.json, write the full
             INTEGRITY_REPORT.json and start a hash-chained custody ledger
  verify     recompute every hash and the ledger chain
  log        append a custody entry (who did what with which files)

What a clean result shows: the files are unchanged since sealing, and the logs
and video are structurally consistent with one unedited recording. It does NOT
prove the recording was authentic before it was sealed.

2018-format logs (EON, e.g. comma2k19) have no sentinels or initData, one EncodeIdx service for several encoders
with every road/driver event written twice, and no keyframe flags or frame sizes. A log is treated as that format
only if it has 2018-only services, no current-only service, no initData and no sentinel; then the sentinel and
initData checks are SKIP (with the reason), EncodeIdx is checked per encoder type with the duplicates dropped, and
keyframes are judged by their interval only. Any other log is held to the current loggerd invariants.

  evidence.py inventory ROOT [--route ID] [--prefer rlog|qlog] [--json OUT.json] [--md OUT.md] [--no-hash] [--no-video]
  evidence.py seal ROOT --case CASE_ID --operator TEXT [--route ID] [--out DIR] [--include-identifiers] [--salt-file PATH] [--no-video]
  evidence.py verify DIR
  evidence.py log DIR --operator TEXT --action TEXT [--inputs P ...] [--outputs P ...] [--note TEXT]

Exit codes: inventory/seal 0 PASS, 1 WARN, 2 FAIL; verify 0 ok, 2 any mismatch; 64 usage error.
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import urlparse

import capnp
import numpy as np

from openpilot.cereal.services import SERVICE_LIST
from openpilot.tools.osint.common import TOOLKIT_VERSION
from openpilot.tools.osint.common import evidence as ev
from openpilot.tools.osint.common import frames, geo, gnss, privacy, segments
from openpilot.tools.osint.common.camera import camera_model, infer_device
from openpilot.tools.osint.common.logio import (CAMERA_STATE_SERVICES, ENCODE_CAMERA_STATE, ENCODE_SERVICES, ENCODE_VIDEO_TYPES, LEGACY_ENCODE_TYPES,
                                                LEGACY_MARKERS, ClockSample, EncodeEntry, InitInfo, ReadResult, init_info, read_log)
from openpilot.tools.osint.common.report import Check, Report, Status
from openpilot.tools.osint.common.timebase import fit_timebase, iso_utc

TOOL = 'evidence'
EX_USAGE = 64
MANIFEST = 'MANIFEST.json'
MANIFEST_SHA = 'MANIFEST.json.sha256'
REPORT = 'INTEGRITY_REPORT.json'
CUSTODY = 'CUSTODY.jsonl'
SALT = '.osint_salt'
OWN_FILES = frozenset({MANIFEST, MANIFEST_SHA, REPORT, CUSTODY, SALT})
MANIFEST_SCHEMA = 'osint-manifest/1'

# Every threshold used by a check. Written into each report.
THRESHOLDS: dict = {
  'MONO_INTERLEAVE_TOL_S': 0.05,     # cross-service interleaving that is normal
  'MONO_BACKSTEP_FAIL_S': 1.0,       # cross-service backward step that needs explanation
  'CROSS_SEG_GAP_RLOG_S': 1.0,
  'CROSS_SEG_GAP_QLOG_S': 2.0,
  'CROSS_SEG_OVERLAP_FAIL_S': 1.0,
  'SEG_DURATION_MIN_S': 30.0,
  'SEG_DURATION_MAX_S': 75.0,
  'SERVICE_GAP_PERIODS': 5.0,        # a gap above max(N / expected_hz, floor) is flagged
  'SERVICE_GAP_FLOOR_S': 1.0,
  'VIDEO_SIZES_PASS_RATIO': 0.99,
  'VIDEO_SIZES_FAIL_RATIO': 0.5,
  'QCAM_PTS_MAX_ERR_US': 1500.0,
  'SUSPEND_STEP_S': 1.0,
  'SUSPEND_MEDIAN_WINDOW': 5,
  'ENCODE_LAG_WARN_S': 1.0,          # EncodeIdx written later than this behind other services (loggerd rotation queue)
  'KM_MAX_STEP_S': 5.0,              # GPS steps longer than this (outages) are not counted as covered distance
  'KM_MIN_SPEED_MPS': 0.5,           # steps where both fixes are slower than this are parked jitter, not distance
  'QCAM_PTS_WRAP_US': (1 << 33) * 1e6 / 90000.0,   # MPEG-TS pts is 33 bits at 90 kHz (wraps every ~26.5 h of uptime)
  'MAX_LISTED': 20,                  # gaps/ranges listed per check
}

# stamped when the message is created, then sent after slow work: proclogd.py calls new_message('procLog') and then
# walks /proc (comma2k19: up to 0.10 s behind the services logged meanwhile). Ordered on their own only.
LATE_STAMPED_SERVICES = ('procLog',)
GAP_SERVICES = ('gpsLocationExternal', 'gpsLocation', 'clocks', 'narrowRoadEncodeIdx', 'carState', 'accelerometer')
GPS_SERVICES = ('gpsLocationExternal', 'gpsLocation')
ROAD_ENCODE_PREFERENCE = ('narrowRoadEncodeIdx', 'qNarrowRoadEncodeIdx', 'wideRoadEncodeIdx')
SERVICE_CAMERA = {v: k for k, v in frames.CAMERA_ENCODE_SERVICE.items()}
VIDEO_ROLES = ('fcamera', 'ecamera', 'dcamera', 'qcamera')
VIDEO_CHECKS = ('VIDEO_FRAME_COUNT', 'VIDEO_KEYFRAMES', 'VIDEO_SIZES', 'VIDEO_RESOLUTION', 'QCAM_PTS')
# services that only current (2019+) openpilot logs; a log with any of them is never treated as the 2018 format
CURRENT_ONLY_SERVICES = frozenset({'modelV2', 'accelerometer', 'gyroscope', 'driverStateV2', 'pandaStates', 'managerState', 'selfdriveState',
                                   'livePose', 'liveLocationKalman', 'onroadEvents', 'roadCameraState', 'peripheralState'})
LEGACY_FORMAT_NOTE = ('2018 log format (EON, comma2k19 era): the logger wrote no sentinel events, and the released logs carry no initData. ' +
                      'Detected from deprecated services only that format has and the absence of every current-only service.')
INIT_FIELDS = ('dongle_id', 'device_type', 'version', 'git_commit', 'git_branch', 'git_remote', 'dirty', 'kernel_version', 'os_version',
               'wall_time_ns', 'params', 'commands', 'kernel_args')

LIMITATIONS = [
  'Hashes show files are unchanged since sealing, not that they were authentic before.',
  'Structural checks raise the cost of tampering; a forger who regenerates a fully consistent log passes them.',
  'Camera frame drops, GNSS outages and power-loss truncation are normal; FAIL means needs explanation.',
  'The ledger can be rewritten by anyone holding the folder unless the manifest digest was published elsewhere.',
]
SIZES_CAVEAT = ('An exact size match on every frame is consistent with original encoder output; a re-encode cannot reproduce ' +
                'every compressed size. The access-unit boundary method still needs validation on real device files.')
DIGEST_ADVICE = 'publish or send this digest to a third party now; the ledger is self-asserted and only a digest held elsewhere fixes it in time'
_RANK = {Status.FAIL: 4, Status.WARN: 3, Status.PASS: 2, Status.INFO: 1, Status.SKIP: 0}


class UsageError(Exception):
  pass


# ---------------------------------------------------------------- per log file pass

@dataclass
class LogStats:
  seg_num: int
  kind: str
  path: str
  primary: bool
  read: ReadResult
  n_events: int = 0
  first_which: str | None = None
  second_which: str | None = None
  start_type: str | None = None
  last_which: str | None = None
  end_type: str | None = None
  init: InitInfo | None = None
  first_mono: int | None = None    # excluding initData (loggerd copies the route's initData, with its old timestamp, into every segment)
  last_mono: int | None = None
  svc_backsteps: dict = field(default_factory=dict)   # service -> [count, max_s, first_idx]
  global_back_max_s: float = 0.0
  global_back_n_warn: int = 0
  global_back_n_fail: int = 0
  encode_lag_max_s: float = 0.0    # how far EncodeIdx rows trail other services (loggerd queues them across rotation)
  late_lag_max_s: dict = field(default_factory=dict)   # LATE_STAMPED_SERVICES -> how far they trail other services
  end_signal: int | None = None
  service_times: dict = field(default_factory=dict)   # service -> [mono ns] (primary log only)
  order_marks: list = field(default_factory=list)     # (file_idx, which, mono) for GPS and road video EncodeIdx (primary only)
  n_sentinels: int = 0
  legacy_markers: list = field(default_factory=list)  # 2018-format services / encoder types found
  current_markers: list = field(default_factory=list)  # current-only services found
  encode_duplicates: dict = field(default_factory=dict)   # 'service (type)' -> exact duplicate EncodeIdx events (dropped)
  encoder_types: dict = field(default_factory=dict)       # EncodeIdx service -> set of encoder types seen
  encode_meta_rows: int = 0   # EncodeIdx rows with keyframe flags, len or timestampSof set (current loggerd always sets them)

  @property
  def legacy(self) -> bool:
    """2018-format log: deprecated services of that era, no current-only service, no initData, no sentinel anywhere and
    no EncodeIdx row with encoder metadata (2018 EncodeIdx left flags, len and timestampSof at 0; comma2k19: 0 of 3754 rows
    set). A current log stripped of its modern services still carries that metadata, so it is not excused."""
    return bool(self.legacy_markers) and not self.current_markers and self.init is None and self.n_sentinels == 0 and \
      self.encode_meta_rows == 0


@dataclass
class Streams:
  """The few streams this tool needs, extracted in the same pass as the structural checks."""
  gps: dict = field(default_factory=lambda: {s: [] for s in GPS_SERVICES})
  clocks: list = field(default_factory=list)
  encode: dict = field(default_factory=dict)
  camera_frame_ids: dict = field(default_factory=dict)   # (camera state service, seg) -> set(frameId)
  camera_ts: dict = field(default_factory=dict)          # camera state service -> {frameId: (timestampSof, timestampEof)}
  encode_duplicates: dict = field(default_factory=dict)  # (seg, service, type) -> exact duplicate events dropped
  sensor: str | None = None


def _expected_hz(service: str, kind: str) -> float | None:
  s = SERVICE_LIST.get(service)
  if s is None or not s.frequency:
    return None
  if kind == 'qlog' and service not in ENCODE_SERVICES:
    if s.decimation is None:
      return None
    return s.frequency / s.decimation
  return s.frequency


def _encode_type(e, w: str) -> str:
  try:
    return str(getattr(e, w).type)
  except (capnp.KjException, AttributeError, ValueError):
    return ''


def _encode_key(e, w: str, mono: int) -> tuple | None:
  try:
    m = getattr(e, w)
    return (mono, str(m.type), int(m.encodeId), int(m.frameId), int(m.segmentNum), int(m.segmentId), int(m.timestampSof),
            int(m.timestampEof), int(m.flags), int(m.len))
  except (capnp.KjException, AttributeError, ValueError):
    return None


def scan_log(seg_num: int, kind: str, path: str, primary: bool, streams: Streams | None) -> LogStats:
  """One pass over one log file: sentinels, ordering, initData and (for the primary log) stream extraction.

  EncodeIdx is ordered and counted per (service, encoder type): 2018 logs interleave several encoders in one service
  and wrote every road and driver EncodeIdx event twice. Exact duplicates (every field and logMonoTime equal) are
  dropped and counted; ENCODE_CONTINUITY judges whether they are expected for the log format."""
  rr = read_log(path)
  st = LogStats(seg_num, kind, path, primary, rr)
  thr = THRESHOLDS
  last_by_svc: dict[str, int] = {}
  run_max: int | None = None
  whichs: list[str] = []
  enc_seen: set[tuple] = set()
  legacy_found: set[str] = set()
  current_found: set[str] = set()
  for idx, e in enumerate(rr.events):
    try:
      w = e.which()
      mono = int(e.logMonoTime)
    except (capnp.KjException, ValueError):
      continue
    whichs.append(w)
    if w == 'sentinel':
      st.n_sentinels += 1
    if len(whichs) == 2 and w == 'sentinel':
      try:
        st.start_type = str(e.sentinel.type)
      except capnp.KjException:
        pass
    stream = w
    etype = ''
    if w in ENCODE_SERVICES:
      etype = _encode_type(e, w)
      stream = f'{w} ({etype})'
      st.encoder_types.setdefault(w, set()).add(etype)
      try:
        m_ = getattr(e, w)
        if m_.flags or m_.len or m_.timestampSof:
          st.encode_meta_rows += 1
      except (capnp.KjException, AttributeError, ValueError):
        pass
      if etype in LEGACY_ENCODE_TYPES:
        legacy_found.add(f'{w}/{etype}')
      key = _encode_key(e, w, mono)
      if key is not None and key in enc_seen:
        st.encode_duplicates[stream] = st.encode_duplicates.get(stream, 0) + 1
        if streams is not None:
          k = (seg_num, w, etype)
          streams.encode_duplicates[k] = streams.encode_duplicates.get(k, 0) + 1
        continue
      if key is not None:
        enc_seen.add(key)
    elif w in LEGACY_MARKERS:
      legacy_found.add(w)
    elif w in CURRENT_ONLY_SERVICES:
      current_found.add(w)
    prev = last_by_svc.get(stream)
    if prev is not None and mono < prev:
      b = st.svc_backsteps.setdefault(stream, [0, 0.0, idx])
      b[0] += 1
      b[1] = max(b[1], (prev - mono) / 1e9)
    last_by_svc[stream] = mono if prev is None else max(prev, mono)

    if w == 'initData':
      if st.init is None:
        try:
          st.init = init_info(e.initData)
        except capnp.KjException:
          pass
      continue
    st.first_mono = mono if st.first_mono is None else min(st.first_mono, mono)
    st.last_mono = mono if st.last_mono is None else max(st.last_mono, mono)
    if w in ENCODE_SERVICES:
      # loggerd re-emits EncodeIdx with encoderd's logMonoTime and queues them while all encoders roll over to the
      # next segment, so they legitimately trail other services at segment starts. Their own order is checked above.
      if run_max is not None and mono < run_max:
        st.encode_lag_max_s = max(st.encode_lag_max_s, (run_max - mono) / 1e9)
    elif w in LATE_STAMPED_SERVICES:
      if run_max is not None and mono < run_max:
        st.late_lag_max_s[w] = max(st.late_lag_max_s.get(w, 0.0), (run_max - mono) / 1e9)
    elif run_max is not None and mono < run_max:
      back = (run_max - mono) / 1e9
      st.global_back_max_s = max(st.global_back_max_s, back)
      if back > thr['MONO_BACKSTEP_FAIL_S']:
        st.global_back_n_fail += 1
      elif back > thr['MONO_INTERLEAVE_TOL_S']:
        st.global_back_n_warn += 1
    if w not in ENCODE_SERVICES and w not in LATE_STAMPED_SERVICES:
      run_max = mono if run_max is None else max(run_max, mono)

    if not primary:
      continue
    video_enc = w in ENCODE_SERVICES and etype in ENCODE_VIDEO_TYPES.get(w, ())
    if w in GAP_SERVICES and (w not in ENCODE_SERVICES or video_enc):
      st.service_times.setdefault(w, []).append(mono)
    if w in GPS_SERVICES or (w in ROAD_ENCODE_PREFERENCE and video_enc):
      st.order_marks.append((idx, w, mono))
    if streams is None:
      continue
    try:
      m = getattr(e, w)
      if w in GPS_SERVICES:
        streams.gps[w].append(gnss.normalize(w, mono, m))
      elif w == 'clocks':
        streams.clocks.append(ClockSample(mono, int(m.wallTimeNanos), bool(e.valid)))
      elif w in ENCODE_SERVICES:
        streams.encode.setdefault(w, []).append(EncodeEntry(
          mono, w, int(m.frameId), etype, int(m.encodeId), int(m.segmentNum), int(m.segmentId),
          int(m.timestampSof), int(m.timestampEof), int(m.flags), int(m.len), seg_num))
      elif w in CAMERA_STATE_SERVICES:
        fid = int(m.frameId)
        streams.camera_frame_ids.setdefault((w, seg_num), set()).add(fid)
        streams.camera_ts.setdefault(w, {})[fid] = (int(m.timestampSof), int(m.timestampEof))
        if w == 'narrowRoadCameraState':
          s = str(m.sensor)
          if streams.sensor is None and s != 'unknown':
            streams.sensor = s
    except (capnp.KjException, AttributeError, ValueError):
      continue

  st.n_events = len(whichs)
  st.legacy_markers = sorted(legacy_found)
  st.current_markers = sorted(current_found)
  if whichs:
    st.first_which = whichs[0]
    st.second_which = whichs[1] if len(whichs) > 1 else None
    st.last_which = whichs[-1]
    if whichs[-1] == 'sentinel':
      try:
        st.end_type = str(rr.events[-1].sentinel.type)
        st.end_signal = int(rr.events[-1].sentinel.signal)
      except (capnp.KjException, IndexError):
        pass
  rr.events = []   # free the decompressed buffer
  rr._dat = b''
  return st


# ---------------------------------------------------------------- file hashing

def _role_of(path: str, seg: segments.SegmentFiles) -> str:
  for role, p in seg.files.items():
    if os.path.abspath(p) == os.path.abspath(path):
      return role
  return 'lock' if path.endswith('.lock') else 'other'


def segment_file_list(seg: segments.SegmentFiles, base: str) -> list[tuple[str, str, str]]:
  """(abs path, relpath to base, role) for every file in a segment dir (or the role files of a flat layout), sorted by relpath."""
  out = []
  if seg.path:
    own_dir = os.path.abspath(seg.path) == os.path.abspath(base)
    for dirpath, dirnames, filenames in os.walk(seg.path):
      dirnames.sort()
      for fn in filenames:
        if own_dir and dirpath == seg.path and (fn in OWN_FILES or fn.endswith('.tmp')):
          continue
        p = os.path.join(dirpath, fn)
        out.append((p, os.path.relpath(p, base), _role_of(p, seg)))
  else:
    for role, p in seg.files.items():
      out.append((p, os.path.relpath(p, base), role))
  out.sort(key=lambda x: x[1])
  return out


def hash_files(route: segments.RouteFiles, base: str, do_hash: bool = True) -> dict[int, list[dict]]:
  res: dict[int, list[dict]] = {}
  for seg in route.segments:
    res[seg.seg_num] = [{'relpath': rel, 'role': role, 'bytes': os.path.getsize(p), 'sha256': ev.sha256_file(p) if do_hash else None}
                        for p, rel, role in segment_file_list(seg, base)]
  return res


# ---------------------------------------------------------------- analysis

@dataclass
class Analysis:
  route: segments.RouteFiles
  report: Report
  stats: list[LogStats]
  files: dict[int, list[dict]]
  init: InitInfo | None
  streams: Streams
  car_vin: str | None = None


def _ranges(ids: list[int]) -> list[list[int]]:
  """Collapse sorted ints into [start, end] ranges."""
  out: list[list[int]] = []
  for i in ids:
    if out and i == out[-1][1] + 1:
      out[-1][1] = i
    else:
      out.append([i, i])
  return out


def _step_gaps(vals: list[int]) -> tuple[list[list[int]], int]:
  """Missing values between consecutive entries that should step by +1, and the number of non-+1 backward/duplicate steps."""
  missing: list[int] = []
  bad = 0
  for a, b in itertools.pairwise(vals):
    if b == a + 1:
      continue
    if b > a + 1:
      missing.extend(range(a + 1, b))
    else:
      bad += 1
  return _ranges(missing), bad


def _count(r: list[list[int]]) -> int:
  return sum(b - a + 1 for a, b in r)


def _lim(x: list) -> list:
  return x[:int(THRESHOLDS['MAX_LISTED'])]


def _git_host(remote: str) -> str:
  remote = (remote or '').strip()
  if not remote:
    return ''
  if '://' in remote:
    return urlparse(remote).hostname or ''
  if '@' in remote and ':' in remote:   # scp-like git@host:path
    return remote.split('@', 1)[1].split(':', 1)[0]
  return ''


def provenance(init: InitInfo | None) -> dict:
  if init is None:
    return {}
  return {
    'device_type': init.device_type, 'version': init.version, 'git_commit': init.git_commit, 'git_branch': init.git_branch,
    'git_remote_host_only': _git_host(init.git_remote), 'dirty': init.dirty, 'kernel_version': init.kernel_version.strip(),
    'os_version': init.os_version.strip(), 'init_wall_time_utc': iso_utc(init.wall_time_ns / 1e9) if init.wall_time_ns > 0 else None,
  }


def _enc_types(st: LogStats) -> list[set]:
  """Encoder types seen per EncodeIdx service in this log (from the backstep/duplicate bookkeeping keys)."""
  return [set(st.encoder_types.get(svc, ())) for svc in ENCODE_SERVICES]


def _check_sentinels(st: LogStats, scope: str, is_last: bool) -> list[Check]:
  checks: list[Check] = []
  # 4 START_SENTINEL
  want = 'startOfRoute' if st.seg_num == 0 else 'startOfSegment'
  ok = st.first_which == 'initData' and st.second_which == 'sentinel' and st.start_type == want
  evd = {'event0': st.first_which, 'event1': st.second_which, 'sentinel_type': st.start_type, 'expected': want,
         'sentinels': st.n_sentinels, 'legacy_markers': st.legacy_markers, 'current_only_services': st.current_markers}
  cav = ''
  if not ok and st.n_sentinels == 0 and st.init is None:
    cav = ('No initData and no sentinel anywhere in the file, and not the 2018 log format: loggerd writes both into every ' +
           'segment, so this is not loggerd output as recorded (re-written, assembled from process outputs, or cut).')
  checks.append(Check('START_SENTINEL', Status.PASS if ok else Status.FAIL,
                      f'starts with initData + {want}' if ok else
                      f'expected initData + sentinel {want}, found {st.first_which} + {st.second_which} {st.start_type or ""}'.strip(),
                      scope, evd, caveat=cav))
  # 5 END_SENTINEL
  evd = {'last_event': st.last_which, 'sentinel_type': st.end_type, 'sentinel_signal': st.end_signal}
  if st.end_type in ('endOfSegment', 'endOfRoute'):
    if st.end_type == 'endOfRoute' and not is_last:
      checks.append(Check('END_SENTINEL', Status.WARN, 'endOfRoute on a segment that is not the last one', scope, evd,
                          caveat=('loggerd writes endOfRoute when it stops; a later segment of the same route needs explanation ' +
                                  'unless segments were renumbered.')))
    elif st.end_type == 'endOfSegment' and is_last:
      checks.append(Check('END_SENTINEL', Status.PASS, f'ends with {st.end_type}', scope, evd,
                          caveat='This is the last segment present but the route continued after it; see SEG_GAP.'))
    else:
      checks.append(Check('END_SENTINEL', Status.PASS, f'ends with {st.end_type}', scope, evd))
  else:
    checks.append(Check('END_SENTINEL', Status.WARN if is_last else Status.FAIL, f'no end sentinel (last event: {st.last_which})',
                        scope, evd, caveat='An unclean shutdown leaves the final segment without an end sentinel.' if is_last else ''))
  return checks


def _check_logs(route, stats: list[LogStats]) -> list[Check]:
  checks: list[Check] = []
  last_seg = max((s.seg_num for s in route.segments), default=0)
  for st in stats:
    scope = f'seg {st.seg_num} {st.kind}'
    rel = os.path.basename(st.path)
    rr = st.read
    is_last = st.seg_num == last_seg
    # 3 LOG_TRUNCATED
    evd = {'file': rel, 'events_parsed': rr.events_parsed, 'bytes_total': rr.bytes_total, 'bytes_decompressed': rr.bytes_decompressed,
           'compression': rr.compression, 'decompress_complete': rr.decompress_complete, 'parse_complete': rr.parse_complete,
           'parse_error': rr.parse_error, 'decompress_error': rr.decompress_error}
    if rr.events_parsed == 0 and not rr.truncated:
      # a zero-byte (or empty-stream) log: loggerd writes initData + sentinel first, so this is never a complete segment
      checks.append(Check('LOG_TRUNCATED', Status.WARN if is_last else Status.FAIL, f'{rel} is empty (0 events)', scope, evd,
                          caveat='Power loss right after rotation can leave the final segment empty.' if is_last else
                          'Not the final segment: loggerd writes initData and a sentinel first, so this needs explanation.'))
    elif rr.truncated:
      status = Status.WARN if is_last else Status.FAIL
      checks.append(Check('LOG_TRUNCATED', status, f'{rel} is truncated or damaged after {rr.events_parsed} events', scope, evd,
                          caveat='Power loss truncates the final segment legitimately.' if is_last else
                          'Not the final segment: loggerd closes earlier segments cleanly, so this needs explanation.'))
    else:
      checks.append(Check('LOG_TRUNCATED', Status.PASS, f'{rel}: {rr.events_parsed} events, stream complete', scope, evd))
    # 4 START_SENTINEL, 5 END_SENTINEL
    if st.legacy:
      evd = {'event0': st.first_which, 'event1': st.second_which, 'last_event': st.last_which, 'sentinels': 0,
             'legacy_markers': st.legacy_markers}
      for cid in ('START_SENTINEL', 'END_SENTINEL'):
        checks.append(Check(cid, Status.SKIP, '2018 log format: no sentinels', scope, evd, caveat=LEGACY_FORMAT_NOTE +
                            ' Without sentinels a cut at the start or end of this log is visible only in SEG_DURATION and in the ' +
                            'encoder segmentId (ENCODE_CONTINUITY).'))
    else:
      checks += _check_sentinels(st, scope, is_last)
    # 6 MONO_ORDER
    thr = THRESHOLDS
    svc = {k: {'count': v[0], 'max_back_s': round(v[1], 6), 'first_event_idx': v[2]} for k, v in sorted(st.svc_backsteps.items())}
    evd = {'service_backsteps': svc, 'max_cross_service_back_s': round(st.global_back_max_s, 6),
           'cross_service_back_warn': st.global_back_n_warn, 'cross_service_back_fail': st.global_back_n_fail,
           'encode_idx_max_lag_s': round(st.encode_lag_max_s, 6), 'cross_service_excludes': list(ENCODE_SERVICES) + list(LATE_STAMPED_SERVICES),
           'late_stamped_max_lag_s': {k: round(v, 6) for k, v in sorted(st.late_lag_max_s.items())},
           'encode_idx_exact_duplicates': dict(sorted(st.encode_duplicates.items())), 'encode_idx_order': 'per (service, encoder type)'}
    tk = {k: thr[k] for k in ('MONO_INTERLEAVE_TOL_S', 'MONO_BACKSTEP_FAIL_S', 'ENCODE_LAG_WARN_S')}
    if svc or st.global_back_n_fail:
      what = ', '.join(f'{k} ({v["count"]}x, up to {v["max_back_s"]:.3f} s)' for k, v in svc.items()) or \
             f'cross-service step back {st.global_back_max_s:.3f} s'
      cav = '' if svc else ('Python publishers stamp CLOCK_MONOTONIC and C++ publishers CLOCK_BOOTTIME; if SUSPEND_DIVERGENCE ' +
                            'also warns, a device suspend explains cross-service steps.')
      checks.append(Check('MONO_ORDER', Status.FAIL, f'logMonoTime goes backwards: {what}', scope, evd, tk, caveat=cav))
    elif st.global_back_n_warn or st.encode_lag_max_s > thr['ENCODE_LAG_WARN_S'] or \
         any(v > thr['ENCODE_LAG_WARN_S'] for v in st.late_lag_max_s.values()):
      parts = []
      if st.global_back_n_warn:
        parts.append(f'{st.global_back_n_warn} cross-service steps back up to {st.global_back_max_s:.3f} s')
      if st.encode_lag_max_s > thr['ENCODE_LAG_WARN_S']:
        parts.append(f'EncodeIdx written up to {st.encode_lag_max_s:.3f} s behind other services')
      for k, v in sorted(st.late_lag_max_s.items()):
        if v > thr['ENCODE_LAG_WARN_S']:
          parts.append(f'{k} stamped up to {v:.3f} s before it was written')
      checks.append(Check('MONO_ORDER', Status.WARN, '; '.join(parts), scope, evd, tk,
                          caveat=('Heavy load can delay logging, and loggerd queues EncodeIdx while encoders roll over to a new ' +
                                  'segment; every service is still in order on its own.')))
    else:
      what = 'every service in time order' + (' (EncodeIdx per encoder type)' if any(len(t) > 1 for t in _enc_types(st)) else '')
      checks.append(Check('MONO_ORDER', Status.PASS, what, scope, evd, tk))
  return checks


def _check_init(stats: list[LogStats]) -> Check:
  with_init = [s for s in stats if s.init is not None]
  if not with_init:
    if all(s.legacy for s in stats):
      return Check('INITDATA_CONSISTENT', Status.SKIP, '2018 log format: no initData in any log, device provenance not recorded', 'route',
                   {'legacy_logs': [f'seg {s.seg_num} {s.kind}' for s in stats]}, caveat=LEGACY_FORMAT_NOTE)
    return Check('INITDATA_CONSISTENT', Status.FAIL, 'no initData in any log', 'route',
                 {'logs': [f'seg {s.seg_num} {s.kind}' for s in stats]},
                 caveat='loggerd writes initData at the start of every segment; logs without it are not loggerd output as recorded.')
  ref = with_init[0].init
  assert ref is not None
  diffs: dict[str, list[str]] = {}
  for s in with_init[1:]:
    assert s.init is not None
    if s.init.raw == ref.raw:
      continue
    names = [f for f in INIT_FIELDS if getattr(s.init, f) != getattr(ref, f)] or ['other initData fields']
    diffs[f'seg {s.seg_num} {s.kind}'] = names
  # a 2018-format log never has initData, so its absence there is not evidence of editing; a current log without it is
  missing = [f'seg {s.seg_num} {s.kind}' for s in stats if s.init is None and not s.legacy]
  evd = {'reference': f'seg {with_init[0].seg_num} {with_init[0].kind}', 'differs': diffs, 'without_initData': missing}
  if diffs:
    fields = sorted({f for v in diffs.values() for f in v})
    return Check('INITDATA_CONSISTENT', Status.FAIL, f'initData differs between segments in: {", ".join(fields)}', 'route', evd,
                 caveat='loggerd builds initData once per route and copies it into every segment.')
  if missing:
    return Check('INITDATA_CONSISTENT', Status.FAIL, f'initData missing in {", ".join(missing)}', 'route', evd)
  return Check('INITDATA_CONSISTENT', Status.PASS, f'initData byte-identical in {len(with_init)} logs', 'route', evd)


def _check_cross_seg(route, stats: list[LogStats]) -> list[Check]:
  out = []
  thr = THRESHOLDS
  for kind in ('rlog', 'qlog'):
    ks = sorted((s for s in stats if s.kind == kind and s.first_mono is not None), key=lambda s: s.seg_num)
    if not ks:
      continue
    lim = thr['CROSS_SEG_GAP_RLOG_S'] if kind == 'rlog' else thr['CROSS_SEG_GAP_QLOG_S']
    t = {'gap_limit_s': lim, 'overlap_fail_s': thr['CROSS_SEG_OVERLAP_FAIL_S']}
    pairs = []
    status = Status.PASS
    for a, b in itertools.pairwise(ks):
      if b.seg_num != a.seg_num + 1:
        continue
      gap = (b.first_mono - a.last_mono) / 1e9
      st = Status.PASS
      if gap < -thr['CROSS_SEG_OVERLAP_FAIL_S']:
        st = Status.FAIL
      elif gap > lim:
        st = Status.WARN
      if _RANK[st] > _RANK[status]:
        status = st
      pairs.append({'from_seg': a.seg_num, 'to_seg': b.seg_num, 'gap_s': round(gap, 6), 'status': str(st)})
    if not pairs:
      out.append(Check('CROSS_SEG_GAP', Status.SKIP, f'{kind}: no consecutive segment pair', 'route', {}, t))
      continue
    bad = [p for p in pairs if p['status'] != 'PASS']
    summ = (f'{kind}: {len(pairs)} boundaries continuous' if not bad else
            f'{kind}: ' + ', '.join(f'{p["from_seg"]}->{p["to_seg"]} {p["gap_s"]:+.3f} s' for p in _lim(bad)))
    out.append(Check('CROSS_SEG_GAP', status, summ, 'route', {'kind': kind, 'boundaries': pairs}, t,
                     caveat='A gap means time is missing between segments; an overlap means two logs claim the same time.' if bad else ''))
  return out


def _check_durations(route, stats: list[LogStats]) -> list[Check]:
  out = []
  thr = THRESHOLDS
  last_seg = max((s.seg_num for s in route.segments), default=0)
  t = {'min_s': thr['SEG_DURATION_MIN_S'], 'max_s': thr['SEG_DURATION_MAX_S']}
  for st in stats:
    if not st.primary:
      continue
    scope = f'seg {st.seg_num}'
    if st.first_mono is None:
      out.append(Check('SEG_DURATION', Status.SKIP, 'no timed events', scope, {}, t))
      continue
    dur = (st.last_mono - st.first_mono) / 1e9
    evd = {'duration_s': round(dur, 3), 'log': st.kind}
    if st.legacy:
      # no sentinels: whether this was the drive's last segment is unknown, so the duration is always tested
      evd['log_format'] = '2018'
      ok = thr['SEG_DURATION_MIN_S'] <= dur <= thr['SEG_DURATION_MAX_S']
      out.append(Check('SEG_DURATION', Status.PASS if ok else Status.WARN, f'{dur:.1f} s' + ('' if ok else
                       f', outside [{t["min_s"]:.0f}, {t["max_s"]:.0f}] s'), scope, evd, t,
                       caveat='' if ok else ('2018 log format has no sentinels, so a cut start or end shows only here and in the ' +
                                             'encoder segmentId; a short final segment of a drive is normal.')))
    elif st.seg_num == last_seg and st.end_type != 'endOfSegment':
      out.append(Check('SEG_DURATION', Status.INFO, f'final segment, {dur:.1f} s', scope, evd, t))
    elif thr['SEG_DURATION_MIN_S'] <= dur <= thr['SEG_DURATION_MAX_S']:
      out.append(Check('SEG_DURATION', Status.PASS, f'{dur:.1f} s', scope, evd, t))
    else:
      out.append(Check('SEG_DURATION', Status.WARN, f'{dur:.1f} s, outside [{t["min_s"]:.0f}, {t["max_s"]:.0f}] s', scope, evd, t,
                       caveat='Segments are 60 s; loggerd forces rotation at 72 s or after 500 ms without camera packets.'))
  return out


def _check_service_gaps(stats: list[LogStats]) -> list[Check]:
  out = []
  thr = THRESHOLDS
  for st in stats:
    if not st.primary:
      continue
    scope = f'seg {st.seg_num}'
    per: dict[str, dict] = {}
    flagged: list[str] = []
    for svc in GAP_SERVICES:
      ts = st.service_times.get(svc)
      hz = _expected_hz(svc, st.kind)
      if not ts or len(ts) < 2 or hz is None:
        continue
      t = np.sort(np.asarray(ts, dtype=np.int64)) / 1e9
      d = np.diff(t)
      limit = max(thr['SERVICE_GAP_PERIODS'] / hz, thr['SERVICE_GAP_FLOOR_S'])
      span = t[-1] - t[0]
      gi = np.nonzero(d > limit)[0]
      per[svc] = {'expected_hz': round(hz, 4), 'observed_hz': round((len(t) - 1) / span, 3) if span > 0 else None,
                  'max_gap_s': round(float(d.max()), 4), 'gap_limit_s': round(limit, 4),
                  'gaps': [{'start_mono_s': round(float(t[i]), 3), 'gap_s': round(float(d[i]), 3)} for i in _lim(list(gi))]}
      if len(gi):
        flagged.append(f'{svc} max gap {d.max():.2f} s')
    if not per:
      out.append(Check('SERVICE_GAPS', Status.SKIP, 'none of the monitored services present', scope, {}))
      continue
    t = {'gap_periods': thr['SERVICE_GAP_PERIODS'], 'gap_floor_s': thr['SERVICE_GAP_FLOOR_S']}
    if flagged:
      cav = 'GPS gaps are normal in tunnels and parking garages.' if any(s.startswith('gps') for s in flagged) else ''
      out.append(Check('SERVICE_GAPS', Status.WARN, '; '.join(flagged), scope, {'log': st.kind, 'services': per}, t, cav))
    else:
      out.append(Check('SERVICE_GAPS', Status.PASS, f'no gaps in {", ".join(per)}', scope, {'log': st.kind, 'services': per}, t))
  return out


def _encode_camera(svc: str, etype: str) -> tuple[str, str | None]:
  """(label, camera state service whose frame ids this encoder indexes, or None) for one EncodeIdx (service, type)."""
  cam = SERVICE_CAMERA[svc]
  if etype in frames.CAMERA_ENCODE_TYPES.get(cam, ()) or not etype:
    return cam, ENCODE_CAMERA_STATE.get(svc)
  if etype == 'frontDEPRECATED':   # 2018: the driver camera's encoder, logged in the single EncodeIdx service
    return 'dcamera', 'cabinCameraState'
  return f'{cam} {etype}', None


def _check_encode(streams: Streams, stats: list[LogStats]) -> list[Check]:
  out = []
  legacy_seg = {s.seg_num for s in stats if s.primary and s.legacy}
  for svc in ENCODE_SERVICES:
    entries = streams.encode.get(svc)
    if not entries:
      continue
    groups: dict[tuple[int, str], list[EncodeEntry]] = {}
    for e in entries:
      groups.setdefault((e.log_seg, e.enc_type), []).append(e)
    for (seg, etype), es in sorted(groups.items()):
      es = sorted(es, key=lambda e: e.mono)
      label, cam_state = _encode_camera(svc, etype)
      scope = f'seg {seg} {label}'
      name = svc if len({t for s_, t in groups if s_ == seg}) == 1 else f'{svc} ({etype})'
      dups = streams.encode_duplicates.get((seg, svc, etype), 0)
      legacy = seg in legacy_seg
      fid_gaps, fid_bad = _step_gaps([e.frame_id for e in es])
      eid_gaps, eid_bad = _step_gaps([e.encode_id for e in es])
      sid_gaps: list[list[int]] = []
      sid_bad = 0
      sid_start: dict[int, int] = {}
      leading_drop: list[int] = []
      for k, snum in enumerate(sorted({e.segment_num for e in es})):
        rows = [e for e in es if e.segment_num == snum]
        sids = [e.segment_id for e in rows]
        sid_start[snum] = sids[0]
        if sids[0] != 0:
          if seg == 0 and k == 0 and rows[0].flags & frames.KEYFRAME_FLAG:
            # loggerd drops non-keyframe packets until the first keyframe when it subscribes after encoderd started
            leading_drop = [0, sids[0] - 1]
          else:
            sid_gaps.append([0, sids[0] - 1])
        g, b = _step_gaps(sids)
        sid_gaps += g
        sid_bad += b
      cam_ids = streams.camera_frame_ids.get((cam_state, seg), set()) if cam_state else set()
      missing_fids = [i for a, b in fid_gaps for i in range(a, b + 1)]
      in_camera = [i for i in missing_fids if i in cam_ids]
      evd = {'service': svc, 'encoder_type': etype, 'rows': len(es), 'frame_id_gaps': _lim(fid_gaps), 'frame_id_missing': len(missing_fids),
             'frame_id_backsteps': fid_bad, 'encode_id_gaps': _lim(eid_gaps), 'encode_id_backsteps': eid_bad, 'segment_id_gaps': _lim(sid_gaps),
             'segment_id_backsteps': sid_bad, 'segment_id_start': sid_start, 'missing_frames_seen_by_camera': _lim(_ranges(in_camera)),
             'camera_state': cam_state if cam_ids else None, 'route_start_skipped_segment_ids': leading_drop,
             'exact_duplicates_dropped': dups, 'log_format': '2018' if legacy else 'current'}
      problems = []
      if eid_gaps or eid_bad:
        problems.append(f'encodeId gaps {_count(eid_gaps)} / backsteps {eid_bad}')
      if sid_gaps or sid_bad:
        problems.append(f'segmentId gaps {_count(sid_gaps)} / backsteps {sid_bad}')
      if in_camera:
        problems.append(f'{len(in_camera)} frames captured by the camera but missing from {name}')
      if dups and not legacy:
        # loggerd.cc writes one EncodeIdx per encoded frame (selfdrive/test/test_onroad.py asserts frameId steps of 1)
        problems.append(f'{dups} exact duplicate events')
      warns = []
      if missing_fids and not in_camera:
        warns.append(f'{len(missing_fids)} camera frames dropped ({len(fid_gaps)} gaps)')
      if leading_drop:
        warns.append(f'route starts at segmentId {leading_drop[1] + 1} (a keyframe)')
      if fid_bad:
        problems.append(f'frameId steps back {fid_bad}x')
      partial_dups = legacy and 0 < dups < len(es)
      if partial_dups:
        # comma2k19: fullHEVC 1200 of 1200 rows doubled, frontDEPRECATED 627 of 627, fullLosslessClipDEPRECATED 0 of 100
        warns.append(f'{dups} of {len(es)} rows logged twice (the 2018 logger doubled every row of an encoder or none)')
      dup_note = f'; {dups} exact duplicates dropped (the 2018 logger wrote each EncodeIdx event twice)' if dups and legacy and not partial_dups else ''
      if problems:
        cav = 'Encoder counters step by one per encoded frame; missing rows need explanation.'
        if in_camera and not (eid_gaps or eid_bad or sid_gaps or sid_bad):
          cav += ' encoderd also skips frames it falls behind on (logged as encoder lag), which leaves encoder counters continuous.'
        if dups and not legacy:
          cav += ' Current loggerd writes each EncodeIdx event once; a duplicated event points to an edited log.'
        out.append(Check('ENCODE_CONTINUITY', Status.FAIL, '; '.join(problems), scope, evd, caveat=cav))
      elif warns:
        cav = ('Camera frame drops are normal under load; encoder counters are continuous. At the start of a route ' +
               'loggerd discards frames until the first keyframe if it subscribed late.')
        if partial_dups:
          cav += (' A 2018 log with some rows of an encoder doubled and others not had single EncodeIdx events removed or ' +
                  'added after recording; the frames themselves are still all indexed.')
        out.append(Check('ENCODE_CONTINUITY', Status.WARN, '; '.join(warns) + dup_note, scope, evd, caveat=cav))
      else:
        out.append(Check('ENCODE_CONTINUITY', Status.PASS, f'{name}: {len(es)} rows, counters continuous' + dup_note, scope, evd))
  return out


def _scrub_path(msg: str | None, path: str) -> str | None:
  """Replace a file's absolute path in tool messages by its name: reports must not carry local folder names."""
  if not msg:
    return msg
  for p in sorted({path, os.path.abspath(path), os.path.realpath(path)}, key=len, reverse=True):
    msg = msg.replace(p, os.path.basename(path))
  return msg


def _video_checks(route, streams: Streams, device_type: str | None, no_video: bool, legacy_segs: frozenset = frozenset()) -> list[Check]:
  if no_video:
    return [Check(c, Status.SKIP, '--no-video given', 'route') for c in VIDEO_CHECKS]
  vids = [(seg, role, seg.files[role]) for seg in route.segments for role in VIDEO_ROLES if role in seg.files]
  if not vids:
    return [Check(c, Status.SKIP, 'no video files', 'route') for c in VIDEO_CHECKS]
  thr = THRESHOLDS
  out: list[Check] = []
  tables: dict[str, list[frames.FrameRef]] = {}
  sensor = streams.sensor
  for seg, role, path in vids:
    svc = frames.CAMERA_ENCODE_SERVICE[role]
    if role not in tables:
      # only the encoder type that wrote this camera's video (2018 logs carry several encoders in one service)
      tables[role] = frames.build_frame_table(frames.camera_entries(streams.encode, role), role)
    rows = sorted((f for f in tables[role] if f.seg_num == seg.seg_num), key=lambda f: f.frame_idx)
    meta = all(r.encoder_meta for r in rows)
    scope = f'seg {seg.seg_num} {role}'
    name = os.path.basename(path)
    try:
      vidx = frames.index_ts(path) if role == 'qcamera' else frames.index_hevc(path)
    except (RuntimeError, OSError) as e:
      out += [Check(c, Status.SKIP, f'{name}: cannot index ({_scrub_path(str(e), path)})', scope) for c in VIDEO_CHECKS]
      continue
    vinfo = {'file': name, 'codec': vidx.codec, 'n_frames': vidx.n_frames, 'width': vidx.width, 'height': vidx.height,
             'index_error': _scrub_path(vidx.error, path), 'corrupt': vidx.corrupt}
    # 12 VIDEO_FRAME_COUNT
    evd = {**vinfo, 'encode_rows': len(rows), 'service': svc}
    if vidx.n_frames == len(rows) and not vidx.corrupt:
      out.append(Check('VIDEO_FRAME_COUNT', Status.PASS, f'{name}: {vidx.n_frames} frames = {len(rows)} {svc} rows', scope, evd))
    else:
      why = f'{name}: {vidx.n_frames} frames in file vs {len(rows)} {svc} rows' + (' (file index error)' if vidx.corrupt else '')
      out.append(Check('VIDEO_FRAME_COUNT', Status.FAIL, why, scope, evd,
                       caveat='Power loss can truncate the final segment video.' if seg.seg_num == route.segments[-1].seg_num else ''))
    if not rows:
      skip = ('VIDEO_KEYFRAMES', 'QCAM_PTS') if role == 'qcamera' else ('VIDEO_KEYFRAMES', 'VIDEO_SIZES')
      out += [Check(c, Status.SKIP, f'no {svc} rows for this segment', scope) for c in skip]
    elif not meta and seg.seg_num not in legacy_segs:
      # current loggerd logs keyframe flags and frame sizes for every frame; a current-format log without any is edited
      evd = {'encode_rows': len(rows), 'encoder_meta': False, 'log_format': 'current'}
      why = f'{name}: no {svc} row carries keyframe flags or a frame size, which current loggerd always logs'
      cav = 'Zeroed encoder metadata hides the per-frame keyframe and size comparison; the log was rewritten.'
      out.append(Check('VIDEO_KEYFRAMES', Status.FAIL, why, scope, evd, caveat=cav))
      if role != 'qcamera':
        out.append(Check('VIDEO_SIZES', Status.FAIL, why, scope, evd, caveat=cav))
    elif not meta:
      # 2018 EncodeIdx: flags and len are 0 on every row, so keyframes and sizes cannot be compared with the log
      fk = sorted(vidx.keyframes)
      exp = frames.expected_gop(role, vidx.width)
      d = set(np.diff(fk).tolist()) if len(fk) >= 2 else set()
      regular = len(fk) >= 2 and fk[0] == 0 and d == {exp}
      evd = {'file_keyframes': len(fk), 'random_access_points': len(vidx.irap), 'keyframe_intervals': sorted(d)[:10], 'expected_gop': exp,
             'encoder_meta': False}
      why = 'this log format records no keyframe flags or frame sizes (EncodeIdx flags and len are 0)'
      if regular:
        out.append(Check('VIDEO_KEYFRAMES', Status.INFO, f'{name}: {len(fk)} keyframes every {exp} frames from frame 0; {why}', scope, evd,
                         caveat='A regular keyframe interval matching the camera\'s encoder is consistent with original output, but ' +
                                'without per-frame flags in the log a careful re-encode can reproduce it.'))
      else:
        out.append(Check('VIDEO_KEYFRAMES', Status.WARN, f'{name}: keyframe intervals {sorted(d)[:5]} (expected every {exp} from frame 0); ' +
                         why, scope, evd, caveat='The camera\'s encoder writes a keyframe at a fixed interval; an irregular pattern ' +
                         'points to a re-encode or a cut.'))
      if role != 'qcamera':
        out.append(Check('VIDEO_SIZES', Status.SKIP, f'{name}: {why}', scope, {'encoder_meta': False}))
    else:
      # 13 VIDEO_KEYFRAMES
      fk = set(vidx.keyframes)
      lk = {r.frame_idx for r in rows if r.keyframe}
      exp = frames.expected_gop(role, vidx.width)
      gop = int(np.median(np.diff(sorted(fk)))) if len(fk) >= 2 else None
      evd = {'file_keyframes': len(fk), 'log_keyframes': len(lk), 'only_in_file': _lim(sorted(fk - lk)), 'only_in_log': _lim(sorted(lk - fk)),
             'observed_gop': gop, 'expected_gop': exp}
      if fk != lk:
        out.append(Check('VIDEO_KEYFRAMES', Status.FAIL, f'{name}: keyframes differ from EncodeIdx flags ({len(fk ^ lk)} indices)', scope, evd,
                         caveat='A re-encode changes keyframe placement.'))
      elif gop is not None and gop != exp:
        out.append(Check('VIDEO_KEYFRAMES', Status.WARN, f'{name}: keyframes match the log, GOP {gop} (expected {exp})', scope, evd))
      else:
        out.append(Check('VIDEO_KEYFRAMES', Status.PASS, f'{name}: {len(fk)} keyframes match the log, GOP {gop}', scope, evd))
      # 14 VIDEO_SIZES
      if role != 'qcamera':
        lens = {r.frame_idx: r.length for r in rows}
        n = max(len(vidx.frame_sizes), len(rows))
        match = sum(1 for i, sz in enumerate(vidx.frame_sizes) if lens.get(i) == sz)
        ratio = match / n if n else 0.0
        t = {'pass_ratio': thr['VIDEO_SIZES_PASS_RATIO'], 'fail_ratio': thr['VIDEO_SIZES_FAIL_RATIO']}
        evd = {'matching_frames': match, 'compared': n, 'match_ratio': round(ratio, 4)}
        st = Status.PASS if ratio >= t['pass_ratio'] else (Status.WARN if ratio >= t['fail_ratio'] else Status.FAIL)
        out.append(Check('VIDEO_SIZES', st, f'{name}: {match}/{n} frame sizes equal EncodeIdx len', scope, evd, t,
                         caveat=SIZES_CAVEAT))
      # 16 QCAM_PTS
      if role == 'qcamera':
        pts = vidx.pts_us or []
        n = min(len(pts), len(rows))
        t = {'max_err_us': thr['QCAM_PTS_MAX_ERR_US']}
        if n < 2 or pts[0] < 0:
          out.append(Check('QCAM_PTS', Status.SKIP, f'{name}: not enough pts', scope, {'pts': len(pts), 'rows': len(rows)}, t))
        else:
          wrap = thr['QCAM_PTS_WRAP_US']

          def rel_pts(i, wrap=wrap, pts=pts):
            d = float(pts[i] - pts[0])
            return d + wrap if d < -wrap / 2 else d   # undo a 33-bit pts wrap inside the segment
          errs = {i: abs(rel_pts(i) - (rows[i].ts_eof - rows[0].ts_eof) / 1000.0) for i in range(n) if pts[i] >= 0}
          worst = max(errs, key=lambda i: errs[i])   # frame index (packets without pts are skipped)
          emax = errs[worst]
          evd = {'compared': len(errs), 'max_err_us': round(emax, 1), 'worst_index': worst}
          st = Status.PASS if emax <= t['max_err_us'] else Status.FAIL
          out.append(Check('QCAM_PTS', st, f'{name}: pts vs EncodeIdx timestampEof max error {emax / 1000:.3f} ms', scope, evd, t))
    # 15 VIDEO_RESOLUTION
    inferred = infer_device(device_type, sensor, role, (vidx.width, vidx.height)) if (vidx.width and vidx.height) else None
    if (not device_type or not sensor) and inferred is not None:
      evd = {'file': [vidx.width, vidx.height], 'device_type': device_type, 'sensor': sensor, 'inferred_from_size': list(inferred)}
      out.append(Check('VIDEO_RESOLUTION', Status.INFO, f'{name}: {vidx.width}x{vidx.height}, which only the {inferred[0]} {role} has; ' +
                       'the log does not name the device, so there is nothing to compare with', scope, evd))
    elif not device_type or not sensor:
      out.append(Check('VIDEO_RESOLUTION', Status.SKIP, 'device type or sensor unknown', scope, {'device_type': device_type, 'sensor': sensor}))
    elif not vidx.width or not vidx.height:
      out.append(Check('VIDEO_RESOLUTION', Status.SKIP, f'{name}: ffprobe could not read the frame size', scope, {'file': name}))
    else:
      try:
        cm = camera_model(device_type, sensor, role)
      except KeyError as e:
        out.append(Check('VIDEO_RESOLUTION', Status.SKIP, str(e).strip('"\'')[:200], scope))
      else:
        evd = {'file': [vidx.width, vidx.height], 'expected': [cm.width, cm.height], 'device_type': device_type, 'sensor': sensor}
        ok = (vidx.width, vidx.height) == (cm.width, cm.height)
        out.append(Check('VIDEO_RESOLUTION', Status.PASS if ok else Status.WARN,
                         f'{name}: {vidx.width}x{vidx.height}' + ('' if ok else f', expected {cm.width}x{cm.height}'), scope, evd))
  if not any(c.check_id == 'QCAM_PTS' for c in out):
    out.append(Check('QCAM_PTS', Status.SKIP, 'no qcamera.ts in this route', 'route'))
  if not any(c.check_id == 'VIDEO_SIZES' for c in out):
    out.append(Check('VIDEO_SIZES', Status.SKIP, 'no HEVC files in this route', 'route'))
  return out


def _check_suspend(stats: list[LogStats], gps_service: str | None) -> Check:
  thr = THRESHOLDS
  t = {'step_s': thr['SUSPEND_STEP_S'], 'median_window': thr['SUSPEND_MEDIAN_WINDOW']}
  prim = sorted((s for s in stats if s.primary), key=lambda s: s.seg_num)
  present = {w for s in prim for _, w, _ in s.order_marks}
  enc = next((e for e in ROAD_ENCODE_PREFERENCE if e in present), None)
  if gps_service is None or enc is None:
    return Check('SUSPEND_DIVERGENCE', Status.SKIP, 'needs GPS and road EncodeIdx', 'route', {}, t)
  times: list[float] = []
  offs: list[float] = []
  for s in prim:
    marks = [(i, w, m) for i, w, m in s.order_marks if w in (gps_service, enc)]
    enc_pos = [k for k, (_, w, _) in enumerate(marks) if w == enc]
    if not enc_pos:
      continue
    j = 0
    for k, (_, w, m) in enumerate(marks):
      if w != gps_service:
        continue
      # nearest EncodeIdx in file (arrival) order, before or after this fix
      while j + 1 < len(enc_pos) and enc_pos[j + 1] < k:
        j += 1
      cands = [enc_pos[x] for x in (j, j + 1) if x < len(enc_pos)]
      o = min(((m - marks[c][2]) / 1e9 for c in cands), key=abs)
      times.append(m / 1e9)
      offs.append(o)
  if len(offs) < 3:
    return Check('SUSPEND_DIVERGENCE', Status.SKIP, 'too few GPS fixes next to EncodeIdx', 'route', {'pairs': len(offs)}, t)
  w = int(thr['SUSPEND_MEDIAN_WINDOW'])
  a = np.asarray(offs)
  med = np.array([np.median(a[max(0, i - w // 2):i + w // 2 + 1]) for i in range(len(a))])
  steps = [{'gps_mono_s': round(times[i + 1], 3), 'step_s': round(float(med[i + 1] - med[i]), 3)}
           for i in np.nonzero(np.abs(np.diff(med)) > thr['SUSPEND_STEP_S'])[0]]
  evd = {'pairs': len(offs), 'gps_service': gps_service, 'encode_service': enc, 'median_offset_s': round(float(np.median(a)), 4),
         'steps': _lim(steps)}
  if steps:
    return Check('SUSPEND_DIVERGENCE', Status.WARN, f'{len(steps)} step(s) between GPS (MONOTONIC) and EncodeIdx (BOOTTIME) times', 'route',
                 evd, t, caveat='CLOCK_BOOTTIME and CLOCK_MONOTONIC diverge when the device suspends; frame-to-GPS timing needs care.')
  return Check('SUSPEND_DIVERGENCE', Status.PASS, f'GPS-to-frame offset steady (median {evd["median_offset_s"]:+.3f} s)', 'route', evd, t)


def _check_inventory(route, files, stats: list[LogStats], streams: Streams, gps_service: str | None, init: InitInfo | None) -> Check:
  fixes = streams.gps.get(gps_service, []) if gps_service else []
  fixes = sorted(fixes, key=lambda f: f.mono_s)
  kept, drops = gnss.filter_fixes(fixes)
  km = 0.0
  steps_outage = steps_parked = 0
  if len(kept) >= 2:
    lat = np.array([f.lat for f in kept])
    lon = np.array([f.lon for f in kept])
    t = np.array([f.mono_s for f in kept])
    v = np.array([f.speed if np.isfinite(f.speed) else 0.0 for f in kept])
    d = geo.haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    # only distance actually covered by fixes: not straight lines across outages, not parked GNSS jitter
    outage = np.diff(t) > THRESHOLDS['KM_MAX_STEP_S']
    parked = (v[:-1] < THRESHOLDS['KM_MIN_SPEED_MPS']) & (v[1:] < THRESHOLDS['KM_MIN_SPEED_MPS'])
    ok = ~outage & ~parked & np.isfinite(d)
    steps_outage, steps_parked = int(np.sum(outage)), int(np.sum(parked & ~outage))
    km = float(np.sum(d[ok])) / 1000.0
  tb = fit_timebase(fixes, streams.clocks)
  prim = [s for s in stats if s.primary and s.first_mono is not None]
  span = None
  span_basis = None
  if tb.pieces and prim:
    m0 = min(s.first_mono for s in prim) / 1e9
    m1 = max(s.last_mono for s in prim) / 1e9
    u0, u1 = tb.utc(m0), tb.utc(m1)
    span_basis = 'logs'
    if u0 is None or u1 is None:
      # more than the timebase's extrapolation limit away from any GNSS time: the span covers the GPS fixes only
      span_basis = 'gnss fixes only'
      if u0 is None:
        u0 = tb.utc(kept[0].mono_s) if kept else None
      if u1 is None:
        u1 = tb.utc(kept[-1].mono_s) if kept else None
    if u0 is not None and u1 is not None:
      span = [iso_utc(u0), iso_utc(u1)]
    else:
      span_basis = None
  n_files = sum(len(v) for v in files.values())
  total = sum(f['bytes'] for v in files.values() for f in v)
  roles = Counter(f['role'] for v in files.values() for f in v)
  evd = {'route_id': route.route_id, 'segments': [s.seg_num for s in route.segments], 'missing_segments': route.missing,
         'files': n_files, 'bytes_total': total, 'files_by_role': dict(sorted(roles.items())), 'gps_service': gps_service,
         'gps_fixes': len(fixes), 'gps_fix_basis': fixes[0].fix_basis if fixes else None,
         'gps_fixes_by_service': {k: len(v) for k, v in streams.gps.items() if v}, 'gps_usable': len(kept), 'gps_dropped': drops, 'km_usable_gps': round(km, 3),
         'km_steps_excluded': {'outage': steps_outage, 'parked': steps_parked},
         'utc_span': span, 'utc_span_basis': span_basis, 'timebase': {'source': tb.source, 'uncertainty_s': None if not np.isfinite(tb.uncertainty_s) else
                                        round(tb.uncertainty_s, 3), 'flags': tb.flags, 'notes': tb.notes},
         'device_type': init.device_type if init else None, 'sensor': streams.sensor}
  unc = f'+/- {tb.uncertainty_s:.1f} s' if np.isfinite(tb.uncertainty_s) else 'uncertainty unknown'
  when = f'{span[0]} to {span[1]} ({unc}, {tb.source}' + (', GPS fixes only' if span_basis != 'logs' else '') + ')' if span else 'no GNSS time'
  return Check('INVENTORY', Status.INFO, (f'{len(route.segments)} segments, {n_files} files, {total / 1e6:.1f} MB, ' +
                                          f'{km:.2f} km with usable GPS, {when}'), 'route', evd)


def _attach_camera_times(streams: Streams) -> None:
  """Give each video EncodeIdx entry its camera state's timestamps (frames.build_frame_table falls back to them when
  the EncodeIdx timestampSof is 0, as in 2018 logs)."""
  for svc, entries in streams.encode.items():
    ts_map = streams.camera_ts.get(ENCODE_CAMERA_STATE.get(svc, ''), {})
    types = ENCODE_VIDEO_TYPES.get(svc, ())
    for e in entries:
      if e.enc_type in types and e.frame_id in ts_map:
        e.cam_ts_sof, e.cam_ts_eof = ts_map[e.frame_id]


def analyze(route: segments.RouteFiles, base: str, prefer: str = 'rlog', do_hash: bool = True, no_video: bool = False,
            params: dict | None = None) -> Analysis:
  """Run every check on one route. `base` is the folder that report/manifest paths are made relative to."""
  files = hash_files(route, base, do_hash)
  streams = Streams()
  stats: list[LogStats] = []
  primary_paths = dict(route.log_paths(prefer))
  for seg in route.segments:
    for kind in ('rlog', 'qlog'):
      p = seg.files.get(kind)
      if p is None:
        continue
      prim = primary_paths.get(seg.seg_num) == p
      stats.append(scan_log(seg.seg_num, kind, p, prim, streams if prim else None))

  _attach_camera_times(streams)
  checks: list[Check] = []
  # 1 SEG_GAP
  nums = [s.seg_num for s in route.segments]
  last_n = nums[-1] if nums else None
  # the last segment present ended cleanly with endOfSegment: loggerd had already started the next one
  continued = any(st.seg_num == last_n and st.end_type == 'endOfSegment' for st in stats)
  evd = {'present': nums, 'missing': route.missing, 'route_continues_after': last_n if continued else None}
  if route.missing:
    checks.append(Check('SEG_GAP', Status.FAIL, f'segments missing: {route.missing}', 'route', evd,
                        caveat=('A deleted segment, or deleter rotation (oldest removed first), can explain gaps at the start; ' +
                                'the deleter also skips bookmarked (preserved) segments, which can leave gaps after them.')))
  elif nums and nums[0] != 0:
    checks.append(Check('SEG_GAP', Status.WARN, f'route starts at segment {nums[0]}', 'route', evd,
                        caveat='Deleter rotation removes the oldest segments first, or only part of the route was copied (an excerpt, ' +
                               'such as a published dataset segment); ask for the earlier segments.'))
  elif continued:
    checks.append(Check('SEG_GAP', Status.WARN, f'segment {last_n} ends with endOfSegment: the route continued, later segments are not here',
                        'route', evd, caveat='An incomplete copy or upload explains this; ask for the later segments.'))
  else:
    checks.append(Check('SEG_GAP', Status.PASS, f'{len(nums)} consecutive segments', 'route', evd))
  if continued and (route.missing or (nums and nums[0] != 0)):
    checks[-1].summary += f'; segment {last_n} ends with endOfSegment, so later segments are not here either'
  # 2 LOCK_PRESENT
  for seg in route.segments:
    if seg.locks:
      checks.append(Check('LOCK_PRESENT', Status.WARN, f'lock file(s): {", ".join(os.path.basename(x) for x in seg.locks)}',
                          f'seg {seg.seg_num}', {'locks': [os.path.basename(x) for x in seg.locks]},
                          caveat='The log was still being written; normal only for the newest segment of an unclean shutdown.'))
    else:
      checks.append(Check('LOCK_PRESENT', Status.PASS, 'no lock files', f'seg {seg.seg_num}'))
  if not stats:
    checks.append(Check('LOG_TRUNCATED', Status.FAIL, 'no rlog or qlog files found', 'route'))
  else:
    logged = {st.seg_num for st in stats}
    for seg in route.segments:
      if seg.seg_num not in logged:
        checks.append(Check('LOG_TRUNCATED', Status.FAIL, 'no rlog or qlog in this segment; its files cannot be checked',
                            f'seg {seg.seg_num}', {'files': sorted(seg.files)},
                            caveat='loggerd creates rlog and qlog first in every segment; an incomplete copy also explains this.'))
  # 3-6
  checks += _check_logs(route, stats)
  # 7
  if stats:
    checks.append(_check_init(stats))
  # 8, 9, 10
  checks += _check_cross_seg(route, stats)
  checks += _check_durations(route, stats)
  checks += _check_service_gaps(stats)
  # 11
  enc = _check_encode(streams, stats)
  checks += enc or [Check('ENCODE_CONTINUITY', Status.SKIP, 'no EncodeIdx in the logs', 'route')]
  # 12-16
  init = next((s.init for s in sorted(stats, key=lambda s: (s.seg_num, not s.primary)) if s.init is not None), None)
  device_type = init.device_type if init else None
  checks += _video_checks(route, streams, device_type, no_video, frozenset(s.seg_num for s in stats if s.primary and s.legacy))
  # 17
  # each stream's fix status is resolved first: a stream that never logged its fix flag (2018 u-blox, Android) is judged
  # by evidence, so comma2k19 uses its 10 Hz u-blox fixes rather than the 1 Hz Android ones
  streams.gps = {svc: gnss.apply_fix_evidence(sorted(fx, key=lambda f: f.mono_s)) for svc, fx in streams.gps.items()}
  best = gnss.choose_service(streams.gps)
  checks.append(_check_suspend(stats, best))
  # 18
  checks.append(_check_inventory(route, files, stats, streams, best, init))

  inputs = [{'path': f['relpath'], 'role': f['role'], 'bytes': f['bytes'], 'sha256': f['sha256']}
            for n in sorted(files) for f in files[n]]
  p = {'prefer': prefer, 'route_id': route.route_id, 'video_checks': not no_video, 'hashed': do_hash, 'thresholds': dict(THRESHOLDS)}
  p.update(params or {})
  rep = Report(TOOL, TOOLKIT_VERSION, p, inputs, checks, list(LIMITATIONS), ev.utc_now_iso(),
               extra={'provenance': provenance(init), 'log_kinds': sorted({s.kind for s in stats})})
  return Analysis(route, rep, stats, files, init, streams)


def summary_by_check(checks: list[Check]) -> dict[str, str]:
  out: dict[str, Status] = {}
  for c in checks:
    if c.check_id not in out or _RANK[c.status] > _RANK[out[c.check_id]]:
      out[c.check_id] = c.status
  return {k: str(v) for k, v in out.items()}


def report_digest(report_dict: dict) -> str:
  """sha256 of the report's canonical JSON without generated_utc, so identical evidence gives an identical digest."""
  d = {k: v for k, v in report_dict.items() if k != 'generated_utc'}
  return hashlib.sha256(ev.canonical_json(d)).hexdigest()


# ---------------------------------------------------------------- manifest

def build_manifest(a: Analysis, base: str, case_id: str, operator: str, include_identifiers: bool, salt: bytes | None,
                   report_sha256: str, sealed_utc: str) -> dict:
  by_seg = {s.seg_num: {} for s in a.route.segments}
  for st in a.stats:
    by_seg[st.seg_num][st.kind] = st
  segs = []
  for seg in a.route.segments:
    ks = by_seg[seg.seg_num]
    main = ks.get('rlog') or ks.get('qlog')
    segs.append({
      'seg_num': seg.seg_num, 'dir': os.path.relpath(seg.path, base) if seg.path else None, 'lock_present': bool(seg.locks),
      'start_sentinel': main.start_type if main else None, 'end_sentinel': main.end_type if main else None,
      'events_parsed': {k: (ks[k].read.events_parsed if k in ks else None) for k in ('rlog', 'qlog')},
      'files': a.files[seg.seg_num],
    })
  dongle = a.init.dongle_id if a.init else ''
  dongle_source = 'initData' if dongle else None
  if not dongle:
    # logs without initData (2018 format): the dongle id is known only from the connect folder name '<dongle>|<route>',
    # which anyone can rename, so the manifest says where it came from
    dongle = next((s.dongle_hint for s in a.route.segments if s.dongle_hint), '') or ''
    dongle_source = 'folder name (not in the logs)' if dongle else None
  m = {
    'schema': MANIFEST_SCHEMA, 'tool': TOOL, 'tool_version': TOOLKIT_VERSION, 'hash_alg': 'sha256', 'case_id': case_id,
    'sealed_utc': sealed_utc, 'operator': operator, 'route_id': a.route.route_id,
    'segments': segs, 'missing_segments': a.route.missing, 'provenance': provenance(a.init),
    'integrity_summary': summary_by_check(a.report.checks), 'report_sha256': report_sha256,
    'report_digest_excludes': ['generated_utc'], 'dongle_id_source': dongle_source,
  }
  if include_identifiers:
    m['dongle_id'] = dongle
  else:
    m['dongle_id_hash'] = ev.salted_hash(dongle, salt) if (dongle and salt) else None
  return m


# ---------------------------------------------------------------- commands

def _resolve(root: str, route_id: str | None) -> segments.RouteFiles:
  if not os.path.exists(root):
    raise UsageError(f'{root}: no such file or directory')
  try:
    return segments.resolve_inputs([root], route_id)
  except ValueError as e:
    raise UsageError(str(e)) from e


def _check_out_path(path: str | None, route: segments.RouteFiles) -> None:
  """inventory is read-only on the evidence: refuse report paths inside a segment folder or in a missing folder."""
  if not path:
    return
  ap = os.path.abspath(path)
  parent = os.path.dirname(ap)
  if not os.path.isdir(parent):
    raise UsageError(f'{path}: folder {parent} does not exist')
  for seg in route.segments:
    if seg.path and (ap == os.path.abspath(seg.path) or ap.startswith(os.path.abspath(seg.path) + os.sep)):
      raise UsageError(f'{path} is inside segment folder {seg.path}; inventory never writes into the evidence')
    if ap in (os.path.abspath(p) for p in seg.files.values()):
      raise UsageError(f'{path} would overwrite evidence file {path}')


def cmd_inventory(args) -> int:
  route = _resolve(args.root, args.route)
  _check_out_path(args.json, route)
  _check_out_path(args.md, route)
  a = analyze(route, route.root, args.prefer, not args.no_hash, args.no_video, {'command': 'inventory'})
  if args.json:
    a.report.to_json(args.json)
  if args.md:
    with open(args.md, 'w', encoding='utf-8') as f:
      f.write(a.report.to_markdown())
  print(a.report.to_console())
  return a.report.exit_code()


def cmd_seal(args) -> int:
  out_dir = os.path.abspath(args.out or args.root)
  if os.path.exists(os.path.join(out_dir, MANIFEST)):
    raise UsageError(f'{os.path.join(out_dir, MANIFEST)} already exists; this folder is sealed (run verify)')
  try:
    has_entries = bool(ev.Ledger(os.path.join(out_dir, CUSTODY)).entries())
  except (json.JSONDecodeError, UnicodeDecodeError):
    has_entries = True
  if has_entries:
    raise UsageError(f'{os.path.join(out_dir, CUSTODY)} already exists with content; seal must be the first ledger entry')
  route = _resolve(args.root, args.route)
  os.makedirs(out_dir, exist_ok=True)
  a = analyze(route, out_dir, 'rlog', True, args.no_video, {'command': 'seal'})
  sealed = ev.utc_now_iso()
  rep_path = os.path.join(out_dir, REPORT)
  a.report.generated_utc = sealed
  a.report.to_json(rep_path)
  with open(rep_path, encoding='utf-8') as f:
    rdig = report_digest(json.load(f))
  salt = None if args.include_identifiers else ev.load_or_create_salt(args.salt_file or os.path.join(out_dir, SALT))
  man = build_manifest(a, out_dir, args.case, args.operator, args.include_identifiers, salt, rdig, sealed)
  man_path = os.path.join(out_dir, MANIFEST)
  ev.write_canonical(man_path, man)
  digest = ev.sha256_file(man_path)   # hash of the file as written (with its trailing newline), so `sha256sum -c` works
  tmp = os.path.join(out_dir, MANIFEST_SHA + '.tmp')
  with open(tmp, 'w', encoding='utf-8') as f:
    f.write(f'{digest}  {MANIFEST}\n')
  os.replace(tmp, os.path.join(out_dir, MANIFEST_SHA))
  ev.Ledger(os.path.join(out_dir, CUSTODY)).append(args.operator, 'seal', [], [man_path, rep_path], TOOL,
                                                   extra={'manifest_sha256': digest, 'case_id': args.case})
  print(a.report.to_console())
  if not args.include_identifiers:
    data = b''
    for p in (man_path, rep_path):
      with open(p, 'rb') as f:
        data += f.read().lower()
    leaks = [i for i in privacy.collect_identifiers(a.init, None, a.route) if i.lower().encode() in data]
    if leaks:
      print((f'\nNOTE: {len(leaks)} device identifier(s) appear in file or folder names listed in the manifest or report ' +
             '(for example the connect layout "<dongle>|<route>"); rename copies before sharing them.'), file=sys.stderr)
  print(f'\nSealed {len(route.segments)} segments into {man_path}')
  print(f'MANIFEST sha256: {digest}')
  print(DIGEST_ADVICE)
  return a.report.exit_code()


def verify_dir(d: str) -> tuple[list[str], list[str], dict | None]:
  """Returns (failures, info lines, manifest)."""
  fails: list[str] = []
  info: list[str] = []
  man_path = os.path.join(d, MANIFEST)
  if not os.path.isfile(man_path):
    return [f'MISSING: {MANIFEST} (folder not sealed)'], info, None
  digest = ev.sha256_file(man_path)
  sha_path = os.path.join(d, MANIFEST_SHA)
  if not os.path.isfile(sha_path):
    fails.append(f'MISSING: {MANIFEST_SHA}')
  else:
    with open(sha_path, encoding='utf-8') as f:
      want = f.read().split()
    if not want or want[0] != digest:
      fails.append(f'MANIFEST CHANGED: {MANIFEST} sha256 {digest} != {MANIFEST_SHA} {want[0] if want else "(empty)"}')
  try:
    with open(man_path, encoding='utf-8') as f:
      man = json.load(f)
  except (json.JSONDecodeError, UnicodeDecodeError) as e:
    return fails + [f'MANIFEST UNREADABLE: {e}'], info, None
  if not isinstance(man, dict) or not isinstance(man.get('segments'), list):
    return fails + [f'MANIFEST MALFORMED: not an {MANIFEST_SCHEMA} object with a segments list'], info, None
  if man.get('schema') != MANIFEST_SCHEMA:
    fails.append(f'MANIFEST SCHEMA: {man.get("schema")!r}, expected {MANIFEST_SCHEMA!r}')
  n_files = 0
  for seg in man['segments']:
    if not isinstance(seg, dict) or not isinstance(seg.get('files', []), list):
      fails.append(f'MANIFEST MALFORMED: segment entry {seg!r:.80}')
      continue
    sn = seg.get('seg_num')
    listed = set()
    for fe in seg.get('files', []):
      rel = fe.get('relpath') if isinstance(fe, dict) else None
      if not isinstance(rel, str) or not rel:
        fails.append(f'MANIFEST MALFORMED: seg {sn} file entry {fe!r:.80}')
        continue
      listed.add(os.path.normpath(rel))
      p = os.path.join(d, rel)
      n_files += 1
      if not os.path.isfile(p):
        fails.append(f'MISSING: seg {sn} {rel}')
        continue
      size = os.path.getsize(p)
      h = ev.sha256_file(p)
      if h != fe.get('sha256'):
        fails.append(f'MODIFIED: seg {sn} {rel} (sha256 {h}, sealed {fe.get("sha256")}; bytes {size}, sealed {fe.get("bytes")})')
    sdir = seg.get('dir')
    if isinstance(sdir, str):
      ap = os.path.join(d, sdir)
      if not os.path.isdir(ap):
        fails.append(f'MISSING: seg {sn} directory {sdir}')
        continue
      own = os.path.abspath(ap) == os.path.abspath(d)
      for dirpath, dirnames, filenames in os.walk(ap):
        dirnames.sort()
        for fn in sorted(filenames):
          if own and dirpath == ap and (fn in OWN_FILES or fn.endswith('.tmp')):
            continue
          rel = os.path.normpath(os.path.relpath(os.path.join(dirpath, fn), d))
          if rel not in listed:
            fails.append(f'EXTRA: seg {sn} {rel} (not in the manifest)')
  info.append(f'{n_files} files in {len(man.get("segments", []))} segments checked')
  rep_path = os.path.join(d, REPORT)
  if not os.path.isfile(rep_path):
    fails.append(f'MISSING: {REPORT}')
  else:
    try:
      with open(rep_path, encoding='utf-8') as f:
        rdict = json.load(f)
      rd = report_digest(rdict) if isinstance(rdict, dict) else None
      if rd != man.get('report_sha256'):
        fails.append(f'MODIFIED: {REPORT} (content digest {rd}, sealed {man.get("report_sha256")})')
      elif rdict.get('generated_utc') != man.get('sealed_utc'):
        # generated_utc is outside report_sha256 (for determinism), so tie it to the manifest here
        fails.append(f'MODIFIED: {REPORT} generated_utc {rdict.get("generated_utc")!r} != manifest sealed_utc {man.get("sealed_utc")!r}')
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
      fails.append(f'MODIFIED: {REPORT} unreadable ({e})')
  led = ev.Ledger(os.path.join(d, CUSTODY))
  if not os.path.isfile(led.path):
    fails.append(f'MISSING: {CUSTODY}')
  else:
    ok, bad, msg = led.verify()
    if not ok:
      fails.append(f'LEDGER BROKEN at seq {bad}: {msg}' if bad is not None else f'LEDGER BROKEN: {msg}')
    else:
      ents = led.entries()
      info.append(f'ledger: {msg}')
      if not ents:
        fails.append('LEDGER: empty, expected a seal entry')
      else:
        e0 = ents[0]
        if e0.get('action') != 'seal':
          fails.append(f'LEDGER: entry 0 action is {e0.get("action")!r}, expected "seal"')
        if (e0.get('extra') or {}).get('manifest_sha256') != digest:
          fails.append(f'LEDGER: entry 0 manifest_sha256 {(e0.get("extra") or {}).get("manifest_sha256")} != current {digest}')
        for o in e0.get('outputs') or []:
          op = o.get('path') if isinstance(o, dict) else None
          if op not in (MANIFEST, REPORT):
            continue
          cur = ev.sha256_file(os.path.join(d, op)) if os.path.isfile(os.path.join(d, op)) else None
          if cur != o.get('sha256'):
            fails.append(f'LEDGER: entry 0 recorded {op} sha256 {o.get("sha256")}, current {cur}')
        for e in ents[1:]:
          info.append(f'  seq {e.get("seq")} {e.get("utc")} {e.get("operator")}: {e.get("action")} {e.get("note", "")}'.rstrip())
  info.append(f'MANIFEST sha256: {digest}')
  return fails, info, man


def cmd_verify(args) -> int:
  if not os.path.isdir(args.dir):
    raise UsageError(f'{args.dir}: not a directory')
  fails, info, man = verify_dir(args.dir)
  for line in info:
    print(line)
  if fails:
    print(f'FAILED: {len(fails)} problem(s)')
    for f in fails:
      print(f'  {f}')
    return 2
  print(f'VERIFIED: files unchanged since sealing at {man.get("sealed_utc") if man else "?"}')
  print('The sealing time is self-asserted; only a manifest digest published or held by a third party fixes it in time.')
  return 0


def cmd_log(args) -> int:
  d = os.path.abspath(args.dir)
  if not os.path.isfile(os.path.join(d, MANIFEST)):
    raise UsageError(f'{d} is not sealed (no {MANIFEST}); run seal first')
  led = ev.Ledger(os.path.join(d, CUSTODY))
  ok, bad, msg = led.verify()
  if not ok and bad is None:
    raise UsageError(f'{led.path} cannot be read ({msg}); not appending to it')
  if not ok:
    print(f'WARNING: ledger already broken at seq {bad}: {msg}', file=sys.stderr)
  for p in list(args.inputs) + list(args.outputs):
    if not os.path.isfile(p):
      print(f'WARNING: {p} is not a file; recorded without a hash', file=sys.stderr)
  e = led.append(args.operator, args.action, args.inputs, args.outputs, TOOL, note=args.note or '')
  print(f'logged seq {e["seq"]} ({e["action"]}) entry sha256 {e["entry_sha256"]}')
  return 0


class _Parser(argparse.ArgumentParser):
  def error(self, message):
    self.print_usage(sys.stderr)
    print(f'{self.prog}: error: {message}', file=sys.stderr)
    raise SystemExit(EX_USAGE)


def build_parser() -> argparse.ArgumentParser:
  p = _Parser(prog='evidence.py', description='Inventory, integrity-check, seal and verify a copied openpilot drive.')
  sub = p.add_subparsers(dest='cmd', required=True, parser_class=_Parser)
  i = sub.add_parser('inventory', help='read-only integrity report')
  i.add_argument('root')
  i.add_argument('--route')
  i.add_argument('--prefer', choices=('rlog', 'qlog'), default='rlog')
  i.add_argument('--json')
  i.add_argument('--md')
  i.add_argument('--no-hash', action='store_true')
  i.add_argument('--no-video', action='store_true')
  s = sub.add_parser('seal', help='hash into MANIFEST.json and start the custody ledger')
  s.add_argument('root')
  s.add_argument('--case', required=True)
  s.add_argument('--operator', required=True)
  s.add_argument('--route')
  s.add_argument('--out', help='output folder (default ROOT)')
  s.add_argument('--include-identifiers', action='store_true', help='store the raw dongle id instead of a salted hash')
  s.add_argument('--salt-file', help='default OUT/.osint_salt')
  s.add_argument('--no-video', action='store_true')
  v = sub.add_parser('verify', help='recompute hashes and the ledger chain')
  v.add_argument('dir')
  lg = sub.add_parser('log', help='append a custody ledger entry')
  lg.add_argument('dir')
  lg.add_argument('--operator', required=True)
  lg.add_argument('--action', required=True)
  lg.add_argument('--inputs', nargs='*', default=[])
  lg.add_argument('--outputs', nargs='*', default=[])
  lg.add_argument('--note', default='')
  return p


def main(argv: list[str] | None = None) -> int:
  try:
    args = build_parser().parse_args(argv)
  except SystemExit as e:
    return int(e.code) if isinstance(e.code, int) else EX_USAGE
  try:
    return {'inventory': cmd_inventory, 'seal': cmd_seal, 'verify': cmd_verify, 'log': cmd_log}[args.cmd](args)
  except UsageError as e:
    print(f'evidence.py: error: {e}', file=sys.stderr)
    return EX_USAGE


if __name__ == '__main__':
  sys.exit(main())
