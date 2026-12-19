"""Strict log reading and extraction into plain dataclasses.

Unlike openpilot.tools.lib.logreader.LogReader, read_log() never hides damage: a
truncated zstd frame, a bad bz2 stream or a partial capnp message is reported in
ReadResult (decompress_complete / parse_complete / truncated) and every event
parsed before the damage is kept. logMonoTime is never dropped.

Time bases: C++ publishers (EncodeIdx, camera states) stamp CLOCK_BOOTTIME and
Python publishers (GPS, clocks) stamp CLOCK_MONOTONIC. They are equal unless the
device suspended during the drive.

Device frame: x forward, y right, z down. A turn to the right (heading
increasing) is therefore a POSITIVE z angular rate. Every module in this toolkit
uses that convention. CarSample.yaw_rate is carState.yawRate as logged (vehicle
convention, positive = left, and often unpopulated).

Legacy logs (2018-era EON, e.g. comma2k19) differ from current ones, and load_drive handles them:
- no initData and no sentinels; IMU in sensorEventsDEPRECATED (Android sensors, same axes as the current
  accelerometer/gyroscope services: checked on comma2k19, where gyro z = -v[0] tracks -carState.yawRate with
  correlation 0.70 and accel x = -v[2] tracks GNSS dv/dt with correlation 0.82);
- u-blox GPS without hasFix/flags (judged by evidence, see gnss.apply_fix_evidence) and Android GPS;
- one EncodeIdx service carrying several encoders (fullHEVC road, frontDEPRECATED driver, fullLosslessClip),
  every road entry logged twice, with timestampSof/Eof, flags and len all 0. Exact duplicates are dropped
  (counted in Drive.encode_duplicates), backward logMonoTime steps are judged per (service, encoder type),
  and the frame's camera-state timestamps are attached (EncodeEntry.cam_ts_sof / cam_ts_eof) so frames can
  still be timed (frames.build_frame_table).
SegmentData.legacy marks such segments and Drive.notes says what was handled.
"""
import bz2
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

import capnp
import zstandard

from openpilot.cereal import log
from openpilot.tools.osint.common.gnss import GpsFix, normalize
from openpilot.tools.osint.common.gnss import apply_fix_evidence as gnss_apply_fix_evidence
from openpilot.tools.osint.common.gnss import choose_service as gnss_choose_service
from openpilot.tools.osint.common.segments import RouteFiles

CHUNK = 1 << 20
ZSTD_MAGIC = b'\x28\xb5\x2f\xfd'
BZ2_MAGIC = b'BZh'
ENCODE_SERVICES = ('narrowRoadEncodeIdx', 'wideRoadEncodeIdx', 'cabinEncodeIdx', 'qNarrowRoadEncodeIdx')
# the camera whose frame ids an EncodeIdx service indexes, and the encoder types that belong to that camera's video
ENCODE_CAMERA_STATE = {'narrowRoadEncodeIdx': 'narrowRoadCameraState', 'qNarrowRoadEncodeIdx': 'narrowRoadCameraState',
                       'wideRoadEncodeIdx': 'wideRoadCameraState', 'cabinEncodeIdx': 'cabinCameraState'}
ENCODE_VIDEO_TYPES = {'narrowRoadEncodeIdx': ('fullHEVC',), 'qNarrowRoadEncodeIdx': ('qcameraH264',),
                      'wideRoadEncodeIdx': ('fullHEVC',), 'cabinEncodeIdx': ('fullHEVC', 'frontDEPRECATED')}
CAMERA_STATE_SERVICES = ('narrowRoadCameraState', 'wideRoadCameraState', 'cabinCameraState')
LEGACY_MARKERS = frozenset({'sensorEventsDEPRECATED', 'model', 'liveMpcDEPRECATED', 'pandaStateDEPRECATED', 'gpsNMEADEPRECATED'})
LEGACY_ENCODE_TYPES = frozenset({'frontDEPRECATED', 'fullLosslessClipDEPRECATED', 'bigBoxHEVCDEPRECATED', 'chffrAndroidH264DEPRECATED'})
ALL_EXTRACTORS = frozenset({'gps', 'clocks', 'encode', 'camera', 'calib', 'car', 'vo', 'imu', 'gnss', 'motion', 'bookmarks'})


@dataclass
class ReadResult:
  path: str
  events: list
  bytes_total: int
  bytes_decompressed: int
  compression: str
  decompress_complete: bool
  parse_complete: bool
  parse_error: str | None
  events_parsed: int
  decompress_error: str | None = None
  _dat: bytes = field(default=b'', repr=False)  # buffer the event readers point into

  @property
  def truncated(self) -> bool:
    return not (self.decompress_complete and self.parse_complete) or (self.bytes_total > 0 and self.events_parsed == 0)


def _decompress_zstd(raw: bytes) -> tuple[bytes, bool, str | None]:
  out = []
  data = raw
  complete = False
  err = None
  try:
    while True:
      obj = zstandard.ZstdDecompressor().decompressobj()
      pos = 0
      while pos < len(data) and not obj.eof:
        out.append(obj.decompress(data[pos:pos + CHUNK]))
        pos += CHUNK
      complete = obj.eof
      if obj.eof and obj.unused_data:
        # multi-frame: the rest after this frame (unused_data covers only the last fed chunk)
        data = obj.unused_data + data[pos:]
        continue
      if obj.eof and pos < len(data):
        data = data[pos:]
        continue
      break
  except zstandard.ZstdError as e:
    complete = False
    err = f'zstd: {e}'
  return b''.join(out), complete, err


def _decompress_bz2(raw: bytes) -> tuple[bytes, bool, str | None]:
  out = []
  data = raw
  complete = False
  err = None
  try:
    while True:
      obj = bz2.BZ2Decompressor()
      pos = 0
      while pos < len(data) and not obj.eof:
        out.append(obj.decompress(data[pos:pos + CHUNK]))
        pos += CHUNK
      complete = obj.eof
      if obj.eof and (obj.unused_data or pos < len(data)):
        data = obj.unused_data + data[pos:]
        if data.strip(b'\x00'):
          continue
      break
  except (OSError, ValueError, EOFError) as e:
    complete = False
    err = f'bz2: {e}'
  return b''.join(out), complete, err


def read_log(path: str) -> ReadResult:
  """Read one log file of any extension; sniff zstd/bz2/raw by magic; report every kind of damage."""
  with open(path, 'rb') as f:
    raw = f.read()
  if raw.startswith(ZSTD_MAGIC):
    comp = 'zstd'
    dat, dcomplete, derr = _decompress_zstd(raw)
  elif raw.startswith(BZ2_MAGIC):
    comp = 'bz2'
    dat, dcomplete, derr = _decompress_bz2(raw)
  else:
    comp, dat, dcomplete, derr = 'raw', raw, True, None

  events = []
  parse_complete = True
  parse_error = None
  if dat:
    try:
      for e in log.Event.read_multiple_bytes(dat):
        events.append(e)
    except (capnp.KjException, ValueError) as e:
      parse_complete = False
      parse_error = str(e).splitlines()[0] if str(e) else type(e).__name__
  return ReadResult(path=path, events=events, bytes_total=len(raw), bytes_decompressed=len(dat), compression=comp,
                    decompress_complete=dcomplete, parse_complete=parse_complete, parse_error=parse_error, events_parsed=len(events),
                    decompress_error=derr, _dat=dat)


def iter_timed(events) -> Iterator[tuple[int, str, object]]:
  """Yield (logMonoTime ns, which, inner struct); events whose which() raises are skipped."""
  for e in events:
    try:
      w = e.which()
      yield int(e.logMonoTime), w, getattr(e, w)
    except (capnp.KjException, AttributeError, ValueError):
      continue


# ---------------------------------------------------------------- dataclasses

@dataclass
class InitInfo:
  dongle_id: str
  device_type: str
  version: str
  git_commit: str
  git_branch: str
  git_remote: str
  dirty: bool
  kernel_version: str
  os_version: str
  wall_time_ns: int
  params: dict[str, bytes]
  commands: dict[str, bytes]
  kernel_args: list[str]
  raw: bytes


@dataclass
class SentinelInfo:
  first_which: str | None = None
  second_which: str | None = None
  start_type: str | None = None
  end_type: str | None = None
  end_signal: int | None = None
  last_which: str | None = None


@dataclass
class EncodeEntry:
  mono: int
  service: str
  frame_id: int
  enc_type: str
  encode_id: int
  segment_num: int
  segment_id: int
  ts_sof: int
  ts_eof: int
  flags: int
  length: int
  log_seg: int
  cam_ts_sof: int = 0  # timestampSof/Eof of the camera state with this frameId (0 if none); used when ts_sof is 0
  cam_ts_eof: int = 0


@dataclass
class ClockSample:
  mono: int
  wall_ns: int
  valid: bool


@dataclass
class CameraFrameState:
  mono: int
  frame_id: int
  ts_sof: int
  ts_eof: int
  sensor: str
  gain: float
  integ_lines: int
  exposure_val_percent: float
  measured_grey_fraction: float
  target_grey_fraction: float


@dataclass
class CalibSample:
  mono: int
  status: str
  rpy: tuple[float, float, float]
  height_m: float | None


@dataclass
class CarSample:
  mono: int
  v_ego: float
  standstill: bool
  yaw_rate: float


@dataclass
class VoSample:
  mono: int
  trans_x: float
  trans_x_std: float
  rot_z: float
  rot_z_std: float


@dataclass
class ImuSample:
  mono: int
  ts: int
  x: float
  y: float
  z: float


@dataclass
class GnssHealth:
  mono: int
  jam_ind: int | None
  agc_cnt: int | None
  a_status: str | None
  cno: list[float]
  source: str


@dataclass
class MotionSample:
  mono: int
  yaw_rate: float
  valid: bool


@dataclass
class SegmentData:
  seg_num: int
  log_path: str
  log_kind: str
  read: ReadResult
  init: InitInfo | None
  sentinels: SentinelInfo
  first_mono: int | None
  last_mono: int | None
  service_counts: dict[str, int]
  mono_backsteps: list[tuple[int, str, float]]
  legacy: bool = False  # 2018-era log format (no initData, deprecated services or multi-encoder EncodeIdx)


@dataclass
class Drive:
  route: RouteFiles
  segments: list[SegmentData] = field(default_factory=list)
  gps: list[GpsFix] = field(default_factory=list)
  gps_service: str | None = None
  clocks: list[ClockSample] = field(default_factory=list)
  encode: dict[str, list[EncodeEntry]] = field(default_factory=dict)
  camera_states: list[CameraFrameState] = field(default_factory=list)
  calib: list[CalibSample] = field(default_factory=list)
  car: list[CarSample] = field(default_factory=list)
  vo: list[VoSample] = field(default_factory=list)
  accel: list[ImuSample] = field(default_factory=list)
  gyro: list[ImuSample] = field(default_factory=list)
  gnss_health: list[GnssHealth] = field(default_factory=list)
  motion: list[MotionSample] = field(default_factory=list)
  bookmarks: list[int] = field(default_factory=list)
  car_vin: str | None = None
  device_type: str | None = None
  sensor: str | None = None
  log_kinds: set[str] = field(default_factory=set)
  gps_by_service: dict[str, list[GpsFix]] = field(default_factory=dict)  # every GPS stream, fix status resolved
  encode_duplicates: dict[str, int] = field(default_factory=dict)  # exact duplicate EncodeIdx events dropped
  notes: list[str] = field(default_factory=list)  # how legacy or unusual data was interpreted

  @property
  def gps_fix_basis(self) -> str | None:
    """'flag' if the chosen GPS stream logged its fix flag, 'evidence' if fixes were judged by evidence."""
    return self.gps[0].fix_basis if self.gps else None

  @property
  def init(self) -> InitInfo | None:
    """First initData seen in the drive (convenience)."""
    for s in self.segments:
      if s.init is not None:
        return s.init
    return None


# ---------------------------------------------------------------- extraction

def init_info(i) -> InitInfo:
  """Build InitInfo from an initData reader."""
  def _map(m):
    try:
      return {str(e.key): bytes(e.value) for e in m.entries}
    except Exception:
      return {}
  return InitInfo(
    dongle_id=str(i.dongleId), device_type=str(i.deviceType), version=str(i.version), git_commit=str(i.gitCommit),
    git_branch=str(i.gitBranch), git_remote=str(i.gitRemote), dirty=bool(i.dirty), kernel_version=str(i.kernelVersion),
    os_version=str(i.osVersion), wall_time_ns=int(i.wallTimeNanos), params=_map(i.params), commands=_map(i.commands),
    kernel_args=[str(a) for a in i.kernelArgs], raw=i.as_builder().to_bytes(),
  )


def _device_vec(v) -> tuple[float, float, float]:
  # selfdrive/locationd/locationd.py: meas = [-v[2], -v[1], -v[0]]
  return -float(v[2]), -float(v[1]), -float(v[0])


def _legacy_imu(e_mono: int, events, accel: list, gyro: dict[str, list]) -> None:
  """IMU samples from a 2018 sensorEventsDEPRECATED list into accel and gyro['uncal'] / gyro['cal']. gyroUncalibrated
  has Android's own bias estimate in v[3:6], which is removed (the raw z bias was 3.9 deg/s on comma2k19)."""
  for x in events:
    w = x.which()
    if w == 'acceleration':
      v = list(x.acceleration.v)
      if len(v) >= 3:
        accel.append(ImuSample(e_mono, int(x.timestamp), *_device_vec(v)))
    elif w in ('gyroUncalibrated', 'gyro'):
      v = list(getattr(x, w).v)
      if len(v) >= 6:
        v = [v[0] - v[3], v[1] - v[4], v[2] - v[5]]
      if len(v) >= 3:
        gyro['uncal' if w == 'gyroUncalibrated' else 'cal'].append(ImuSample(e_mono, int(x.timestamp), *_device_vec(v)))


def _qcom_cno(x: int) -> float:
  # qcomgpsd carrierNoise is believed to be in 0.01 dB-Hz; values that are already plausible dB-Hz are kept
  return x / 100.0 if x > 100 else float(x)


def load_drive(route: RouteFiles, prefer: str = 'rlog', services: set[str] | None = None, keep_events: bool = False) -> Drive:
  """Read every segment of a route (one at a time) and extract the requested streams into a Drive."""
  want = set(ALL_EXTRACTORS) if services is None else set(services)
  drive = Drive(route=route)
  gps_by_service: dict[str, list[GpsFix]] = {'gpsLocationExternal': [], 'gpsLocation': []}
  sensor_seen: str | None = None
  cam_ts: dict[str, dict[int, tuple[int, int]]] = {s: {} for s in CAMERA_STATE_SERVICES}
  enc_seen: set[tuple] = set()
  legacy_accel: list[ImuSample] = []
  legacy_gyro: dict[str, list[ImuSample]] = {'uncal': [], 'cal': []}

  for seg_num, path in route.log_paths(prefer):
    seg_files = route.segment(seg_num)
    kind = 'rlog'
    if seg_files is not None:
      for k in ('rlog', 'qlog'):
        if seg_files.files.get(k) == path:
          kind = k
    drive.log_kinds.add(kind)
    rr = read_log(path)
    counts: Counter = Counter()
    last_by_service: dict[str, int] = {}
    backsteps: list[tuple[int, str, float]] = []
    sent = SentinelInfo()
    init: InitInfo | None = None
    first_mono = last_mono = None
    whichs: list[str] = []
    seg_legacy = False

    for idx, e in enumerate(rr.events):
      try:
        w = e.which()
        mono = int(e.logMonoTime)
      except (capnp.KjException, ValueError):
        continue
      whichs.append(w)
      counts[w] += 1
      first_mono = mono if first_mono is None else min(first_mono, mono)
      last_mono = mono if last_mono is None else max(last_mono, mono)
      # each encoder publishes in order; legacy logs interleave several encoders in one EncodeIdx service
      stream = w
      if w in ENCODE_SERVICES:
        try:
          etype = str(getattr(e, w).type)
        except (capnp.KjException, AttributeError, ValueError):
          etype = ''
        stream = f'{w}/{etype}'
        if etype in LEGACY_ENCODE_TYPES:
          seg_legacy = True
      elif w in LEGACY_MARKERS:
        seg_legacy = True
      prev = last_by_service.get(stream)
      if prev is not None and mono < prev:
        backsteps.append((idx, w, (prev - mono) / 1e9))
      last_by_service[stream] = mono

      try:
        m = getattr(e, w)
        if w == 'initData':
          if init is None:
            init = init_info(m)
        elif w == 'sentinel':
          if idx < 3 and sent.start_type is None:
            sent.start_type = str(m.type)
        elif w in ('gpsLocationExternal', 'gpsLocation'):
          if 'gps' in want:
            gps_by_service[w].append(normalize(w, mono, m))
        elif w == 'clocks':
          if 'clocks' in want:
            drive.clocks.append(ClockSample(mono, int(m.wallTimeNanos), bool(e.valid)))
        elif w in ENCODE_SERVICES:
          if 'encode' in want:
            ent = EncodeEntry(mono, w, int(m.frameId), str(m.type), int(m.encodeId), int(m.segmentNum), int(m.segmentId),
                              int(m.timestampSof), int(m.timestampEof), int(m.flags), int(m.len), seg_num)
            key = (seg_num, mono, w, ent.enc_type, ent.encode_id, ent.frame_id, ent.segment_id, ent.segment_num)
            if key in enc_seen:
              drive.encode_duplicates[w] = drive.encode_duplicates.get(w, 0) + 1
            else:
              enc_seen.add(key)
              drive.encode.setdefault(w, []).append(ent)
        elif w in CAMERA_STATE_SERVICES:
          if 'encode' in want:
            cam_ts[w][int(m.frameId)] = (int(m.timestampSof), int(m.timestampEof))
          if w == 'narrowRoadCameraState':
            s = str(m.sensor)
            if sensor_seen is None and s != 'unknown':
              sensor_seen = s
            if 'camera' in want:
              drive.camera_states.append(CameraFrameState(
                mono, int(m.frameId), int(m.timestampSof), int(m.timestampEof), s, float(m.gain), int(m.integLines),
                float(m.exposureValPercent), float(m.measuredGreyFraction), float(m.targetGreyFraction)))
        elif w == 'extrinsicsCalibration' or w == 'liveCalibration':
          if 'calib' in want:
            rpy = list(m.rpyCalib)
            h = list(m.height) if hasattr(m, 'height') else []
            if len(rpy) >= 3:
              drive.calib.append(CalibSample(mono, str(m.calStatus), (float(rpy[0]), float(rpy[1]), float(rpy[2])),
                                             float(h[0]) if h else None))
        elif w == 'carState':
          if 'car' in want:
            drive.car.append(CarSample(mono, float(m.vEgo), bool(m.standstill), float(m.yawRate)))
        elif w == 'carParams':
          vin = str(m.carVin)
          if vin and drive.car_vin is None:
            drive.car_vin = vin
        elif w == 'cameraOdometry':
          if 'vo' in want:
            t, ts, r, rs = list(m.trans), list(m.transStd), list(m.rot), list(m.rotStd)
            if min(len(t), len(ts), len(r), len(rs)) >= 3:
              drive.vo.append(VoSample(mono, float(t[0]), float(ts[0]), float(r[2]), float(rs[2])))
        elif w == 'accelerometer':
          if 'imu' in want and m.which() == 'acceleration' and str(m.source) != 'bmx055':
            x, y, z = _device_vec(m.acceleration.v)
            drive.accel.append(ImuSample(mono, int(m.timestamp), x, y, z))
        elif w == 'gyroscope':
          if 'imu' in want and m.which() == 'gyroUncalibrated' and str(m.source) != 'bmx055':
            x, y, z = _device_vec(m.gyroUncalibrated.v)
            drive.gyro.append(ImuSample(mono, int(m.timestamp), x, y, z))
        elif w == 'sensorEventsDEPRECATED':
          if 'imu' in want:
            _legacy_imu(mono, m, legacy_accel, legacy_gyro)
        elif w == 'ubloxGnss':
          if 'gnss' in want:
            uw = m.which()
            if uw == 'hwStatus':
              hs = m.hwStatus
              drive.gnss_health.append(GnssHealth(mono, int(hs.jamInd), int(hs.agcCnt), str(hs.aStatus), [], 'ublox'))
            elif uw == 'satReport':
              drive.gnss_health.append(GnssHealth(mono, None, None, None, [float(s.cno) for s in m.satReport.svs], 'ublox'))
            elif uw == 'measurementReport':
              # RXM-RAWX: one C/N0 per tracked signal; the only u-blox signal strength in 2018 logs and current ubloxd
              cno = [float(x.cno) for x in m.measurementReport.measurements]
              if cno:
                drive.gnss_health.append(GnssHealth(mono, None, None, None, cno, 'ublox'))
        elif w == 'qcomGnss':
          if 'gnss' in want and m.which() == 'measurementReport':
            drive.gnss_health.append(GnssHealth(mono, None, None, None,
                                                [_qcom_cno(int(s.carrierNoise)) for s in m.measurementReport.sv], 'qcom'))
        elif w == 'deviceMotion':
          if 'motion' in want:
            av = m.angularVelocityDevice
            drive.motion.append(MotionSample(mono, float(av.z), bool(av.valid)))
        elif w in ('userBookmark', 'bookmarkButton'):
          if 'bookmarks' in want:
            drive.bookmarks.append(mono)
        elif w == 'deviceState':
          pass
      except (capnp.KjException, AttributeError, ValueError, IndexError):
        continue

    if whichs:
      sent.first_which = whichs[0]
      sent.second_which = whichs[1] if len(whichs) > 1 else None
      sent.last_which = whichs[-1]
      if whichs[-1] == 'sentinel':
        try:
          last = rr.events[-1].sentinel
          sent.end_type = str(last.type)
          sent.end_signal = int(last.signal)
        except (capnp.KjException, IndexError):
          pass
    if init is not None and drive.device_type is None:
      drive.device_type = init.device_type
    if not keep_events:
      rr.events = []
      rr._dat = b''
    seg_legacy = seg_legacy or (init is None and bool(whichs) and counts.get('sensorEventsDEPRECATED', 0) > 0)
    drive.segments.append(SegmentData(seg_num, path, kind, rr, init, sent, first_mono, last_mono, dict(counts), backsteps,
                                      seg_legacy))

  # resolve each GPS stream's fix status (evidence when the fix flag was never logged), then pick a stream
  resolved = {svc: gnss_apply_fix_evidence(sorted(fx, key=lambda f: f.mono_s)) for svc, fx in gps_by_service.items() if fx}
  drive.gps_by_service = resolved
  best = gnss_choose_service(resolved)
  if best is not None:
    drive.gps = resolved[best]
    drive.gps_service = best
    if drive.gps_fix_basis == 'evidence':
      n = sum(1 for f in drive.gps if f.has_fix)
      drive.notes.append(f'{best} ({drive.gps[0].source}) never logged its fix flag: {n} of {len(drive.gps)} fixes judged as ' +
                         'fixes by accuracy, satellite count and agreement with neighbours (gnss.apply_fix_evidence)')
  for k in drive.encode:
    drive.encode[k].sort(key=lambda x: x.mono)
    types = ENCODE_VIDEO_TYPES.get(k, ())
    ts_map = cam_ts.get(ENCODE_CAMERA_STATE.get(k, ''), {})
    for x in drive.encode[k]:
      if x.enc_type in types and x.frame_id in ts_map:
        x.cam_ts_sof, x.cam_ts_eof = ts_map[x.frame_id]
  for k, n in drive.encode_duplicates.items():
    drive.notes.append(f'{k}: {n} exact duplicate EncodeIdx events dropped (the 2018 logger wrote each EncodeIdx event twice)')
  multi = {k: sorted({x.enc_type for x in v}) for k, v in drive.encode.items() if len({x.enc_type for x in v}) > 1}
  for k, ts in multi.items():
    drive.notes.append(f'{k} carries several encoders ({", ".join(ts)}); frame tables use only the camera video\'s type')
  if legacy_accel or legacy_gyro['uncal'] or legacy_gyro['cal']:
    # one gyro stream only: the bias-corrected uncalibrated gyro if logged, else Android's calibrated gyro
    lg = legacy_gyro['uncal'] or legacy_gyro['cal']
    if not drive.accel:
      drive.accel = legacy_accel
    if not drive.gyro:
      drive.gyro = lg
    kind = 'gyroUncalibrated minus Android bias' if legacy_gyro['uncal'] else 'calibrated gyro'
    drive.notes.append(f'IMU from legacy sensorEventsDEPRECATED (Android sensors, {len(legacy_accel)} accel, {len(lg)} gyro {kind})')
  for lst in (drive.clocks, drive.camera_states, drive.calib, drive.car, drive.vo, drive.accel, drive.gyro, drive.gnss_health, drive.motion):
    lst.sort(key=lambda x: x.mono)
  drive.bookmarks.sort()
  drive.sensor = sensor_seen
  return drive
