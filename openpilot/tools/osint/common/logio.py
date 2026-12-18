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
"""
import bz2
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

import capnp
import zstandard

from openpilot.cereal import log
from openpilot.tools.osint.common.gnss import GpsFix, normalize
from openpilot.tools.osint.common.segments import RouteFiles

CHUNK = 1 << 20
ZSTD_MAGIC = b'\x28\xb5\x2f\xfd'
BZ2_MAGIC = b'BZh'
ENCODE_SERVICES = ('narrowRoadEncodeIdx', 'wideRoadEncodeIdx', 'cabinEncodeIdx', 'qNarrowRoadEncodeIdx')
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


def _qcom_cno(x: int) -> float:
  # qcomgpsd carrierNoise is believed to be in 0.01 dB-Hz; values that are already plausible dB-Hz are kept
  return x / 100.0 if x > 100 else float(x)


def load_drive(route: RouteFiles, prefer: str = 'rlog', services: set[str] | None = None, keep_events: bool = False) -> Drive:
  """Read every segment of a route (one at a time) and extract the requested streams into a Drive."""
  want = set(ALL_EXTRACTORS) if services is None else set(services)
  drive = Drive(route=route)
  gps_by_service: dict[str, list[GpsFix]] = {'gpsLocationExternal': [], 'gpsLocation': []}
  sensor_seen: str | None = None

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
      prev = last_by_service.get(w)
      if prev is not None and mono < prev:
        backsteps.append((idx, w, (prev - mono) / 1e9))
      last_by_service[w] = mono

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
            drive.encode.setdefault(w, []).append(EncodeEntry(
              mono, w, int(m.frameId), str(m.type), int(m.encodeId), int(m.segmentNum), int(m.segmentId),
              int(m.timestampSof), int(m.timestampEof), int(m.flags), int(m.len), seg_num))
        elif w == 'narrowRoadCameraState':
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
        elif w == 'ubloxGnss':
          if 'gnss' in want:
            uw = m.which()
            if uw == 'hwStatus':
              hs = m.hwStatus
              drive.gnss_health.append(GnssHealth(mono, int(hs.jamInd), int(hs.agcCnt), str(hs.aStatus), [], 'ublox'))
            elif uw == 'satReport':
              drive.gnss_health.append(GnssHealth(mono, None, None, None, [float(s.cno) for s in m.satReport.svs], 'ublox'))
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
    drive.segments.append(SegmentData(seg_num, path, kind, rr, init, sent, first_mono, last_mono, dict(counts), backsteps))

  # choose the GPS service with the most has_fix fixes
  best, best_n = None, -1
  for svc in ('gpsLocationExternal', 'gpsLocation'):
    n = sum(1 for f in gps_by_service[svc] if f.has_fix)
    if gps_by_service[svc] and n > best_n:
      best, best_n = svc, n
  if best is not None:
    drive.gps = sorted(gps_by_service[best], key=lambda f: f.mono_s)
    drive.gps_service = best
  for k in drive.encode:
    drive.encode[k].sort(key=lambda x: x.mono)
  for lst in (drive.clocks, drive.camera_states, drive.calib, drive.car, drive.vo, drive.accel, drive.gyro, drive.gnss_health, drive.motion):
    lst.sort(key=lambda x: x.mono)
  drive.bookmarks.sort()
  drive.sensor = sensor_seen
  return drive
