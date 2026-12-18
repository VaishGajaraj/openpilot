"""Synthetic drives for tests. Builds real capnp Events with log.Event.new_message
only, so the output is readable by openpilot.tools.lib.logreader.LogReader.

Yaw sign convention (used everywhere in the toolkit): the device frame is
x forward, y right, z down, so a turn to the RIGHT (heading increasing) is a
POSITIVE z angular rate in gyroscope (after the locationd axis mapping),
cameraOdometry.rot[2] and deviceMotion.angularVelocityDevice.z. carState.yawRate
uses the vehicle convention (positive = left) and is written as -rate here.
"""
import math
import os
import shutil
import subprocess
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import zstandard

from openpilot.cereal import log
from openpilot.cereal.services import SERVICE_LIST
from openpilot.tools.osint.common import geo

ENCODE_SERVICES = ('narrowRoadEncodeIdx', 'wideRoadEncodeIdx', 'cabinEncodeIdx', 'qNarrowRoadEncodeIdx')
SEGMENT_NUM_OFFSET = 5


@dataclass
class DriveSpec:
  route_id: str = '0000002a--abcdef1234'
  n_segments: int = 2
  seg_len_s: float = 10.0
  dongle_id: str = '0123456789abcdef'
  device_type: str = 'tici'
  sensor: str = 'ar0231'
  gps_service: str = 'gpsLocationExternal'
  gps_hz: float = 10.0
  lat0: float = 34.0
  lon0: float = -118.0
  speed_mps: float = 10.0
  heading_deg: float = 90.0
  turn_rate_dps: float = 0.0
  mono0_s: float = 100.0
  utc0_s: float = 1_780_000_000.0
  drift_ppm: float = 0.0
  gps_latency_s: float = 0.1
  gps_noise_m: float = 0.5
  clocks: bool = True
  clock_offset_s: float = 0.0
  encode: bool = True
  fps: int = 20
  camera_states: bool = True
  calib_yaw_rad: float = 0.02
  calib_pitch_rad: float = 0.01
  car_state: bool = True
  camera_odometry: bool = True
  imu: bool = True
  ublox_gnss: bool = False
  bookmarks_s: tuple[float, ...] = ()
  vin: str = '1HGCM82633A004352'
  sensitive: bool = True
  seed: int = 0

  # ---- kinematics helpers
  def utc(self, mono_s: float) -> float:
    return self.utc0_s + (mono_s - self.mono0_s) * (1 + self.drift_ppm * 1e-6)

  def heading(self, mono_s: float) -> float:
    return geo.wrap360(self.heading_deg + self.turn_rate_dps * (mono_s - self.mono0_s))

  def yaw_rate_rad(self) -> float:
    return math.radians(self.turn_rate_dps)

  def enu(self, mono_s: float) -> tuple[float, float]:
    dt = mono_s - self.mono0_s
    h0 = math.radians(self.heading_deg)
    w = self.yaw_rate_rad()
    v = self.speed_mps
    if abs(w) < 1e-9:
      return v * dt * math.sin(h0), v * dt * math.cos(h0)
    h = h0 + w * dt
    return v / w * (math.cos(h0) - math.cos(h)), v / w * (math.sin(h) - math.sin(h0))

  def position(self, mono_s: float) -> tuple[float, float]:
    e, n = self.enu(mono_s)
    return geo.from_enu(self.lat0, self.lon0, e, n)

  @property
  def end_mono_s(self) -> float:
    return self.mono0_s + self.n_segments * self.seg_len_s


def _ns(t: float) -> int:
  return round(t * 1e9)


def _evt(mono_ns: int, which: str):
  e = log.Event.new_message()
  e.logMonoTime = mono_ns
  e.valid = True
  return e, e.init(which)


def _fill_gps(g, spec: DriveSpec, t: float, lat: float, lon: float) -> None:
  g.latitude = lat
  g.longitude = lon
  g.altitude = 100.0
  g.speed = spec.speed_mps
  g.bearingDeg = spec.heading(t)
  g.unixTimestampMillis = round(spec.utc(t) * 1000)
  g.hasFix = True
  h = math.radians(spec.heading(t))
  g.vNED = [spec.speed_mps * math.cos(h), spec.speed_mps * math.sin(h), 0.0]
  if spec.gps_service == 'gpsLocation':
    g.source = 'qcomdiag'
    g.horizontalAccuracy = 0.0
    g.verticalAccuracy = 1.2
    g.satelliteCount = 0
    g.bearingAccuracyDeg = 359.0
    g.speedAccuracy = 0.0
  else:
    g.source = 'ublox'
    g.flags = 1
    g.horizontalAccuracy = 1.5
    g.verticalAccuracy = 2.5
    g.satelliteCount = 12
    g.bearingAccuracyDeg = 0.5
    g.speedAccuracy = 0.2


def last_gps_bytes(spec: DriveSpec) -> bytes:
  e, g = _evt(_ns(spec.mono0_s), 'gpsLocationExternal')
  _fill_gps(g, DriveSpec(**{**spec.__dict__, 'gps_service': 'gpsLocationExternal'}), spec.mono0_s, spec.lat0, spec.lon0)
  return e.to_bytes()


def _init_event(spec: DriveSpec, mono_ns: int):
  e, i = _evt(mono_ns, 'initData')
  i.dongleId = spec.dongle_id
  i.deviceType = spec.device_type
  i.version = '0.10.1'
  i.gitCommit = 'deadbeefcafe0000'
  i.gitBranch = 'release3'
  i.gitRemote = 'https://github.com/commaai/openpilot.git'
  i.dirty = False
  i.kernelVersion = 'Linux 4.9.103'
  i.osVersion = 'AGNOS 11'
  i.wallTimeNanos = _ns(spec.utc0_s + spec.clock_offset_s)
  params: dict[str, bytes] = {'RecordFront': b'0', 'IsMetric': b'1', 'Version': b'0.10.1'}
  commands: dict[str, bytes] = {}
  kargs = ['console=ttyMSM0']
  if spec.sensitive:
    params.update({'DongleId': spec.dongle_id.encode(), 'HardwareSerial': b'SERIAL123456', 'GithubUsername': b'octo-tester',
                   'GithubSshKeys': b'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITEST octo', 'LastGPSPosition': last_gps_bytes(spec),
                   'NavDestination': b'{"latitude": 34.1, "longitude": -118.1, "place_name": "home"}'})
    commands = {'lsblk -o NAME,SERIAL': b'mmcblk0 SN98765432', 'SOM ID': b'SOM42'}
    kargs.append('androidboot.serialno=SERIAL123456')
  pe = i.params.init('entries', len(params))
  for k, (key, val) in enumerate(sorted(params.items())):
    pe[k].key = key
    pe[k].value = val
  ce = i.commands.init('entries', len(commands))
  for k, (key, val) in enumerate(sorted(commands.items())):
    ce[k].key = key
    ce[k].value = val
  i.kernelArgs = kargs
  return e


def drive_events(spec: DriveSpec) -> list[list]:
  """Per segment, a list of Event builders in logMonoTime order."""
  rng = np.random.default_rng(spec.seed)
  segs: list[list] = []
  frame_id = 0
  init_bytes = _init_event(spec, 0).to_bytes()
  w = spec.yaw_rate_rad()
  for s in range(spec.n_segments):
    t0 = spec.mono0_s + s * spec.seg_len_s
    t1 = t0 + spec.seg_len_s
    items: list[tuple[int, int, object]] = []

    def add(t_ns: int, prio: int, ev, _items=items):
      _items.append((t_ns, prio, ev))

    with log.Event.from_bytes(init_bytes) as ie:
      ib = ie.as_builder()
    ib.logMonoTime = _ns(t0)
    add(_ns(t0), 0, ib)
    e, se = _evt(_ns(t0), 'sentinel')
    se.type = 'startOfRoute' if s == 0 else 'startOfSegment'
    add(_ns(t0), 1, e)

    def ticks(hz: float, t0=t0, t1=t1):
      n0 = math.ceil((t0 - spec.mono0_s) * hz - 1e-9)
      n1 = math.ceil((t1 - spec.mono0_s) * hz - 1e-9)
      return [spec.mono0_s + k / hz for k in range(n0, n1)]

    # GPS
    for t in ticks(spec.gps_hz, t0 - spec.gps_latency_s, t1 - spec.gps_latency_s):
      lat, lon = spec.position(t)
      if spec.gps_noise_m > 0:
        dn, de = rng.normal(0, spec.gps_noise_m, 2)
        lat, lon = geo.from_enu(lat, lon, de, dn)
      ln = _ns(t + spec.gps_latency_s)
      e, g = _evt(ln, spec.gps_service)
      _fill_gps(g, spec, t, lat, lon)
      add(ln, 2, e)
    # clocks every 10 s
    if spec.clocks:
      for t in ticks(0.1):
        e, c = _evt(_ns(t), 'clocks')
        c.wallTimeNanos = _ns(spec.utc(t) + spec.clock_offset_s)
        add(_ns(t), 2, e)
    # camera + encode
    for k, t in enumerate(ticks(spec.fps)):
      sof = _ns(t)
      if spec.camera_states:
        e, c = _evt(sof + 20_000_000, 'narrowRoadCameraState')
        c.frameId = frame_id
        c.encodeId = frame_id
        c.timestampSof = sof
        c.timestampEof = sof + 10_000_000
        c.sensor = spec.sensor
        c.gain = 2.0
        c.integLines = 800
        c.exposureValPercent = 40.0
        c.measuredGreyFraction = 0.25
        c.targetGreyFraction = 0.25
        add(sof + 20_000_000, 2, e)
      if spec.encode:
        e, x = _evt(sof + 30_000_000, 'narrowRoadEncodeIdx')
        x.frameId = frame_id
        x.encodeId = frame_id
        x.type = 'fullHEVC'
        x.segmentNum = s + SEGMENT_NUM_OFFSET
        x.segmentId = k
        x.segmentIdEncode = k
        x.timestampSof = sof
        x.timestampEof = sof + 10_000_000
        x.flags = 0x8 if k % 20 == 0 else 0
        x.len = 1000
        add(sof + 30_000_000, 2, e)
      frame_id += 1
    # calibration 4 Hz
    for t in ticks(4.0):
      e, c = _evt(_ns(t), 'extrinsicsCalibration')
      c.calStatus = 'calibrated'
      c.rpyCalib = [0.0, spec.calib_pitch_rad, spec.calib_yaw_rad]
      c.height = [1.22]
      add(_ns(t), 2, e)
    if spec.car_state:
      for t in ticks(100.0):
        e, c = _evt(_ns(t), 'carState')
        c.vEgo = spec.speed_mps
        c.standstill = spec.speed_mps < 0.1
        c.yawRate = -w
        add(_ns(t), 2, e)
    if spec.camera_odometry:
      for t in ticks(20.0):
        e, c = _evt(_ns(t), 'cameraOdometry')
        c.trans = [spec.speed_mps, 0.0, 0.0]
        c.transStd = [0.2, 0.2, 0.2]
        c.rot = [0.0, 0.0, w]
        c.rotStd = [0.01, 0.01, 0.01]
        add(_ns(t), 2, e)
    if spec.imu:
      for t in ticks(104.0):
        # device frame d = [-v2, -v1, -v0]  =>  v = [-d2, -d1, -d0]
        e, a = _evt(_ns(t), 'accelerometer')
        nx, ny, nz = (float(v) for v in rng.normal(0, 0.02, 3))
        a.init('acceleration').v = [-(9.81 + nz), -ny, -nx]
        a.timestamp = _ns(t)
        a.source = 'lsm6ds3'
        add(_ns(t), 2, e)
        e, g = _evt(_ns(t), 'gyroscope')
        g.init('gyroUncalibrated').v = [-w, 0.0, 0.0]
        g.timestamp = _ns(t)
        g.source = 'lsm6ds3'
        add(_ns(t), 2, e)
    for t in ticks(20.0):
      e, m = _evt(_ns(t), 'deviceMotion')
      m.angularVelocityDevice.z = w
      m.angularVelocityDevice.valid = True
      add(_ns(t), 2, e)
    if s == 0:
      e, cp = _evt(_ns(t0) + 1, 'carParams')
      cp.carVin = spec.vin
      add(_ns(t0) + 1, 2, e)
    for t in ticks(2.0):
      e, d = _evt(_ns(t), 'deviceState')
      if spec.sensitive:
        d.networkInfo.operator = 'TestTel'
      add(_ns(t), 2, e)
    for b in spec.bookmarks_s:
      t = spec.mono0_s + b
      if t0 <= t < t1:
        e, _ = _evt(_ns(t), 'userBookmark')
        add(_ns(t), 2, e)
    if spec.ublox_gnss:
      for t in ticks(1.0):
        e, u = _evt(_ns(t), 'ubloxGnss')
        hs = u.init('hwStatus')
        hs.jamInd = 20
        hs.agcCnt = 5000
        hs.aStatus = 'ok'
        add(_ns(t), 2, e)
        e, u = _evt(_ns(t) + 1, 'ubloxGnss')
        svs = u.init('satReport').init('svs', 8)
        for k in range(8):
          svs[k].svId = k + 1
          svs[k].cno = 30 + 2 * k
        add(_ns(t) + 1, 2, e)
    t_end = max(_ns(t1) - 1, max(x[0] for x in items) + 1)
    e, se = _evt(t_end, 'sentinel')
    se.type = 'endOfRoute' if s == spec.n_segments - 1 else 'endOfSegment'
    add(t_end, 9, e)
    items.sort(key=lambda x: (x[0], x[1]))
    segs.append([x[2] for x in items])
  return segs


def events_bytes(events) -> bytes:
  with warnings.catch_warnings():
    warnings.filterwarnings('ignore', message='This message has already been written once')
    return b''.join(e.to_bytes() for e in events)


def qlog_events(events) -> list:
  """Decimate per SERVICE_LIST qlog decimation; EncodeIdx, initData and sentinels always kept."""
  counts: dict[str, int] = {}
  out = []
  for e in events:
    w = e.which()
    if w in ('initData', 'sentinel') or w in ENCODE_SERVICES:
      out.append(e)
      continue
    svc = SERVICE_LIST.get(w)
    if svc is None or svc.decimation is None:
      continue
    n = counts.get(w, 0)
    counts[w] = n + 1
    if n % svc.decimation == 0:
      out.append(e)
  return out


def write_route(root: str, spec: DriveSpec, segs: list[list] | None = None, kinds=('rlog',), compress: bool = True) -> str:
  """Write root/<route_id>--<n>/{rlog,qlog}[.zst] (zstd level 3, single frame). Returns root."""
  if segs is None:
    segs = drive_events(spec)
  for n, evs in enumerate(segs):
    d = os.path.join(root, f'{spec.route_id}--{n}')
    os.makedirs(d, exist_ok=True)
    for kind in kinds:
      dat = events_bytes(evs if kind == 'rlog' else qlog_events(evs))
      name = kind
      if compress:
        dat = zstandard.ZstdCompressor(level=3).compress(dat)
        name += '.zst'
      with open(os.path.join(d, name), 'wb') as f:
        f.write(dat)
  return root


# ---------------------------------------------------------------- video

def _ffmpeg() -> str:
  p = shutil.which('ffmpeg')
  if p is None:
    raise RuntimeError('ffmpeg not found')
  return p


def make_hevc(path: str, n_frames: int, gop: int = 20, size=(320, 240), fps: int = 20) -> None:
  w, h = size
  cmd = [_ffmpeg(), '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc=size={w}x{h}:rate={fps}', '-frames:v', str(n_frames),
         '-c:v', 'libx265', '-x265-params', f'keyint={gop}:min-keyint={gop}:bframes=0:scenecut=0:log-level=error', '-f', 'hevc', path]
  subprocess.run(cmd, check=True, capture_output=True)


def make_ts(path: str, n_frames: int, gop: int = 15, size=(526, 330), audio: bool = False, fps: int = 20) -> None:
  w, h = size
  cmd = [_ffmpeg(), '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc=size={w}x{h}:rate={fps}']
  if audio:
    cmd += ['-f', 'lavfi', '-i', 'anullsrc=r=16000:cl=mono']
  cmd += ['-frames:v', str(n_frames), '-c:v', 'libx264', '-g', str(gop), '-keyint_min', str(gop), '-sc_threshold', '0', '-bf', '0',
          '-pix_fmt', 'yuv420p']
  if audio:
    cmd += ['-c:a', 'aac', '-shortest']
  cmd += ['-f', 'mpegts', path]
  subprocess.run(cmd, check=True, capture_output=True)


def encode_entries_for_video(index, segs: list[list], seg: int, service: str = 'narrowRoadEncodeIdx', spec: DriveSpec | None = None) -> None:
  """Replace segment `seg`'s EncodeIdx events of `service` so count, len and keyframe flags match a real VideoIndex."""
  spec = spec or DriveSpec()
  evs = segs[seg]
  old = [e for e in evs if e.which() == service]
  t0 = spec.mono0_s + seg * spec.seg_len_s
  start_fid = min((int(getattr(e, service).frameId) for e in old), default=seg * round(spec.seg_len_s * spec.fps))
  keep = [e for e in evs if e.which() != service]
  keys = set(index.keyframes)
  for k in range(index.n_frames):
    sof = _ns(t0 + k / spec.fps)
    e, x = _evt(sof + 30_000_000, service)
    x.frameId = start_fid + k
    x.encodeId = start_fid + k
    x.type = 'qcameraH264' if service == 'qNarrowRoadEncodeIdx' else 'fullHEVC'
    x.segmentNum = seg + SEGMENT_NUM_OFFSET
    x.segmentId = k
    x.segmentIdEncode = k
    x.timestampSof = sof
    x.timestampEof = sof + 10_000_000
    x.flags = 0x8 if k in keys else 0
    x.len = int(index.frame_sizes[k]) if k < len(index.frame_sizes) else 0
    keep.append(e)
  evs[:] = sorted(keep, key=_order_key)


def _order_key(e) -> tuple[int, int]:
  w = e.which()
  if w == 'initData':
    return (0, 0)
  if w == 'sentinel':
    return (9, 0) if str(e.sentinel.type).startswith('end') else (1, 0)
  return (2, int(e.logMonoTime))


# ---------------------------------------------------------------- faults

def truncate_file(path: str, keep_frac: float) -> None:
  size = os.path.getsize(path)
  with open(path, 'r+b') as f:
    f.truncate(int(size * keep_frac))


def flip_byte(path: str, offset: int) -> None:
  with open(path, 'r+b') as f:
    f.seek(offset)
    b = f.read(1)
    f.seek(offset)
    f.write(bytes([b[0] ^ 0xFF]))


def _gps_events(segs):
  for evs in segs:
    for e in evs:
      w = e.which()
      if w in ('gpsLocationExternal', 'gpsLocation'):
        yield e, getattr(e, w)


def shift_gps(segs: list[list], after_mono_s: float, dlat: float, dlon: float) -> None:
  """Offset every GPS fix logged after after_mono_s (a splice / spoof)."""
  for e, g in _gps_events(segs):
    if e.logMonoTime / 1e9 >= after_mono_s:
      g.latitude = g.latitude + dlat
      g.longitude = g.longitude + dlon


def scale_gps_speed(segs: list[list], factor: float) -> None:
  """Scale GPS-reported speed and the track geometry about the first fix (spoof-like speed disagreement)."""
  fixes = list(_gps_events(segs))
  if not fixes:
    return
  lat0, lon0 = fixes[0][1].latitude, fixes[0][1].longitude
  for _, g in fixes:
    e_, n_ = geo.to_enu(lat0, lon0, g.latitude, g.longitude)
    g.latitude, g.longitude = geo.from_enu(lat0, lon0, e_ * factor, n_ * factor)
    g.speed = g.speed * factor


def drop_events(segs: list[list], seg: int, predicate: Callable) -> None:
  """Remove events of segment `seg` for which predicate(event) is True."""
  segs[seg][:] = [e for e in segs[seg] if not predicate(e)]
