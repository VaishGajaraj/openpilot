"""Real openpilot recordings for tests and demos. The toolkit never tests against generated drives.

Every file below was recorded by a real comma device on a real road. Sources:

- comma2k19 (github.com/commaai/comma2k19, MIT, (c) 2018 comma.ai): segment 40 of route
  b0c9d2329ad1606b|2018-08-02--08-34-47, driven in San Francisco on 2 August 2018. The complete raw log (rlog)
  and the narrow road camera video (1164x874 HEVC, 1200 frames). 2018 log format: no initData in this
  segment, no hasFix on GPS, legacy services such as sensorEventsDEPRECATED.
- openpilot process-replay artifacts (github.com/commaai/ci-artifacts, branch process-replay): the outputs of
  openpilot's own daemons replayed over the raw sensor inputs of two real drives, recorded in January 2021 in
  San Diego (Toyota Prius). Per segment: ubloxd (gpsLocationExternal, ubloxGnss from the receiver's raw
  messages), card (carState wheel speeds, carParams with the real VIN), locationd (deviceMotion from the IMU),
  calibrationd (extrinsicsCalibration), paramsd and selfdrived. Segment B starts while the receiver has no fix.
- openpilot model-replay artifacts (github.com/commaai/ci-artifacts, branch model_replay_vff2-driving): modelV2,
  cameraOdometry, drivingModelData and driverStateV2 from the driving model run on 20 s of a real drive
  (8494c69d3c710e81|000001d4--2648a9a404). No GPS.

Files are pinned by commit and SHA-256, downloaded once into a cache (OSINT_REALDATA_DIR, default
~/.cache/openpilot/osint_realdata) and checked on every use.

Tamper and spoof tests take a copy of a real recording and change it the way a forger would (truncate, flip a
byte, drop a segment or events, move GPS). Nothing is ever generated from scratch.
"""
import hashlib
import os
import shutil
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

C2K19_COMMIT = '4c7f1a6e1957745beadc1def0e7225f559b09a2a'
PROCESS_REPLAY_COMMIT = '8506f232b7b4cefeb7d81f5e42c3b10de9dd2393'
MODEL_REPLAY_COMMIT = '4c45a5b36014ac46cefcddd58a496c6846abb564'
_PR_REF = '7b463c9ba4eef682ba179e5ac24da4110d65d573'

C2K19_ROUTE = 'b0c9d2329ad1606b|2018-08-02--08-34-47'
C2K19_SEGMENT = 40
CI_SEGMENTS = {
  'A': 'regen218A4DCFAA1_2025-04-08--22-57-51--0',
  'B': 'regenAA0FC4ED71E_2025-04-08--22-57-50--0',
}
CI_PROCESSES = ('ubloxd', 'card', 'locationd', 'calibrationd', 'paramsd', 'selfdrived')
MODEL_ROUTE = '8494c69d3c710e81|000001d4--2648a9a404'


class RealDataUnavailable(RuntimeError):
  pass


@dataclass(frozen=True)
class RealFile:
  key: str
  url: str
  sha256: str
  size: int
  provenance: str

  @property
  def filename(self) -> str:
    return self.key.replace('/', '_')


def _gh(repo: str, commit: str, path: str) -> str:
  return f'https://raw.githubusercontent.com/commaai/{repo}/{commit}/{urllib.parse.quote(path)}'


_C2K19_DIR = f'Example_1/{C2K19_ROUTE}/{C2K19_SEGMENT}'
_C2K19_PROV = f'comma2k19 {C2K19_ROUTE} segment {C2K19_SEGMENT} (MIT, comma.ai)'
_CI_SHA = {
  ('A', 'calibrationd'): ('8c41fe47e170744a96a339e7b9ef0fc0e19c3763ddd21a266757bca78f73fb4c', 1863),
  ('A', 'card'): ('ebd30f9c2d438728a194e348463b5743d51c6f1ee9fc6372fd53a217a9df3e54', 305661),
  ('A', 'locationd'): ('f353bbfdf7cbf230199ef71a7f91736224b55eb2620f216e8af21498a7fa4fab', 115249),
  ('A', 'paramsd'): ('2a9b76cb8dd5c4b15f5bc0c3ef3da4d29301c8fceb6f580985617072ea935d70', 42385),
  ('A', 'selfdrived'): ('5b28bcc8aa77a544efa59c8f8200b714ed265d8ac965dcc63030c07266f668f4', 29357),
  ('A', 'ubloxd'): ('f7b1411e8b4a91b4df94322023d83f5f2f27245fa761db73ffafd06b91068062', 284390),
  ('B', 'calibrationd'): ('1782419da69323bbac88be8e4842e6a0b4ceb063aaa01370e0dee94be8dd2ccb', 1730),
  ('B', 'card'): ('40f0c0309bd4b7f8165354b6632c50a1d95d3e066d2581cdba94cc9489d0ebe3', 249624),
  ('B', 'locationd'): ('ae3a3f685cc1e44e8eda29297bb7575a187b54243b0ed88a2c314dbc619f8e30', 115747),
  ('B', 'paramsd'): ('e40674fd34b25ca0d36489d670b849ce43d9998cff6e83a73c7c883c189178ed', 35503),
  ('B', 'selfdrived'): ('1e700c6fc07bdbb94d90749a0fcb349bb9eb2a8b66e70559d367803632e5f91b', 29200),
  ('B', 'ubloxd'): ('e48e881d04b6aeec25b07b3f6c6b7c38eeac10877b50b3c6a909e579a18a4f57', 102222),
}

SOURCES: dict[str, RealFile] = {
  'c2k19/rlog': RealFile('c2k19/rlog.bz2', _gh('comma2k19', C2K19_COMMIT, f'{_C2K19_DIR}/raw_log.bz2'),
                         'b53a8731c2f7d0f6b1d1cdcf9764cb47321130d8f434603695df69911c71a4bd', 6883752, _C2K19_PROV),
  'c2k19/fcamera': RealFile('c2k19/fcamera.hevc', _gh('comma2k19', C2K19_COMMIT, f'{_C2K19_DIR}/video.hevc'),
                            '1551393e01bea2dc149d7f01dcbea6e7909f1436b0ddcacf8a3bc5654335cb87', 37491754, _C2K19_PROV),
  'model/vff2': RealFile('model/vff2.zst', _gh('ci-artifacts', MODEL_REPLAY_COMMIT,
                                               f'{MODEL_ROUTE}_model_tici_a3e0c2a9853de7790de186176b4bf2971aefda99.zst'),
                         '09d63bb052e95b537aaa08694289b39e806270e5f64bbf90b9de40e36a9de708', 1451161,
                         f'openpilot model replay on {MODEL_ROUTE}'),
}
for (_seg, _proc), (_sha, _size) in _CI_SHA.items():
  SOURCES[f'ci{_seg}/{_proc}'] = RealFile(
    f'ci{_seg}/{_proc}.zst', _gh('ci-artifacts', PROCESS_REPLAY_COMMIT, f'{CI_SEGMENTS[_seg]}_{_proc}_{_PR_REF}.zst'),
    _sha, _size, f'openpilot process replay ({_proc}) of real segment {CI_SEGMENTS[_seg]}')


def cache_dir() -> Path:
  return Path(os.environ.get('OSINT_REALDATA_DIR', Path.home() / '.cache' / 'openpilot' / 'osint_realdata'))


def _sha256(path: Path) -> str:
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def fetch(key: str) -> Path:
  """Local path of a real file, downloading it on first use. Raises RealDataUnavailable if it can't be had intact."""
  src = SOURCES[key]
  path = cache_dir() / src.key
  if path.exists() and path.stat().st_size == src.size and _sha256(path) == src.sha256:
    return path
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + '.part')
  try:
    with urllib.request.urlopen(src.url, timeout=120) as r, open(tmp, 'wb') as f:
      shutil.copyfileobj(r, f, 1 << 20)
  except OSError as e:
    tmp.unlink(missing_ok=True)
    raise RealDataUnavailable(f'could not download {key} from {src.url}: {e}') from e
  got = _sha256(tmp)
  if got != src.sha256:
    tmp.unlink(missing_ok=True)
    raise RealDataUnavailable(f'{key}: SHA-256 {got} does not match the pinned {src.sha256}')
  tmp.replace(path)
  return path


def _place(src: Path, dst: Path) -> None:
  dst.parent.mkdir(parents=True, exist_ok=True)
  shutil.copyfile(src, dst)


def comma2k19_route(root: str | os.PathLike, video: bool = True) -> Path:
  """Lay out the real comma2k19 segment as an openpilot route folder: root/<dongle>|<route>--40/{rlog.bz2, fcamera.hevc}.
  Returns root. Files are copies, so tests may modify them."""
  root = Path(root)
  seg = root / f'{C2K19_ROUTE}--{C2K19_SEGMENT}'
  _place(fetch('c2k19/rlog'), seg / 'rlog.bz2')
  if video:
    _place(fetch('c2k19/fcamera'), seg / 'fcamera.hevc')
  return root


def ci_events(which: str, processes: Iterable[str] = CI_PROCESSES) -> list:
  """Every event of real CI segment 'A' or 'B' from the given process outputs, as mutable builders sorted by logMonoTime.
  The outputs come from one replay of one real segment, so their logMonoTimes share one clock."""
  evs = []
  for proc in processes:
    evs += load_events(fetch(f'ci{which}/{proc}'))
  evs.sort(key=lambda e: e.logMonoTime)
  return evs


def ci_route(root: str | os.PathLike, which: str = 'A', processes: Iterable[str] = CI_PROCESSES, compress: bool = True) -> Path:
  """Lay out real CI segment 'A' or 'B' as a device route folder root/<date route name>--0/rlog[.zst]. Returns root.

  process replay names its routes 'regen<id>_<date route name>--<seg>'; the folder keeps the date route name, the
  layout older devices used."""
  root = Path(root)
  write_events(root / ci_segment_dir(which) / ('rlog.zst' if compress else 'rlog'), ci_events(which, processes))
  return root


def ci_segment_dir(which: str) -> str:
  """Folder name of CI segment 'A' or 'B' in ci_route, e.g. '2025-04-08--22-57-51--0'."""
  return CI_SEGMENTS[which].split('_', 1)[1]


def model_events() -> list:
  return load_events(fetch('model/vff2'))


# ---------------------------------------------------------------- reading and writing real events

def load_events(path: str | os.PathLike) -> list:
  """All events of a log file as mutable capnp builders (copies of the real messages)."""
  from openpilot.tools.lib.logreader import LogReader
  return [m.as_builder() for m in LogReader(str(path))]


def events_bytes(events) -> bytes:
  with warnings.catch_warnings():
    warnings.filterwarnings('ignore', message='This message has already been written once')
    return b''.join(e.to_bytes() for e in events)


def write_events(path: str | os.PathLike, events, compress: bool | None = None) -> Path:
  """Write events as a raw, zstd (.zst) or bz2 (.bz2) log, chosen by the file name unless compress is given."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  dat = events_bytes(events)
  if compress is None:
    compress = path.suffix in ('.zst', '.bz2')
  if compress and path.suffix == '.bz2':
    import bz2
    dat = bz2.compress(dat)
  elif compress:
    import zstandard
    dat = zstandard.ZstdCompressor(level=3).compress(dat)
  path.write_bytes(dat)
  return path


# ---------------------------------------------------------------- tampering with copies of real recordings

def truncate_file(path: str | os.PathLike, keep_frac: float) -> None:
  size = os.path.getsize(path)
  with open(path, 'r+b') as f:
    f.truncate(int(size * keep_frac))


def flip_byte(path: str | os.PathLike, offset: int) -> None:
  with open(path, 'r+b') as f:
    f.seek(offset)
    b = f.read(1)
    f.seek(offset)
    f.write(bytes([b[0] ^ 0xFF]))


def gps_events(events) -> Iterable[tuple[object, object]]:
  for e in events:
    w = e.which()
    if w in ('gpsLocationExternal', 'gpsLocation'):
      yield e, getattr(e, w)


def shift_gps(events, after_mono_s: float, dlat: float, dlon: float) -> None:
  """Move every GPS fix logged at or after after_mono_s by (dlat, dlon) degrees, as a splice or spoofer would."""
  for e, g in gps_events(events):
    if e.logMonoTime / 1e9 >= after_mono_s:
      g.latitude = g.latitude + dlat
      g.longitude = g.longitude + dlon


def scale_gps_speed(events, factor: float) -> None:
  """Scale GPS speed and the track about the first fix, as a spoofer replaying a faster drive would."""
  from openpilot.tools.osint.common import geo
  fixes = list(gps_events(events))
  if not fixes:
    return
  lat0, lon0 = fixes[0][1].latitude, fixes[0][1].longitude
  for _, g in fixes:
    e_, n_ = geo.to_enu(lat0, lon0, g.latitude, g.longitude)
    g.latitude, g.longitude = geo.from_enu(lat0, lon0, e_ * factor, n_ * factor)
    g.speed = g.speed * factor


def drop_events(events, predicate: Callable) -> list:
  """The events for which predicate(event) is False."""
  return [e for e in events if not predicate(e)]


def strip_gps_fix_flags(events) -> int:
  """Clear hasFix and flags on every gpsLocationExternal fix, as ubloxd did before it logged them (comma2k19, 2018).
  Returns the number of fixes changed."""
  n = 0
  for e in events:
    if e.which() == 'gpsLocationExternal':
      e.gpsLocationExternal.hasFix = False
      e.gpsLocationExternal.flags = 0
      n += 1
  return n


def raw_log_bytes(path: str | os.PathLike) -> bytes:
  """The decompressed bytes of a real zstd, bz2 or raw log file."""
  dat = Path(path).read_bytes()
  if dat.startswith(b'\x28\xb5\x2f\xfd'):
    import io
    import zstandard
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(dat), read_across_frames=True) as r:
      return r.read()
  if dat.startswith(b'BZh'):
    import bz2
    return bz2.decompress(dat)
  return dat
