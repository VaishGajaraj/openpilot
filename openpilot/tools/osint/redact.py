#!/usr/bin/env python3
"""redact: publication-safe derivatives of your own drive, and of maps and tables made from it.

  logs            rewrite a route's logs (and optionally its road video) without device, owner and vehicle
                  identifiers, cabin camera, audio, raw GNSS, and GPS near the start, the end, the last parked
                  position and user exclusion zones. Records exactly what changed in REDACTION.json.
  geo             apply the same location rules to .geojson, .gpx, .kml and .csv files made by the other tools.
  verify-lineage  re-run the redaction from the original with the same seed and policy and compare hashes, so
                  someone holding the original can confirm a published copy derives from it.

  redact.py logs SRC OUT --seed TEXT [--route ID] [--level internal|public] [--trim-m 500] [--exclude LAT,LON,R ...]
                 [--exclude-last-gps 500] [--grid-m 0] [--keep-video] [--operator TEXT]
  redact.py geo IN... --out-dir DIR [--trim-m 0] [--exclude LAT,LON,R ...] [--grid-m 0] [--identifiers-from ROUTE]
                 [--exclude-last-gps R]
  redact.py verify-lineage ORIG_ROOT REDACTED_DIR --seed TEXT [--exclude LAT,LON,R ...] [--route ID]

Exit codes: 0 success; 2 leak scan failed (outputs deleted); 4 lineage mismatch; 64 usage error.

The redaction is deterministic: the same original, seed and policy always give byte-identical outputs. In a crisis,
leaking where staff sleep is a real safety risk, so location removal is conservative (deletion, never random fuzzing,
which averaging defeats), and every output is re-read and scanned for identifiers and protected coordinates before
the tool reports success. This tool does no recognition of any kind (faces, plates, people or vehicles).
"""
import argparse
import bisect
import bz2
import csv
import hashlib
import hmac
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import urlparse

import capnp
import zstandard

from openpilot.cereal import log
from openpilot.tools.osint.common import TOOLKIT_VERSION
from openpilot.tools.osint.common import evidence as ev
from openpilot.tools.osint.common import export, frames, geo, gnss, privacy, segments
from openpilot.tools.osint.common.logio import InitInfo, init_info, iter_timed, load_drive, read_log

TOOL = 'redact'
EX_OK = 0
EX_LEAK = 2
EX_LINEAGE = 4
EX_USAGE = 64

SCHEMA = 'osint-redaction/1'
GEO_SCHEMA = 'osint-geo-redaction/1'
MANIFEST_SCHEMA = 'osint-manifest/1'   # same schema as evidence.py seal
REDACTION = 'REDACTION.json'
GEO_REDACTION = 'geo_redaction.json'
MANIFEST = 'MANIFEST.json'
MANIFEST_SHA = 'MANIFEST.json.sha256'
CUSTODY = 'CUSTODY.jsonl'
REPORT = 'INTEGRITY_REPORT.json'   # evidence.py's integrity report of the redacted copy

ZSTD_LEVEL = 10
LONG_STOP_S = 600.0
STOP_SPEED_MPS = 0.5
COORD_STRING_MIN_RADIUS_M = 25.0   # '%.4f' coordinate strings are only searched for when the protected radius exceeds their ~17 m rounding
COORD_STRING_WINDOW = 64           # bytes between the lat and lon strings that count as "a pair"
POSITION_SERVICES = ('gpsLocationExternal', 'gpsLocation', 'liveLocationKalmanDEPRECATED')
LOG_KINDS = ('rlog', 'qlog')
ROAD_VIDEO = ('fcamera', 'ecamera')
STRIP_PROPS = frozenset({'dongle', 'dongle_id', 'route', 'route_name', 'vin', 'serial'})
LAT_COLS = ('lat', 'latitude')
LON_COLS = ('lon', 'lng', 'long', 'longitude')

_EVENT_FIELDS = frozenset(log.Event.schema.union_fields)

# Position- or identity-bearing services that privacy.py does not list (kept private to this tool):
# in-log video payloads (the cabin stream is the driver's face), navigation routes (often end at home), and
# deprecated location/GNSS/radio services that may appear in older logs.
_DEPRECATED_POSITION_WORDS = ('location', 'gnss', 'gps', 'nmea', 'nav', 'wifi', 'cell', 'applanix', 'map', 'android', 'ios',
                              'ethernet', 'uploader')
# the driver, the cabin and its sound, under any name the schema has used (e.g. driverStateDEPRECATED holds face position and
# eye/blink probabilities, audioFeedbackDEPRECATED holds raw cabin audio)
_CABIN_WORDS = ('cabin', 'driverstate', 'drivermonitoring', 'driverencode', 'audio', 'microphone')
EXTRA_DROP_ALWAYS = tuple(sorted(
  s for s in _EVENT_FIELDS
  if s not in POSITION_SERVICES and (
    s.endswith('EncodeData') or s in ('navRoute', 'navInstruction') or any(w in s.lower() for w in _CABIN_WORDS) or
    (s.endswith('DEPRECATED') and any(w in s.lower() for w in _DEPRECATED_POSITION_WORDS)))))
ROAD_CAMERA_STATES = ('narrowRoadCameraState', 'wideRoadCameraState')
# params that can hold positions, addresses, vehicle identity or credentials under names privacy.SENSITIVE_PARAMS does not
# list (removed at the internal level too; the public level keeps only the allowlist anyway)
SENSITIVE_PARAM_PREFIXES = ('ApiCache_', 'Nav', 'CarParams', 'LastGPS', 'Location', 'Github', 'AssistNow', 'Access', 'Athena',
                            'Gsm', 'Ssh', 'SecOC', 'Prime', 'Hardware', 'Dongle')
MIN_SEED_WARN_LEN = 12
# customReserved*: fork payloads of unknown content. can: raw vehicle bus traffic. Many cars broadcast their VIN on it in
# plain ASCII (the real 2018 comma2k19 Toyota sends it every second on 0x580-0x582, opendbc VIN_PART_1..3; GM and VW have
# VIN messages too), and some send navigation positions or tyre-sensor ids. No tool of this toolkit reads raw CAN: carState
# carries the decoded signals, so the public level drops it.
EXTRA_DROP_PUBLIC = tuple(sorted(s for s in _EVENT_FIELDS if s.startswith('customReserved') or s == 'can'))
RAW_GNSS_IN_SCHEMA = tuple(s for s in privacy.RAW_GNSS_SERVICES if s in _EVENT_FIELDS)
LOG_TEXT_SERVICES = ('logMessage', 'errorLogMessage')   # swaglog JSON: carries the dongle id and route folder on every line

# Android / AGNOS system log entries about the radio, Wi-Fi, Bluetooth or location are dropped at the internal level (the
# public level drops the whole service). The real 2018 comma2k19 log has telephony entries (RILJ, GsmSST) with the serving
# cell's identity (MCC-MNC, TAC, cell id, PCI): public cell databases turn that into a position, inside the trimmed start
# and end too. Matched case-insensitively on the tag or the message.
OS_LOG_RADIO_TAG = re.compile(r'ril|gsm|cdma|lte|wcdma|phone|telephony|cell|dct|sst|wifi|wlan|wpa|supplicant|bluetooth|' +
                              r'^bt|gnss|gps|location|nlp|modem|qmi|network|connectivity|netd|dhcp|imei|iccid|sim', re.I)
OS_LOG_RADIO_MSG = re.compile(r'cellloc|cellidentity|cellinfo|registration_state|\b(tac|lac|cid|pci|mcc|mnc)\b|ssid|' +
                              r'(?:[0-9a-f]{2}:){5}[0-9a-f]{2}|imei|iccid|imsi|latitude|longitude', re.I)

# VINs broadcast on CAN: 17 characters of ISO 3779 (no I, O or Q), found in one frame or in the concatenation of up to
# three constant frames on consecutive addresses (Toyota 0x580-0x582), or in a multiplexed constant message (first byte
# is the page, VW VIN_01). Frames whose payload is part of a found VIN are removed at the internal level.
VIN_RE = re.compile(rb'[A-HJ-NPR-Z0-9]{17}')
CAN_CONST_MAX_PAYLOADS = 4   # an address with at most this many distinct payloads over the route counts as constant
CAN_VIN_RUN = 3
VIN_FRAGMENT_MIN = 6

LIMITATIONS = [
  'Road video can still show a home, the user\'s own vehicle, bystanders and licence plates. It is excluded by default; if ' +
  'kept it needs human review and blurring. This tool does no recognition of any kind.',
  'Trimming hides the endpoints, not the habitual shape of a route: a home in the middle of a repeated drive needs --exclude. ' +
  'Stops longer than 10 minutes are reported as warnings.',
  'Reusing the same seed links releases to each other (same pseudonymous route id and dongle pseudonym).',
  'A redacted copy is not the original evidence: keep the sealed original privately; verify-lineage links the two.',
  'Video frames recorded inside removed GPS windows are listed in video_frames_in_trim_zones but are NOT cut.',
  'The internal level keeps raw CAN. VIN broadcasts are removed where they appear as ASCII (in one frame, in consecutive ' +
  'constant frames, or in a multiplexed message); a VIN split across unrelated addresses (e.g. GM) or encoded otherwise can ' +
  'remain, as can other vehicle data on the bus. The public level drops raw CAN.',
]


class UsageError(Exception):
  pass


# ---------------------------------------------------------------- small helpers

def _hmac(seed: bytes, msg: str) -> bytes:
  return hmac.new(seed, msg.encode('utf-8'), hashlib.sha256).digest()


def _base36(n: int) -> str:
  digits = '0123456789abcdefghijklmnopqrstuvwxyz'
  if n == 0:
    return '0'
  out = []
  while n:
    n, r = divmod(n, 36)
    out.append(digits[r])
  return ''.join(reversed(out))


def pseudonymous_route_id(seed: bytes, orig_route_id: str) -> str:
  """'<8 hex>--<10 base36>', matching segments.DEVICE_SEG_DIR so every tool runs on the output."""
  h = _hmac(seed, 'route:' + orig_route_id)
  return f'{int.from_bytes(h[:4], "big"):08x}--' + _base36(int.from_bytes(h[4:12], 'big'))[:10].rjust(10, '0')


def dongle_pseudonym(seed: bytes, dongle: str) -> str:
  return hmac.new(seed, dongle.encode('utf-8'), hashlib.sha256).hexdigest()[:16] if dongle else ''


def seed_check(seed: bytes) -> str:
  return hmac.new(seed, b'verify', hashlib.sha256).hexdigest()


def zones_commitment(seed: bytes, zones) -> str:
  """Commits to the exact user zones without revealing them (verify-lineage needs them passed again)."""
  canon = ev.canonical_json([[round(float(a), 9), round(float(b), 9), round(float(c), 6)] for a, b, c in zones])
  return hmac.new(seed, b'zones:' + canon, hashlib.sha256).hexdigest()


def git_host(remote: str) -> str:
  remote = (remote or '').strip()
  if not remote:
    return ''
  if '://' in remote:
    return urlparse(remote).hostname or ''
  if '@' in remote and ':' in remote:   # scp-like git@host:path
    return remote.split('@', 1)[1].split(':', 1)[0]
  return ''


def strip_userinfo(remote: str) -> str:
  """'https://user:token@host/x' -> 'https://host/x' (credentials never belong in a derivative)."""
  remote = (remote or '').strip()
  if '://' in remote:
    u = urlparse(remote)
    if u.username is not None or u.password is not None:
      host = u.hostname or ''
      netloc = host + (f':{u.port}' if u.port else '')
      return u._replace(netloc=netloc).geturl()
  return remote


def snap(lat: float, lon: float, grid_m: float) -> tuple[float, float]:
  """Snap to a metric grid anchored at the 0.1 degree tile corner: fixed origin, independent of the data."""
  lat0 = math.floor(lat * 10.0) / 10.0
  lon0 = math.floor(lon * 10.0) / 10.0
  e, n = geo.to_enu(lat0, lon0, lat, lon)
  e = math.floor(e / grid_m + 0.5) * grid_m
  n = math.floor(n / grid_m + 0.5) * grid_m
  return geo.from_enu(lat0, lon0, e, n)


def parse_zone(s: str) -> tuple[float, float, float]:
  try:
    a, b, c = (float(x) for x in s.split(','))
  except ValueError:
    raise argparse.ArgumentTypeError(f'expected LAT,LON,R (metres), got {s!r}') from None
  if not (-90 <= a <= 90 and -180 <= b <= 180) or not c > 0 or not all(math.isfinite(x) for x in (a, b, c)):
    raise argparse.ArgumentTypeError(f'zone out of range: {s!r}')
  return a, b, c


def _nonneg(s: str) -> float:
  try:
    v = float(s)
  except ValueError:
    raise argparse.ArgumentTypeError(f'expected a number, got {s!r}') from None
  if not (v >= 0 and math.isfinite(v)):
    raise argparse.ArgumentTypeError(f'expected a non-negative number, got {s!r}')
  return v


# ---------------------------------------------------------------- needles (identifiers and protected coordinates)

@dataclass
class Needles:
  """What must never appear in an output. Text needles are matched case-insensitively; values are never printed."""
  text: list[tuple[str, bytes]] = field(default_factory=list)     # (class, lowercase utf-8)
  coords: list[tuple[str, float, float, bool]] = field(default_factory=list)   # (class, lat, lon, search '%.4f' strings)

  def add_text(self, cls: str, value) -> None:
    if isinstance(value, (bytes, bytearray)):
      value = bytes(value).decode('utf-8', errors='ignore')
    v = (value or '').strip().strip('\x00')
    if len(v) < privacy.MIN_IDENTIFIER_LEN:
      return
    b = v.lower().encode('utf-8')
    if all(b != x for _, x in self.text):
      self.text.append((cls, b))

  def add_coord(self, cls: str, lat: float, lon: float, radius_m: float) -> None:
    self.coords.append((cls, float(lat), float(lon), radius_m >= COORD_STRING_MIN_RADIUS_M))

  def merge(self, other: 'Needles') -> None:
    for cls, b in other.text:
      if all(b != x for _, x in self.text):
        self.text.append((cls, b))
    for c in other.coords:
      if c not in self.coords:
        self.coords.append(c)

  def identifier_strings(self) -> list[str]:
    return [b.decode('utf-8') for _, b in self.text]


_SERIAL_TOKEN = re.compile(rb'[A-Za-z0-9]*\d[A-Za-z0-9]*')


def build_needles(init: InitInfo | None, vin: str | None, orig_route_id: str | None, route: segments.RouteFiles | None = None) -> Needles:
  """route adds the dongle ids in its folder and file names: logs without initData (2018 EON logs such as comma2k19) carry
  the dongle id only there and in every swaglog line (logMessage ctx.dongle_id)."""
  n = Needles()
  for seg in getattr(route, 'segments', None) or ():
    n.add_text('dongle_id', seg.dongle_hint)
  if init is not None:
    n.add_text('dongle_id', init.dongle_id)
    n.add_text('dongle_id', init.params.get('DongleId'))
    n.add_text('hardware_serial', init.params.get('HardwareSerial'))
    n.add_text('github_username', init.params.get('GithubUsername'))
    for a in init.kernel_args:
      if 'serialno=' in a:
        tail = a.split('serialno=', 1)[1].split()
        n.add_text('serial', tail[0] if tail else '')
    # serial-like tokens printed by sensitive diagnostic commands (lsblk, SOM ID, ...): >= 8 characters with a letter and
    # >= 4 digits, or >= 12 digits. Shorter all-digit tokens are block counts and sizes (df), which would match unrelated numbers.
    for k, v in sorted(init.commands.items()):
      if privacy.is_sensitive_command(k):
        for tok in _SERIAL_TOKEN.findall(bytes(v)):
          nd = sum(c in b'0123456789' for c in tok)
          if (len(tok) >= 8 and nd >= 4 and nd < len(tok)) or nd >= 12:
            n.add_text('command_serial', tok)
  n.add_text('vin', vin)
  for x in privacy.collect_identifiers(init, vin, route):
    n.add_text('identifier', x)
  n.add_text('route_id', orig_route_id)
  return n


def _coord_hits(data: bytes, lat: float, lon: float, strings: bool) -> bool:
  for a, b in ((lat, lon), (lon, lat)):
    if struct.pack('<dd', a, b) in data:
      return True
  if not strings:
    return False
  # '%.4f' as printed (rounded) and as the prefix of a longer decimal (truncated)
  lat_s = {f'{lat:.4f}'.encode(), f'{math.trunc(lat * 1e4) / 1e4:.4f}'.encode()}
  lon_s = {f'{lon:.4f}'.encode(), f'{math.trunc(lon * 1e4) / 1e4:.4f}'.encode()}
  for a in sorted(lat_s | lon_s):
    others = lon_s if a in lat_s else lat_s
    i = data.find(a)
    while i >= 0:
      win = data[max(0, i - COORD_STRING_WINDOW):i + len(a) + COORD_STRING_WINDOW]
      if any(b in win for b in others):
        return True
      i = data.find(a, i + 1)
  return False


def scan_bytes(data: bytes, needles: Needles) -> list[str]:
  """Classes of every needle found in data (never the values)."""
  hits: list[str] = []
  low = data.lower()
  for cls, b in needles.text:
    if b in low and cls not in hits:
      hits.append(cls)
  for cls, lat, lon, strings in needles.coords:
    if cls not in hits and _coord_hits(data, lat, lon, strings):
      hits.append(cls)
  return hits


def _file_bytes_for_scan(path: str) -> bytes:
  with open(path, 'rb') as f:
    raw = f.read()
  if raw.startswith(b'\x28\xb5\x2f\xfd'):
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw), read_across_frames=True) as r:
      return r.read()
  if raw.startswith(b'BZh'):
    return bz2.decompress(raw)
  return raw


def leak_scan(paths: list[str], needles: Needles, base: str) -> list[tuple[str, list[str]]]:
  out = []
  for p in sorted(paths):
    try:
      data = _file_bytes_for_scan(p)
    except (OSError, zstandard.ZstdError, ValueError) as e:
      out.append((os.path.relpath(p, base), [f'unreadable ({type(e).__name__})']))
      continue
    hits = scan_bytes(data, needles)
    if hits:
      out.append((os.path.relpath(p, base), hits))
  return out


def _all_files(d: str) -> list[str]:
  out = []
  for dirpath, dirnames, filenames in os.walk(d):
    dirnames.sort()
    for fn in sorted(filenames):
      out.append(os.path.join(dirpath, fn))
  return out


# ---------------------------------------------------------------- removal zones and windows

@dataclass(frozen=True)
class Zone:
  kind: str        # 'start', 'end', 'last_gps', 'user'
  lat: float
  lon: float
  radius_m: float


def _segment_in_circle(a: tuple[float, float], b: tuple[float, float], r: float) -> tuple[float, float] | None:
  """Parameter range [t0, t1] within [0, 1] where a + t (b - a) lies inside a circle of radius r at the origin (ENU)."""
  dx, dy = b[0] - a[0], b[1] - a[1]
  qa = dx * dx + dy * dy
  qb = 2 * (a[0] * dx + a[1] * dy)
  qc = a[0] * a[0] + a[1] * a[1] - r * r
  if qa < 1e-12:
    return (0.0, 1.0) if qc <= 0 else None
  disc = qb * qb - 4 * qa * qc
  if disc < 0:
    return None
  s = math.sqrt(disc)
  t0, t1 = (-qb - s) / (2 * qa), (-qb + s) / (2 * qa)
  t0, t1 = max(t0, 0.0), min(t1, 1.0)
  return (t0, t1) if t0 <= t1 else None


def merge_windows(ws: list[tuple[float, float]]) -> list[list[float]]:
  out: list[list[float]] = []
  for a, b in sorted(ws):
    if out and a <= out[-1][1]:
      out[-1][1] = max(out[-1][1], b)
    else:
      out.append([a, b])
  return out


@dataclass
class Survey:
  """What a first pass over EVERY log file that will be rewritten (rlog and qlog) finds. A truncated rlog must not hide the
  qlog's later GPS, and a later segment's initData may carry identifiers the first one lacks."""
  fixes: list[gnss.GpsFix]
  lo_s: float
  hi_s: float
  inits: list[InitInfo]
  vins: list[str]
  can_vins: list[str] = field(default_factory=list)
  can_vin_frames: frozenset = frozenset()   # (src, address, payload) of every CAN frame that carries part of a VIN
  fix_basis: dict[str, str] = field(default_factory=dict)   # GPS service -> 'flag' or 'evidence'


def _vin_ok(v: bytes) -> bool:
  return sum(c in b'0123456789' for c in v) >= 3 and any(65 <= c <= 90 for c in v)


def find_can_vins(payloads: dict[tuple[int, int], set[bytes]]) -> tuple[list[str], frozenset]:
  """VINs broadcast on CAN, from the distinct payloads seen per (bus, address) over the route.

  Returns the VINs and the (src, address, payload) frames that carry any part of them."""
  vins: list[str] = []
  frames_: set[tuple[int, int, bytes]] = set()

  def search(parts: list[tuple[int, int, bytes, int]]) -> None:
    # parts: (src, address, payload, offset of the payload's data in the concatenation)
    cat = b''.join(p[2][p[3]:] for p in parts)
    for m in VIN_RE.finditer(cat):
      v = m.group()
      if not _vin_ok(v):
        continue
      if v.decode() not in vins:
        vins.append(v.decode())
      pos = 0
      for src, addr, pl, off in parts:
        n = len(pl) - off
        if pos < m.end() and pos + n > m.start():
          frames_.add((src, addr, pl))
        pos += n

  const = {k: next(iter(v)) for k, v in payloads.items() if len(v) == 1}
  for (src, addr), pls in sorted(payloads.items()):
    for pl in sorted(pls):
      search([(src, addr, pl, 0)])
    if len(pls) <= CAN_CONST_MAX_PAYLOADS:   # multiplexed: first byte is the page index
      search([(src, addr, pl, 1) for pl in sorted(pls, key=lambda x: x[:1])])
    if (src, addr) in const:
      run = [(src, addr, const[(src, addr)], 0)]
      for k in range(1, CAN_VIN_RUN):
        nxt = (src, addr + k)
        if nxt not in const:
          break
        run.append((src, addr + k, const[nxt], 0))
      if len(run) > 1:
        search(run)
  return vins, frozenset(frames_)


def survey_logs(route: segments.RouteFiles) -> Survey:
  by_key: dict[tuple, gnss.GpsFix] = {}
  inits: list[InitInfo] = []
  seen_init: set[bytes] = set()
  vins: list[str] = []
  can_payloads: dict[tuple[int, int], set[bytes]] = {}
  lo = hi = None
  for seg in route.segments:
    for kind in LOG_KINDS:
      p = seg.files.get(kind)
      if not p:
        continue
      for mono, w, m in iter_timed(read_log(p).events):
        lo = mono if lo is None else min(lo, mono)
        hi = mono if hi is None else max(hi, mono)
        try:
          if w in privacy.GPS_SERVICES:
            f = gnss.normalize(w, mono, m)
            by_key.setdefault((w, mono, f.lat, f.lon), f)
          elif w == 'can':
            for c in m:
              s = can_payloads.setdefault((int(c.src), int(c.address)), set())
              if len(s) <= CAN_CONST_MAX_PAYLOADS:
                s.add(bytes(c.dat))
          elif w == 'initData':
            ii = init_info(m)
            if ii.raw not in seen_init:
              seen_init.add(ii.raw)
              inits.append(ii)
          elif w == 'carParams':
            v = str(m.carVin)
            if v and v not in vins:
              vins.append(v)
        except (capnp.KjException, AttributeError, ValueError, UnicodeDecodeError):
          continue
  fixes: list[gnss.GpsFix] = []
  basis: dict[str, str] = {}
  for svc in privacy.GPS_SERVICES:   # jump filtering within one source; the union keeps the earliest and latest fix of any
    # a stream that never logs its fix flag (2018 u-blox, Android) is judged by evidence, as load_drive does
    fx = gnss.apply_fix_evidence(sorted((f for (w, *_), f in by_key.items() if w == svc), key=lambda f: f.mono_s))
    if fx:
      basis[svc] = 'evidence' if any(f.fix_basis == 'evidence' for f in fx) else 'flag'
    fixes += gnss.filter_fixes(fx)[0]
  fixes.sort(key=lambda f: (f.mono_s, f.service))
  can_vins, can_frames = find_can_vins(can_payloads)
  return Survey(fixes, 0.0 if lo is None else max(0.0, lo / 1e9 - 1.0), 0.0 if hi is None else hi / 1e9 + 1.0, inits, vins,
                can_vins, can_frames, basis)


def survey_needles(sv: Survey, route: segments.RouteFiles, init: InitInfo | None = None, vin: str | None = None) -> Needles:
  """Every identifier of the route: initData of each segment, carParams VINs, VINs broadcast on CAN (and the printable
  pieces of the CAN frames that carry them, so the leak scan proves those frames are gone), dongle ids in file names."""
  needles = build_needles(init, vin, route.route_id, route)
  for ii in sv.inits:
    needles.merge(build_needles(ii, None, None))
  for v in sv.vins + sv.can_vins:
    needles.add_text('vin', v)
  for _, _, pl in sorted(sv.can_vin_frames):
    for tok in re.findall(rb'[A-HJ-NPR-Z0-9]{%d,}' % VIN_FRAGMENT_MIN, pl):
      needles.add_text('vin_can_fragment', tok)
  return needles


def last_gps_positions(inits: list[InitInfo]) -> list[tuple[float, float]]:
  out: list[tuple[float, float]] = []
  for ii in inits:
    lg = gnss.decode_last_gps(ii.params)
    if lg is not None and all(math.isfinite(x) for x in lg) and -90 <= lg[0] <= 90 and -180 <= lg[1] <= 180 and lg not in out:
      out.append(lg)
  return out


def remove_windows(fixes: list[gnss.GpsFix], zones: list[Zone], trim_m: float, lo: float, hi: float) -> list[list[float]]:
  """Mono-time windows [a, b] (s) to remove: wherever the interpolated track is inside a zone, plus the first and last
  trim_m of distance travelled. Before the first and after the last fix count as inside when the end fix is."""
  if not fixes:
    return [[lo, hi]]
  ws: list[tuple[float, float]] = []
  for z in zones:
    enu = [geo.to_enu(z.lat, z.lon, f.lat, f.lon) for f in fixes]
    for i, p in enumerate(enu):
      if math.hypot(*p) <= z.radius_m:
        ws.append((fixes[i].mono_s, fixes[i].mono_s))
    for i in range(len(fixes) - 1):
      r = _segment_in_circle(enu[i], enu[i + 1], z.radius_m)
      if r is not None:
        ta, dt = fixes[i].mono_s, fixes[i + 1].mono_s - fixes[i].mono_s
        ws.append((ta + r[0] * dt, ta + r[1] * dt))
    if math.hypot(*enu[0]) <= z.radius_m:
      ws.append((lo, fixes[0].mono_s))
    if math.hypot(*enu[-1]) <= z.radius_m:
      ws.append((fixes[-1].mono_s, hi))
  if trim_m > 0:
    # distance travelled along ONE receiver's track: interleaving two receivers (the 2018 log has 10 Hz u-blox and 1 Hz
    # Android fixes ~3 m apart) zig-zags between them and overstates the distance (1189 m vs 1011 m on comma2k19), which
    # would shorten the trimmed distance. Fixes of other receivers before or after this track are inside [lo, hi] anyway.
    by_svc: dict[str, list[gnss.GpsFix]] = {}
    for f in fixes:
      by_svc.setdefault(f.service, []).append(f)
    track = max(sorted(by_svc.items()), key=lambda kv: len(kv[1]))[1]
    cum = geo.cumulative_distance_m([f.lat for f in track], [f.lon for f in track])
    total = float(cum[-1])
    ts = [f.mono_s for f in track]

    def t_at(d: float) -> float:
      k = int(bisect.bisect_left(cum, d))
      if k <= 0:
        return ts[0]
      if k >= len(ts):
        return ts[-1]
      c0, c1 = float(cum[k - 1]), float(cum[k])
      frac = 0.0 if c1 <= c0 else (d - c0) / (c1 - c0)
      return ts[k - 1] + frac * (ts[k] - ts[k - 1])

    if total <= 2 * trim_m:
      ws.append((lo, hi))
    else:
      ws.append((lo, t_at(trim_m)))
      ws.append((t_at(total - trim_m), hi))
  return merge_windows(ws)


def in_windows(t: float, windows: list[list[float]], starts: list[float]) -> bool:
  i = bisect.bisect_right(starts, t) - 1
  return i >= 0 and windows[i][0] <= t <= windows[i][1]


def long_stops(fixes: list[gnss.GpsFix]) -> list[tuple[float, float]]:
  """(mono start, duration s) of stops or GPS gaps longer than LONG_STOP_S."""
  out = []
  run_start = None
  prev = None
  for f in fixes:
    if prev is not None and f.mono_s - prev.mono_s > LONG_STOP_S:
      out.append((prev.mono_s, f.mono_s - prev.mono_s))
    if f.speed < STOP_SPEED_MPS:
      run_start = f.mono_s if run_start is None else run_start
    else:
      if run_start is not None and prev is not None and prev.mono_s - run_start > LONG_STOP_S:
        out.append((run_start, prev.mono_s - run_start))
      run_start = None
    prev = f
  if run_start is not None and prev is not None and prev.mono_s - run_start > LONG_STOP_S:
    out.append((run_start, prev.mono_s - run_start))
  return out


# ---------------------------------------------------------------- policy and event rewrite

@dataclass(frozen=True)
class Policy:
  level: str = 'public'
  trim_m: float = 500.0
  zones: tuple[tuple[float, float, float], ...] = ()
  exclude_last_gps_m: float = 500.0
  grid_m: float = 0.0
  keep_video: bool = False

  def drop_services(self) -> tuple[str, ...]:
    s = set(privacy.DROP_SERVICES_ALWAYS) | set(RAW_GNSS_IN_SCHEMA) | set(EXTRA_DROP_ALWAYS)
    if self.level == 'public':
      s |= set(privacy.DROP_SERVICES_PUBLIC) | set(EXTRA_DROP_PUBLIC)
    return tuple(sorted(s))

  def to_record(self, seed: bytes) -> dict:
    return {'trim_m': self.trim_m, 'n_exclude_zones': len(self.zones), 'exclude_radii_m': [z[2] for z in self.zones],
            'exclude_zones_commitment': zones_commitment(seed, self.zones), 'exclude_last_gps_m': self.exclude_last_gps_m,
            'grid_m': self.grid_m, 'keep_video': self.keep_video, 'drop_services': list(self.drop_services())}


@dataclass
class RewriteCtx:
  policy: Policy
  seed: bytes
  needles: Needles
  drop: frozenset
  windows: list[list[float]]
  zones: list[Zone]
  per_service: dict = field(default_factory=dict)
  residual: Counter = field(default_factory=Counter)
  gps_removed: int = 0
  params_removed: set = field(default_factory=set)
  commands_removed: set = field(default_factory=set)
  new_route_id: str = ''
  can_vin_frames: frozenset = frozenset()
  can_frames_removed: int = 0
  os_log_radio_removed: int = 0
  log_text_scrubbed: int = 0

  def __post_init__(self):
    self.starts = [w[0] for w in self.windows]

  def count(self, svc: str, what: str) -> None:
    d = self.per_service.setdefault(svc, {'kept': 0, 'dropped': 0, 'modified': 0})
    d[what] += 1


def sensitive_param(key: str) -> bool:
  return key in privacy.SENSITIVE_PARAMS or key.startswith(SENSITIVE_PARAM_PREFIXES)


def edit_init(i, ctx: RewriteCtx) -> None:
  """Remove identifiers from an InitData builder in place (the caller compacts the message afterwards)."""
  public = ctx.policy.level == 'public'
  dongle = str(i.dongleId)
  i.dongleId = '' if public else dongle_pseudonym(ctx.seed, dongle)
  kargs = [str(a) for a in i.kernelArgs]
  keep = [a for a in kargs if not privacy.is_sensitive_kernel_arg(a)]
  if keep != kargs:
    i.kernelArgs = keep
  params = [(str(e.key), bytes(e.value)) for e in i.params.entries]
  if public:
    kept = [(k, v) for k, v in params if k in privacy.PUBLIC_PARAM_ALLOWLIST]
  else:
    kept = [(k, v) for k, v in params if not sensitive_param(k)]
  kept_keys = {k for k, _ in kept}
  ctx.params_removed.update(k for k, _ in params if k not in kept_keys)
  pe = i.params.init('entries', len(kept))
  for n, (k, v) in enumerate(kept):
    pe[n].key = k
    pe[n].value = v
  cmds = [(str(e.key), bytes(e.value)) for e in i.commands.entries]
  ckept = [] if public else [(k, v) for k, v in cmds if not privacy.is_sensitive_command(k)]
  ckept_keys = {k for k, _ in ckept}
  ctx.commands_removed.update(k for k, _ in cmds if k not in ckept_keys)
  ce = i.commands.init('entries', len(ckept))
  for n, (k, v) in enumerate(ckept):
    ce[n].key = k
    ce[n].value = v
  if public:
    i.gitRemote = git_host(str(i.gitRemote))
    if str(i.bootlogId):
      i.bootlogId = ''
  else:
    clean = strip_userinfo(str(i.gitRemote))
    if residual_identifier(clean.encode('utf-8'), ctx.needles):   # e.g. github.com/<username>/openpilot: keep only the host
      clean = git_host(clean)
    if clean != str(i.gitRemote):
      i.gitRemote = clean
  dep = i.deprecated
  if str(dep.gctx):
    dep.gctx = ''
  for f in ('pandaInfo', 'androidBuildInfo', 'androidSensors', 'chffrAndroidExtra', 'iosBuildInfo', 'androidProperties'):
    try:
      if dep._has(f):
        dep.disown(f)
    except (capnp.KjException, AttributeError, ValueError):
      pass


def edit_car_params(cp) -> bool:
  changed = bool(str(cp.carVin)) or len(cp.carFw) > 0
  cp.carVin = ''
  cp.init('carFw', 0)
  return changed


def edit_device_state(ds) -> bool:
  ni = ds.networkInfo
  if not (str(ni.technology) or str(ni.operator) or str(ni.band) or int(ni.channel) or str(ni.extra)):
    return False
  ni.technology = ''
  ni.operator = ''
  ni.band = ''
  ni.channel = 0
  ni.extra = ''
  return True


def scrub_log_text(text: str, ctx: RewriteCtx) -> str:
  """A swaglog line with every identifier replaced: the dongle id by its pseudonym (as in initData), the original route
  name by the pseudonymous one, anything else by 'REDACTED'. Longest needles first, case-insensitive."""
  low = text.lower()
  if not any(b.decode('utf-8') in low for _, b in ctx.needles.text):
    return text
  for cls, b in sorted(ctx.needles.text, key=lambda x: -len(x[1])):
    v = b.decode('utf-8')
    if v not in text.lower():
      continue
    if cls in ('dongle_id', 'identifier') and re.fullmatch(r'[0-9a-f]{16}', v):
      new = dongle_pseudonym(ctx.seed, v)
    elif cls == 'route_id' and ctx.new_route_id:
      new = ctx.new_route_id
    else:
      new = 'REDACTED'
    text = re.sub(re.escape(v), new, text, flags=re.I)
  return text


def os_log_radio(entry) -> bool:
  """True for an Android/AGNOS system log entry about the radio, Wi-Fi, Bluetooth or location (see OS_LOG_RADIO_TAG)."""
  return bool(OS_LOG_RADIO_TAG.search(str(entry.tag)) or OS_LOG_RADIO_MSG.search(str(entry.message)))


def residual_identifier(data: bytes, needles: Needles) -> bool:
  low = data.lower()
  return any(b in low for _, b in needles.text)


def _position_of(w: str, m) -> tuple[float, float] | None:
  if w == 'liveLocationKalmanDEPRECATED':
    v = list(m.positionGeodetic.value)
    return (float(v[0]), float(v[1])) if len(v) >= 2 else None
  return float(m.latitude), float(m.longitude)


def rewrite_events(events, ctx: RewriteCtx) -> list[bytes]:
  out: list[bytes] = []
  pol = ctx.policy
  for e in events:
    try:
      w = e.which()
      mono_s = int(e.logMonoTime) / 1e9
    except (capnp.KjException, ValueError):
      ctx.count('(unreadable)', 'dropped')
      continue
    if w in ctx.drop:
      ctx.count(w, 'dropped')
      continue
    b = None
    modified = False
    try:
      if w in POSITION_SERVICES:
        m = getattr(e, w)
        pos = _position_of(w, m)
        inside = pos is not None and any(geo.haversine_m(pos[0], pos[1], z.lat, z.lon) <= z.radius_m for z in ctx.zones)
        if inside or in_windows(mono_s, ctx.windows, ctx.starts) or (pol.grid_m > 0 and w == 'liveLocationKalmanDEPRECATED'):
          # liveLocationKalman also carries ECEF position and velocity that cannot be snapped consistently: dropped when gridding
          ctx.gps_removed += 1
          ctx.count(w, 'dropped')
          continue
        if pol.grid_m > 0 and pos is not None and not (pos[0] == 0 and pos[1] == 0):
          lat_s, lon_s = snap(pos[0], pos[1], pol.grid_m)
          if any(geo.haversine_m(lat_s, lon_s, z.lat, z.lon) <= z.radius_m for z in ctx.zones):
            # snapping moved a point just outside a zone into it: removed rather than published inside the zone
            ctx.gps_removed += 1
            ctx.count(w, 'dropped')
            continue
          b = e.as_builder()
          g = getattr(b, w)
          g.latitude, g.longitude = lat_s, lon_s
          modified = True
      elif w == 'operatingSystemLog' and os_log_radio(e.operatingSystemLog):
        ctx.os_log_radio_removed += 1
        ctx.count(w, 'dropped')
        continue
      elif w in LOG_TEXT_SERVICES:
        text = str(getattr(e, w))
        clean = scrub_log_text(text, ctx)
        if clean != text:
          b = e.as_builder()
          setattr(b, w, clean)
          modified = True
          ctx.log_text_scrubbed += 1
      elif w == 'can' and ctx.can_vin_frames:
        frames_ = list(e.can)
        kept = [c for c in frames_ if (int(c.src), int(c.address), bytes(c.dat)) not in ctx.can_vin_frames]
        if len(kept) != len(frames_):
          ctx.can_frames_removed += len(frames_) - len(kept)
          b = e.as_builder()
          b.can = kept
          modified = True
      elif w == 'thumbnail' and in_windows(mono_s, ctx.windows, ctx.starts):
        ctx.count(w, 'dropped')   # road images inside a removed window may show home (internal level; public drops all)
        continue
      elif w in ROAD_CAMERA_STATES and len(getattr(e, w).image) > 0 and (not pol.keep_video or in_windows(mono_s, ctx.windows, ctx.starts)):
        # FrameData.image is a road frame embedded in the log: video, so only with --keep-video and never inside a removed window
        b = e.as_builder()
        getattr(b, w).image = b''
        modified = True
      elif w == 'initData':
        b = e.as_builder()
        edit_init(b.initData, ctx)
        modified = True
      elif w == 'carParams':
        b = e.as_builder()
        modified = edit_car_params(b.carParams)
      elif w == 'deviceState':
        b = e.as_builder()
        modified = edit_device_state(b.deviceState)
      if b is None:
        b = e.as_builder()
      # editing a builder leaves the old Text/Data in the message arena; copy() re-serializes only reachable data
      data = (b.copy() if modified else b).to_bytes()
    except (capnp.KjException, AttributeError, ValueError, IndexError):
      ctx.count(w, 'dropped')
      continue
    if residual_identifier(data, ctx.needles):
      ctx.residual[w] += 1
      ctx.count(w, 'dropped')
      continue
    ctx.count(w, 'modified' if modified else 'kept')
    out.append(data)
  return out


# ---------------------------------------------------------------- logs

@dataclass
class LogsResult:
  code: int
  out_dir: str
  redaction: dict | None = None
  messages: list[str] = field(default_factory=list)


def _say(quiet: bool, msg: str, err: bool = False) -> None:
  if not quiet:
    print(msg, file=sys.stderr if err else sys.stdout)


def _src_dir(src: str) -> str:
  return os.path.abspath(src if os.path.isdir(src) else os.path.dirname(src))


def _ranges(pairs: list[tuple[int, int]]) -> list[list[int]]:
  out: list[list[int]] = []
  for seg, idx in sorted(set(pairs)):
    if out and out[-1][0] == seg and idx == out[-1][2] + 1:
      out[-1][2] = idx
    else:
      out.append([seg, idx, idx])
  return out


def _remux_qcamera(src: str, dst: str) -> None:
  ff = shutil.which('ffmpeg') or ('/usr/bin/ffmpeg' if os.path.exists('/usr/bin/ffmpeg') else None)
  if ff is None:
    raise UsageError('--keep-video needs ffmpeg to strip audio and metadata from qcamera.ts')
  cmd = [ff, '-v', 'error', '-y', '-i', src, '-map', '0:v', '-c', 'copy', '-an', '-map_metadata', '-1', '-fflags', '+bitexact',
         '-f', 'mpegts', dst]
  r = subprocess.run(cmd, capture_output=True)
  if r.returncode != 0:
    raise RuntimeError(f'ffmpeg failed to remux qcamera.ts: {r.stderr.decode(errors="replace").strip()[:200]}')


def _write_zst(path: str, chunks: list[bytes]) -> None:
  data = zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(b''.join(chunks))
  tmp = path + '.tmp'
  with open(tmp, 'wb') as f:
    f.write(data)
  os.replace(tmp, path)


def _provenance(init: InitInfo | None) -> dict:
  if init is None:
    return {}
  return {'device_type': init.device_type, 'version': init.version, 'git_commit': init.git_commit, 'git_branch': init.git_branch,
          'git_remote_host_only': git_host(init.git_remote), 'dirty': init.dirty, 'kernel_version': init.kernel_version.strip()}


def redact_logs(route: segments.RouteFiles, src_dir: str, out_dir: str, policy: Policy, seed: bytes, operator: str = '',
                custody: bool = True, quiet: bool = False) -> LogsResult:
  """Write the redacted copy of `route` into out_dir (which must not exist or be empty)."""
  out_dir = os.path.abspath(out_dir)
  if os.path.exists(out_dir) and (not os.path.isdir(out_dir) or os.listdir(out_dir)):
    raise UsageError(f'{out_dir} exists and is not empty; choose a new output folder')
  real_src = os.path.realpath(src_dir)
  if os.path.commonpath([out_dir, src_dir]) == src_dir or os.path.commonpath([os.path.realpath(out_dir), real_src]) == real_src:
    # the output folders are route folders too: inside SRC they would make SRC hold two routes
    raise UsageError('OUT must not be SRC or a folder inside it')

  drive = load_drive(route, 'rlog', services={'encode'})
  init = drive.init
  survey = survey_logs(route)
  needles = survey_needles(survey, route, init, drive.car_vin)
  new_id = pseudonymous_route_id(seed, route.route_id)

  fixes = survey.fixes
  lo, hi = survey.lo_s, survey.hi_s
  zones: list[Zone] = []
  warn: list[str] = []
  if policy.level == 'public' and policy.trim_m <= 0:
    warn.append('--trim-m 0 at the public level: the first and last positions of the drive are published unless another zone covers them')
  if fixes and policy.trim_m > 0:
    zones.append(Zone('start', fixes[0].lat, fixes[0].lon, policy.trim_m))
    zones.append(Zone('end', fixes[-1].lat, fixes[-1].lon, policy.trim_m))
  last_gps_all = last_gps_positions(survey.inits if survey.inits else ([init] if init is not None else [])) \
    if policy.exclude_last_gps_m > 0 else []
  last_gps = last_gps_all[0] if last_gps_all else None
  if policy.exclude_last_gps_m > 0 and last_gps is None:
    warn.append('no decodable LastGPSPosition in initData; nothing excluded for --exclude-last-gps (use --exclude LAT,LON,R)'
                if survey.inits or init is not None else
                'these logs have no initData (2018 logs, or logs re-written by a replay), so the stored last parked position ' +
                'cannot be read; nothing excluded for --exclude-last-gps (use --exclude LAT,LON,R for home)')
  for lg in last_gps_all:
    zones.append(Zone('last_gps', lg[0], lg[1], policy.exclude_last_gps_m))
  for a, b_, c in policy.zones:
    zones.append(Zone('user', a, b_, c))
  for z in zones:
    cls = {'start': 'start_coordinates', 'end': 'end_coordinates', 'last_gps': 'home_coordinates', 'user': 'exclusion_zone_coordinates'}[z.kind]
    needles.add_coord(cls, z.lat, z.lon, z.radius_m)
  if not fixes:
    warn.append('no usable GPS fixes: every position-bearing event is removed')
  windows = remove_windows(fixes, zones, policy.trim_m, lo, hi)
  for t0, dur in long_stops(fixes):
    if not in_windows(t0, windows, [w[0] for w in windows]):
      warn.append(f'long stop or GPS gap of {dur / 60:.0f} min at mono {t0:.0f} s outside the removed windows ' +
                  '(possible residence or workplace): consider --exclude')

  # video frames recorded inside removed windows
  starts = [w[0] for w in windows]
  vframes: dict[str, list[list[int]]] = {}
  for cam in ('fcamera', 'ecamera', 'qcamera'):
    table = frames.build_frame_table(drive.encode.get(frames.CAMERA_ENCODE_SERVICE[cam], []), cam)
    hits = [(f.seg_num, f.frame_idx) for f in table if in_windows(f.ts_sof / 1e9, windows, starts)]
    if hits:
      vframes[cam] = _ranges(hits)

  ctx = RewriteCtx(policy, seed, needles, frozenset(policy.drop_services()), windows, zones, new_route_id=new_id,
                   can_vin_frames=survey.can_vin_frames)
  truncated: list[dict] = []
  commitments: list[dict] = []
  outputs: list[str] = []
  os.makedirs(out_dir, exist_ok=True)
  try:
    for seg in route.segments:
      sd = os.path.join(out_dir, f'{new_id}--{seg.seg_num}')
      os.makedirs(sd, exist_ok=True)
      for role in sorted(seg.files):
        commitments.append({'role': role, 'seg': seg.seg_num,
                            'commitment': hashlib.sha256(seed + ev.sha256_file(seg.files[role]).encode('ascii')).hexdigest()})
      for kind in LOG_KINDS:
        p = seg.files.get(kind)
        if not p:
          continue
        rr = read_log(p)
        if rr.truncated or rr.events_parsed == 0:   # an empty log is recorded too: its segment's data is simply absent
          truncated.append({'seg': seg.seg_num, 'role': kind, 'events_parsed': rr.events_parsed, 'decompress_complete': rr.decompress_complete,
                            'parse_complete': rr.parse_complete})
          _say(quiet, f'warning: seg {seg.seg_num} {kind} is truncated or damaged; {rr.events_parsed} parsed events were redacted', True)
        with warnings.catch_warnings():
          warnings.filterwarnings('ignore', message='This message has already been written once')
          chunks = rewrite_events(rr.events, ctx)
        dst = os.path.join(sd, f'{kind}.zst')
        _write_zst(dst, chunks)
        outputs.append(dst)
      if policy.keep_video:
        for role in ROAD_VIDEO:
          if role in seg.files:
            dst = os.path.join(sd, os.path.basename(seg.files[role]))
            shutil.copyfile(seg.files[role], dst)
            outputs.append(dst)
        if 'qcamera' in seg.files:
          dst = os.path.join(sd, 'qcamera.ts')
          _remux_qcamera(seg.files['qcamera'], dst)
          outputs.append(dst)

    man_src = os.path.join(src_dir, MANIFEST)
    orig_manifest = ev.sha256_file(man_src) if os.path.isfile(man_src) else None
    red = {
      'schema': SCHEMA, 'tool': TOOL, 'tool_version': TOOLKIT_VERSION, 'level': policy.level, 'route_id': new_id,
      'policy': policy.to_record(seed), 'seed_check': seed_check(seed),
      'original': {'route_id_hash': ev.salted_hash(route.route_id, seed), 'manifest_sha256': orig_manifest,
                   'file_commitments': commitments, 'commitment_rule': 'sha256(seed_utf8 || original_file_sha256_hex_ascii)'},
      'per_service': {k: ctx.per_service[k] for k in sorted(ctx.per_service)},
      'dropped_residual_identifier': {k: ctx.residual[k] for k in sorted(ctx.residual)},
      'gps_removed': {'n_points': ctx.gps_removed, 'windows_mono': [[round(a, 3), round(b, 3)] for a, b in windows],
                      'zone_kinds': sorted({z.kind for z in zones}), 'last_gps_position_found': last_gps is not None},
      'gps_fix_basis': {k: survey.fix_basis[k] for k in sorted(survey.fix_basis)},
      'params_removed': sorted(ctx.params_removed), 'commands_removed': len(ctx.commands_removed),
      'identifiers': {'classes': sorted({c for c, _ in needles.text}), 'vin_broadcast_on_can': bool(survey.can_vins),
                      'can_vin_frames_removed': ctx.can_frames_removed, 'os_log_radio_entries_dropped': ctx.os_log_radio_removed,
                      'log_lines_scrubbed': ctx.log_text_scrubbed},
      'truncated_inputs': truncated, 'missing_segments': list(route.missing),
      'video': {'written': policy.keep_video,
                'note': ('road video copied byte-for-byte (fcamera/ecamera) and qcamera.ts remuxed without audio or metadata; ' +
                         'dcamera (cabin) is never copied') if policy.keep_video else
                        'no video written (run with --keep-video to include road video; dcamera is never copied)'},
      'video_frames_in_trim_zones': vframes,
      'outputs': [{'relpath': os.path.relpath(p, out_dir), 'sha256': ev.sha256_file(p)} for p in sorted(outputs)],
      'warnings': warn, 'limitations': LIMITATIONS,
    }
    red_path = os.path.join(out_dir, REDACTION)
    red_sha = ev.write_canonical(red_path, red)

    hits = leak_scan(_all_files(out_dir), needles, out_dir)
    if hits:
      return _leak_abort(out_dir, hits, quiet)

    if custody:
      # sealed the way evidence.py seal does (integrity report, manifest, ledger opened by a 'seal' entry), so that a
      # recipient's `evidence.py verify` checks the published copy
      from openpilot.tools.osint import evidence as evidence_tool
      a = evidence_tool.analyze(segments.resolve_inputs([out_dir]), out_dir, 'rlog', True, False, {'command': 'redact'})
      sealed = ev.utc_now_iso()
      rep_path = os.path.join(out_dir, REPORT)
      a.report.generated_utc = sealed
      a.report.to_json(rep_path)
      with open(rep_path, encoding='utf-8') as f:
        rdig = evidence_tool.report_digest(json.load(f))
      man = _build_manifest(out_dir, new_id, route, operator, init, red_sha, orig_manifest, outputs)
      man.update({'sealed_utc': sealed, 'report_sha256': rdig, 'report_digest_excludes': ['generated_utc'],
                  'integrity_summary': evidence_tool.summary_by_check(a.report.checks)})
      man_path = os.path.join(out_dir, MANIFEST)
      ev.write_canonical(man_path, man)
      digest = ev.sha256_file(man_path)
      with open(os.path.join(out_dir, MANIFEST_SHA), 'w', encoding='utf-8') as f:
        f.write(f'{digest}  {MANIFEST}\n')
      ev.Ledger(os.path.join(out_dir, CUSTODY)).append(
        operator, 'seal', [], [man_path, rep_path, red_path], TOOL,
        note='publication-safe derivative made by redaction; the original is kept privately',
        extra={'original_manifest_sha256': orig_manifest, 'redaction_sha256': red_sha, 'manifest_sha256': digest,
               'derived_by': 'redaction'})
      hits = leak_scan([man_path, rep_path, os.path.join(out_dir, CUSTODY)], needles, out_dir)
      if hits:
        return _leak_abort(out_dir, hits, quiet)
      src_ledger = os.path.join(src_dir, CUSTODY)
      if os.path.isfile(src_ledger):
        inputs = [seg.files[r] for seg in route.segments for r in sorted(seg.files)]
        ev.Ledger(src_ledger).append(operator, 'redacted export', inputs, _all_files(out_dir), TOOL,
                                     extra={'redaction_sha256': red_sha, 'level': policy.level})
  except BaseException:
    shutil.rmtree(out_dir, ignore_errors=True)
    raise

  res = LogsResult(EX_OK, out_dir, red)
  _say(quiet, f'redacted route -> {new_id} ({len(route.segments)} segments, level {policy.level}) in {out_dir}')
  _say(quiet, f'GPS: {ctx.gps_removed} position events removed in {len(windows)} window(s)')
  dropped = {k: v['dropped'] for k, v in red['per_service'].items() if v['dropped']}
  _say(quiet, 'dropped: ' + (', '.join(f'{k}={v}' for k, v in dropped.items()) or 'nothing'))
  if ctx.residual:
    _say(quiet, f'warning: {sum(ctx.residual.values())} event(s) still contained an identifier after editing and were dropped: ' +
         ', '.join(f'{k}={v}' for k, v in sorted(ctx.residual.items())), True)
  for w in warn:
    _say(quiet, f'warning: {w}', True)
  if vframes:
    n = sum(b - a + 1 for rs in vframes.values() for _, a, b in rs)
    _say(quiet, f'WARNING: {n} video frame(s) were recorded inside removed GPS windows (listed in {REDACTION} ' +
         'video_frames_in_trim_zones). They may show a home or workplace and must be cut or reviewed by a person' +
         (' before publishing the video.' if policy.keep_video else ' if video is ever published.'), True)
  _say(quiet, 'limitations:')
  for lim in LIMITATIONS:
    _say(quiet, f'  - {lim}')
  return res


def _leak_abort(out_dir: str, hits: list[tuple[str, list[str]]], quiet: bool) -> LogsResult:
  shutil.rmtree(out_dir, ignore_errors=True)
  for rel, cls in hits:
    _say(quiet, f'LEAK: {rel} contains {", ".join(cls)}', True)
  _say(quiet, f'leak scan failed: {out_dir} was deleted; nothing was published', True)
  return LogsResult(EX_LEAK, out_dir, None, [f'{rel}: {",".join(c)}' for rel, c in hits])


def _build_manifest(out_dir: str, new_id: str, route: segments.RouteFiles, operator: str, init: InitInfo | None, red_sha: str,
                    orig_manifest: str | None, outputs: list[str]) -> dict:
  roles = {'rlog.zst': 'rlog', 'qlog.zst': 'qlog', 'fcamera.hevc': 'fcamera', 'ecamera.hevc': 'ecamera', 'qcamera.ts': 'qcamera'}
  segs = []
  for seg in route.segments:
    sd = f'{new_id}--{seg.seg_num}'
    files = []
    for p in sorted(x for x in outputs if os.path.basename(os.path.dirname(x)) == sd):
      files.append({'relpath': os.path.relpath(p, out_dir), 'role': roles.get(os.path.basename(p), 'other'), 'bytes': os.path.getsize(p),
                    'sha256': ev.sha256_file(p)})
    segs.append({'seg_num': seg.seg_num, 'dir': sd, 'lock_present': False, 'start_sentinel': None, 'end_sentinel': None,
                 'events_parsed': {'rlog': None, 'qlog': None}, 'files': files})
  return {
    'schema': MANIFEST_SCHEMA, 'tool': TOOL, 'tool_version': TOOLKIT_VERSION, 'hash_alg': 'sha256', 'case_id': None,
    'sealed_utc': ev.utc_now_iso(), 'operator': operator, 'route_id': new_id, 'segments': segs, 'missing_segments': list(route.missing),
    'provenance': _provenance(init), 'integrity_summary': {}, 'report_sha256': None, 'dongle_id_hash': None,
    'derived_from': {'kind': 'redaction', 'redaction_sha256': red_sha, 'original_manifest_sha256': orig_manifest},
    'extra_files': [{'relpath': REDACTION, 'sha256': red_sha, 'sha256_of': 'canonical JSON without the trailing newline'}],
  }


def _resolve(paths: list[str], route_id: str | None) -> segments.RouteFiles:
  for p in paths:
    if not os.path.exists(p):
      raise UsageError(f'{p}: no such file or directory')
  try:
    return segments.resolve_inputs(paths, route_id)
  except ValueError as e:
    raise UsageError(str(e)) from e


def _check_seed(seed: str) -> None:
  if not seed:
    raise UsageError('--seed must not be empty (an empty HMAC key makes the pseudonyms guessable)')
  if len(seed) < MIN_SEED_WARN_LEN:
    print(f'warning: --seed is shorter than {MIN_SEED_WARN_LEN} characters; anyone holding a candidate original could guess it ' +
          'and confirm the link to the published copy. Use a long random secret and keep it private.', file=sys.stderr)


def cmd_logs(args) -> int:
  _check_seed(args.seed)
  route = _resolve([args.src], args.route)
  policy = Policy(args.level, args.trim_m, tuple(args.exclude or ()), args.exclude_last_gps, args.grid_m, args.keep_video)
  return redact_logs(route, _src_dir(args.src), args.out, policy, args.seed.encode('utf-8'), args.operator).code


# ---------------------------------------------------------------- verify-lineage

def cmd_verify_lineage(args) -> int:
  _check_seed(args.seed)
  red_path = os.path.join(args.redacted, REDACTION)
  if not os.path.isfile(red_path):
    raise UsageError(f'{red_path} not found')
  with open(red_path, encoding='utf-8') as f:
    stored = json.load(f)
  if stored.get('schema') != SCHEMA:
    raise UsageError(f'{red_path}: schema {stored.get("schema")!r}, expected {SCHEMA!r}')
  seed = args.seed.encode('utf-8')
  if not hmac.compare_digest(seed_check(seed), str(stored.get('seed_check', ''))):
    raise UsageError('--seed does not match the seed used for this redaction (seed_check differs)')
  pol = stored['policy']
  zones = tuple(args.exclude or ())
  if [z[2] for z in zones] != pol.get('exclude_radii_m') or zones_commitment(seed, zones) != pol.get('exclude_zones_commitment'):
    raise UsageError(f'the --exclude zones differ from the ones used ({pol.get("n_exclude_zones")} zone(s) with radii ' +
                     f'{pol.get("exclude_radii_m")} m); pass the same zones in the same order')
  policy = Policy(stored['level'], float(pol['trim_m']), zones, float(pol['exclude_last_gps_m']), float(pol['grid_m']), bool(pol['keep_video']))
  if list(policy.drop_services()) != pol.get('drop_services'):
    print('note: this toolkit version drops a different set of services than the one that made the redaction; hashes will differ')

  if not os.path.exists(args.orig):
    raise UsageError(f'{args.orig}: no such file or directory')
  want = stored['original']['route_id_hash']
  cands = [r for r in segments.discover(args.orig) if ev.salted_hash(r.route_id, seed) == want] if os.path.isdir(args.orig) else []
  if args.route is not None or not cands:
    try:
      r = segments.resolve_inputs([args.orig], args.route)
      cands = [r] if ev.salted_hash(r.route_id, seed) == want else []
    except ValueError:
      cands = []
  if not cands:
    print(f'MISMATCH: no route in {args.orig} has the original route id committed in {REDACTION}')
    return EX_LINEAGE
  route = cands[0]

  ok = True
  stored_commit = {(c['seg'], c['role']): c['commitment'] for c in stored['original'].get('file_commitments', [])}
  for seg in route.segments:
    for role in sorted(seg.files):
      c = hashlib.sha256(seed + ev.sha256_file(seg.files[role]).encode('ascii')).hexdigest()
      if stored_commit.pop((seg.seg_num, role), None) != c:
        ok = False
        print(f'ORIGINAL DIFFERS: seg {seg.seg_num} {role} does not match the committed original file')
  for (sn, role) in sorted(stored_commit):
    ok = False
    print(f'ORIGINAL MISSING: seg {sn} {role}')

  with tempfile.TemporaryDirectory(prefix='osint-lineage-') as td:
    out = os.path.join(td, 'out')
    res = redact_logs(route, _src_dir(args.orig), out, policy, seed, custody=False, quiet=True)
    if res.code != EX_OK or res.redaction is None:
      print(f'MISMATCH: re-running the redaction failed its leak scan ({"; ".join(res.messages)})')
      return EX_LINEAGE
    recomputed = {o['relpath']: o['sha256'] for o in res.redaction['outputs']}
    if ev.canonical_json(res.redaction) != ev.canonical_json(stored):
      diff = sorted(k for k in set(stored) | set(res.redaction) if stored.get(k) != res.redaction.get(k))
      ok = False
      print(f'DIFFERS: {REDACTION} (fields: {", ".join(diff)})')
  stored_out = {o['relpath']: o['sha256'] for o in stored.get('outputs', [])}
  for rel in sorted(set(stored_out) | set(recomputed)):
    p = os.path.join(args.redacted, rel)
    inside = not os.path.isabs(rel) and os.path.commonpath([os.path.abspath(p), os.path.abspath(args.redacted)]) == \
      os.path.abspath(args.redacted)
    actual = ev.sha256_file(p) if inside and os.path.isfile(p) else None
    s, r = stored_out.get(rel), recomputed.get(rel)
    if s is not None and s == r == actual:
      print(f'MATCH    {rel}')
    else:
      ok = False
      why = []
      if not inside:
        why.append('path points outside the redacted folder')
      elif actual is None:
        why.append('missing from the redacted folder')
      elif actual != s:
        why.append('file changed since redaction')
      if r is None:
        why.append('not produced by re-running')
      elif s != r:
        why.append('re-run gives different bytes')
      print(f'DIFFERS  {rel} ({"; ".join(why)})')
  listed = {os.path.normpath(k) for k in stored_out}
  for p in _all_files(args.redacted):
    rel = os.path.normpath(os.path.relpath(p, args.redacted))
    if os.path.dirname(rel) and rel not in listed:
      ok = False
      print(f'EXTRA    {rel} (not in {REDACTION} outputs)')
  print('LINEAGE CONFIRMED: the redacted copy derives from this original with this seed and policy' if ok else
        'LINEAGE NOT CONFIRMED')
  return EX_OK if ok else EX_LINEAGE


# ---------------------------------------------------------------- geo (derived files)

@dataclass
class GeoRules:
  zones: list[Zone]
  trim_m: float
  grid_m: float
  needles: Needles
  # per-file, set from the file's own track:
  start: tuple[float, float] | None = None
  end: tuple[float, float] | None = None
  total_m: float = 0.0
  counts: Counter = field(default_factory=Counter)

  def remove(self, lat: float, lon: float, cum: float | None) -> bool:
    if self._remove(lat, lon, cum):
      return True
    if self.grid_m > 0 and self._remove(*snap(lat, lon, self.grid_m), None):
      # a point just outside a zone whose grid cell centre lies inside it is removed, never published inside the zone
      self.counts['snapped_into_zone'] += 1
      return True
    return False

  def _remove(self, lat: float, lon: float, cum: float | None) -> bool:
    if not (math.isfinite(lat) and math.isfinite(lon)):
      self.counts['non_finite'] += 1
      return True
    for z in self.zones:
      if geo.haversine_m(lat, lon, z.lat, z.lon) <= z.radius_m:
        self.counts['exclude_zone' if z.kind == 'user' else f'route_{z.kind}'] += 1
        return True
    if self.trim_m > 0:
      if (cum is not None and cum < self.trim_m) or (self.start is not None and geo.haversine_m(lat, lon, *self.start) < self.trim_m):
        self.counts['trim_start'] += 1
        return True
      if (cum is not None and cum > self.total_m - self.trim_m) or (self.end is not None and geo.haversine_m(lat, lon, *self.end) < self.trim_m):
        self.counts['trim_end'] += 1
        return True
    return False

  def out(self, lat: float, lon: float) -> tuple[float, float]:
    return snap(lat, lon, self.grid_m) if self.grid_m > 0 else (lat, lon)

  def set_track(self, pts: list[tuple[float, float]]) -> list[float]:
    if not pts:
      self.start = self.end = None
      self.total_m = 0.0
      return []
    cum = geo.cumulative_distance_m([p[0] for p in pts], [p[1] for p in pts])
    self.start, self.end, self.total_m = pts[0], pts[-1], float(cum[-1])
    return [float(c) for c in cum]

  def tainted(self, value) -> bool:
    s = json.dumps(value, ensure_ascii=False, default=str).lower().encode('utf-8') if not isinstance(value, str) else value.lower().encode('utf-8')
    return any(b in s for _, b in self.needles.text)


def strip_props(d: dict, rules: GeoRules) -> dict:
  out = {}
  for k, v in d.items():
    if str(k).lower() in STRIP_PROPS or rules.tainted(k) or (not isinstance(v, dict) and rules.tainted(v)):
      rules.counts['properties_stripped'] += 1
      continue
    out[k] = strip_props(v, rules) if isinstance(v, dict) else v
  return out


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
  out, start = [], None
  for i, keep in enumerate(flags + [False]):
    if keep and start is None:
      start = i
    elif not keep and start is not None:
      out.append((start, i))
      start = None
  return out


def _coord_ok(c) -> bool:
  return isinstance(c, (list, tuple)) and len(c) >= 2 and all(isinstance(x, (int, float)) for x in c[:2])


def redact_geojson(fc: dict, rules: GeoRules) -> dict:
  if fc.get('type') != 'FeatureCollection' or not isinstance(fc.get('features'), list):
    raise UsageError('GeoJSON input must be a FeatureCollection')
  feats = fc['features']
  # concatenated track of every LineString / MultiLineString part, in file order
  track: list[tuple[float, float]] = []
  where: list[tuple[int, int, int]] = []
  for fi, f in enumerate(feats):
    g = (f or {}).get('geometry') or {}
    parts = [g.get('coordinates')] if g.get('type') == 'LineString' else (g.get('coordinates') or []) if g.get('type') == 'MultiLineString' else []
    for pi, part in enumerate(parts):
      for ci, c in enumerate(part or []):
        if _coord_ok(c):
          track.append((float(c[1]), float(c[0])))
          where.append((fi, pi, ci))
  cum_list = rules.set_track(track)
  cum = dict(zip(where, cum_list, strict=True))

  def pt(c):
    lat, lon = rules.out(float(c[1]), float(c[0]))
    return [round(lon, 7), round(lat, 7)] + list(c[2:])

  def kept(c, key=None) -> bool:
    return _coord_ok(c) and not rules.remove(float(c[1]), float(c[0]), cum.get(key) if key else None)

  out_feats = []
  for fi, f in enumerate(feats):
    if not isinstance(f, dict):
      continue
    g = f.get('geometry')
    # a bbox is the extent of the UNredacted geometry: its corners can be the protected start or home
    if 'bbox' in f:
      rules.counts['bbox_removed'] += 1
    nf = {k: v for k, v in f.items() if k not in ('geometry', 'properties', 'id', 'bbox')}
    if 'id' in f and not rules.tainted(f['id']):
      nf['id'] = f['id']
    nf['properties'] = strip_props(f.get('properties') or {}, rules)
    if g is None:
      nf['geometry'] = None
      out_feats.append(nf)
      continue
    t = g.get('type')
    coords = g.get('coordinates')
    newg = None
    if t == 'Point':
      if kept(coords):
        newg = {'type': 'Point', 'coordinates': pt(coords)}
    elif t == 'MultiPoint':
      cs = [pt(c) for c in coords or [] if kept(c)]
      newg = {'type': 'MultiPoint', 'coordinates': cs} if cs else None
    elif t in ('LineString', 'MultiLineString'):
      parts = [coords] if t == 'LineString' else (coords or [])
      lines = []
      for pi, part in enumerate(parts):
        part = part or []
        flags = [kept(c, (fi, pi, ci)) for ci, c in enumerate(part)]
        for a, b in _runs(flags):
          if b - a >= 2:
            lines.append([pt(c) for c in part[a:b]])
      if len(lines) == 1:
        newg = {'type': 'LineString', 'coordinates': lines[0]}
      elif lines:
        newg = {'type': 'MultiLineString', 'coordinates': lines}
    else:
      # polygons and collections cannot be partly deleted without changing their meaning: drop if any vertex is protected
      flat: list = []

      def walk(x, _flat=flat):
        if _coord_ok(x):
          _flat.append(x)
        elif isinstance(x, list):
          for y in x:
            walk(y)

      def remap(x):
        return pt(x) if _coord_ok(x) else [remap(y) for y in x] if isinstance(x, list) else x

      if t == 'GeometryCollection':
        for sub in g.get('geometries') or []:
          walk((sub or {}).get('coordinates'))
      else:
        walk(coords)
      if flat and all(kept(c) for c in flat):
        if t == 'GeometryCollection':
          newg = {'type': t, 'geometries': [{**{k: v for k, v in s.items() if k != 'bbox'}, 'coordinates': remap(s.get('coordinates'))}
                                            for s in g.get('geometries') or []]}
        else:
          newg = {'type': t, 'coordinates': remap(coords)}
    if newg is None:
      rules.counts['features_dropped'] += 1
      continue
    nf['geometry'] = newg
    out_feats.append(nf)
  if 'bbox' in fc:
    rules.counts['bbox_removed'] += 1
  out = strip_props({k: v for k, v in fc.items() if k not in ('features', 'bbox')}, rules)
  out['features'] = out_feats
  out['redaction'] = {'tool': TOOL, 'tool_version': TOOLKIT_VERSION, 'see': GEO_REDACTION}
  return out


def _local(tag: str) -> str:
  return tag.rsplit('}', 1)[-1]


def redact_gpx(data: bytes, rules: GeoRules) -> bytes:
  root = ET.fromstring(data)
  ns = root.tag[1:].split('}', 1)[0] if root.tag.startswith('{') else ''
  q = (lambda t: f'{{{ns}}}{t}') if ns else (lambda t: t)

  def ll(el) -> tuple[float, float] | None:
    try:
      return float(el.get('lat')), float(el.get('lon'))
    except (TypeError, ValueError):
      return None

  trkpts = [p for trk in root.findall(q('trk')) for s in trk.findall(q('trkseg')) for p in s.findall(q('trkpt'))]
  pos = [ll(p) for p in trkpts]
  cum_list = rules.set_track([p for p in pos if p is not None])
  cum: dict[int, float] = {}
  k = 0
  for p, xy in zip(trkpts, pos, strict=True):
    if xy is not None:
      cum[id(p)] = cum_list[k]
      k += 1

  def keep_pt(el, c=None) -> bool:
    xy = ll(el)
    return xy is not None and not rules.remove(xy[0], xy[1], c)

  def put(el):
    xy = ll(el)
    if xy is not None:
      a, b = rules.out(*xy)
      el.set('lat', f'{a:.7f}')
      el.set('lon', f'{b:.7f}')

  for trk in list(root.findall(q('trk'))):
    for s in list(trk.findall(q('trkseg'))):
      pts = s.findall(q('trkpt'))
      flags = [keep_pt(p, cum.get(id(p))) for p in pts]
      others = [c for c in s if c.tag != q('trkpt')]
      idx = list(trk).index(s)
      trk.remove(s)
      new = []
      for a, b in _runs(flags):
        if b - a < 2:
          rules.counts['points_dropped_short_run'] += b - a
          continue
        ns_el = ET.Element(q('trkseg'))
        for c in others if not new else []:
          ns_el.append(c)
        for p in pts[a:b]:
          put(p)
          ns_el.append(p)
        new.append(ns_el)
      for j, el in enumerate(new):
        trk.insert(idx + j, el)
    if not trk.findall(q('trkseg')):
      root.remove(trk)
      rules.counts['features_dropped'] += 1
  for w in list(root.findall(q('wpt'))):
    if keep_pt(w):
      put(w)
    else:
      root.remove(w)
  for rte in list(root.findall(q('rte'))):
    for p in list(rte.findall(q('rtept'))):
      if keep_pt(p):
        put(p)
      else:
        rte.remove(p)
    if len(rte.findall(q('rtept'))) < 2:
      root.remove(rte)
      rules.counts['features_dropped'] += 1
  _strip_xml(root, rules, ('bounds',))   # bounds: extent of the unredacted track
  if ns:
    ET.register_namespace('', ns)
  ET.register_namespace('osint', export.OSINT_NS)
  return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def _strip_xml(root, rules: GeoRules, extent_tags: tuple[str, ...]) -> None:
  """Remove identifying elements (STRIP_PROPS names, also as KML <Data name=...>), extents of the unredacted data, and
  any text or attribute that holds an identifier."""
  for parent in list(root.iter()):
    for c in list(parent):
      tag = _local(c.tag)
      if tag in extent_tags:
        parent.remove(c)
        rules.counts['bbox_removed'] += 1
      elif tag.lower() in STRIP_PROPS or (tag in ('Data', 'SimpleData') and str(c.get('name', '')).lower() in STRIP_PROPS):
        parent.remove(c)
        rules.counts['properties_stripped'] += 1
  for el in root.iter():
    if el.text and rules.tainted(el.text):
      el.text = ''
      rules.counts['properties_stripped'] += 1
    for a in list(el.attrib):
      if rules.tainted(el.attrib[a]) or rules.tainted(a):
        del el.attrib[a]
        rules.counts['properties_stripped'] += 1


KML_GX_NS = 'http://www.google.com/kml/ext/2.2'
KML_GEOMETRY = frozenset({'Point', 'LineString', 'LinearRing', 'Polygon', 'MultiGeometry', 'Track', 'MultiTrack', 'Model'})
KML_EXTENTS = ('LatLonBox', 'LatLonAltBox', 'LatLonQuad', 'Region')   # extents of the unredacted data, like a GeoJSON bbox
KML_FEATURES = ('Placemark', 'PhotoOverlay', 'GroundOverlay', 'ScreenOverlay')


def _kml_tuples(text: str | None) -> list[tuple[float, float, list[str]] | None]:
  """KML <coordinates> 'lon,lat[,alt] ...' -> [(lat, lon, rest)] (None for an unparseable tuple)."""
  out: list[tuple[float, float, list[str]] | None] = []
  for t in (text or '').split():
    parts = t.split(',')
    try:
      out.append((float(parts[1]), float(parts[0]), parts[2:]))
    except (IndexError, ValueError):
      out.append(None)
  return out


def redact_kml(data: bytes, rules: GeoRules) -> bytes:
  """KML from geolocate.py (gx:Track time slider, LineString, Points, PhotoOverlay camera) or other tools.

  Lines and tracks are cut into the runs outside the removed areas (as for GeoJSON). A Point, Polygon, Model, Camera or
  LookAt with any protected vertex is removed, and so is the feature (Placemark, PhotoOverlay) that loses its geometry.
  Region and LatLonBox extents of the unredacted data are removed."""
  root = ET.fromstring(data)
  ns = root.tag[1:].split('}', 1)[0] if root.tag.startswith('{') else ''
  kq = (lambda t: f'{{{ns}}}{t}') if ns else (lambda t: t)
  gq = lambda t: f'{{{KML_GX_NS}}}{t}'  # noqa: E731
  parent = {c: p for p in root.iter() for c in p}
  tag = _local

  def fmt(lat: float, lon: float, rest: list[str], sep: str) -> str:
    a, b = rules.out(lat, lon)
    return sep.join([f'{b:.7f}', f'{a:.7f}'] + rest)

  def track_coords(t) -> list[tuple[float, float, list[str]] | None]:
    out: list[tuple[float, float, list[str]] | None] = []
    for c in t:
      if tag(c.tag) == 'coord':
        p = (c.text or '').split()
        try:
          out.append((float(p[1]), float(p[0]), p[2:]))
        except (IndexError, ValueError):
          out.append(None)
    return out

  def coords_el(el):
    return next((c for c in el if tag(c.tag) == 'coordinates'), None)

  tracks = [el for el in root.iter() if tag(el.tag) == 'Track']
  lines = [el for el in root.iter() if tag(el.tag) == 'LineString']
  pts = [(x[0], x[1]) for t in tracks for x in track_coords(t) if x is not None]
  if not pts:
    pts = [(x[0], x[1]) for ls in lines for x in _kml_tuples(getattr(coords_el(ls), 'text', '')) if x is not None]
  cum_at: dict[tuple[float, float], float] = {}
  for xy, c in zip(pts, rules.set_track(pts), strict=True):
    cum_at.setdefault((round(xy[0], 7), round(xy[1], 7)), c)

  def removed(x) -> bool:
    return x is None or rules.remove(x[0], x[1], cum_at.get((round(x[0], 7), round(x[1], 7))))

  def detach(el) -> None:
    p = parent.get(el)
    if p is not None and el in list(p):
      p.remove(el)

  def put_runs(el, pieces: list, multi_local: str, multi_q) -> None:
    """Replace el by the pieces: in place inside an existing Multi* container, else wrapped in a new one."""
    p = parent[el]
    i = list(p).index(el)
    p.remove(el)
    if not pieces:
      return
    if len(pieces) == 1:
      p.insert(i, pieces[0])
      parent[pieces[0]] = p
    elif tag(p.tag) == multi_local:
      for j, x in enumerate(pieces):
        p.insert(i + j, x)
        parent[x] = p
    else:
      m = ET.Element(multi_q)
      for x in pieces:
        m.append(x)
        parent[x] = m
      p.insert(i, m)
      parent[m] = p

  for t in tracks:
    whens = [c for c in t if tag(c.tag) == 'when']
    coords = [c for c in t if tag(c.tag) == 'coord']
    vals = track_coords(t)
    keep_other = [c for c in t if tag(c.tag) not in ('when', 'coord', 'angles', 'ExtendedData')]
    if any(tag(c.tag) in ('angles', 'ExtendedData') for c in t):
      rules.counts['properties_stripped'] += 1   # per-point arrays that would no longer line up with the kept points
    paired = len(whens) == len(coords)
    flags = [not removed(v) for v in vals]
    rules.counts['points_dropped'] += flags.count(False)
    pieces = []
    for a, b in _runs(flags):
      if b - a < 2:
        rules.counts['points_dropped_short_run'] += b - a
        continue
      nt = ET.Element(t.tag, t.attrib)
      for c in keep_other:
        nt.append(c)
      for k in range(a, b):
        if paired:
          nt.append(whens[k])
        coords[k].text = fmt(vals[k][0], vals[k][1], vals[k][2], ' ')
        nt.append(coords[k])
      if not paired:
        for w in whens:
          nt.append(w)
      pieces.append(nt)
    put_runs(t, pieces, 'MultiTrack', gq('MultiTrack'))

  for ls in lines:
    ce = coords_el(ls)
    vals = _kml_tuples(getattr(ce, 'text', ''))
    flags = [not removed(v) for v in vals]
    rules.counts['points_dropped'] += flags.count(False)
    other = [c for c in ls if c is not ce]
    pieces = []
    for a, b in _runs(flags):
      if b - a < 2:
        rules.counts['points_dropped_short_run'] += b - a
        continue
      nl = ET.Element(ls.tag, ls.attrib)
      for c in other:
        nl.append(c)
      nc = ET.SubElement(nl, ce.tag)
      nc.text = ' '.join(fmt(*vals[k], ',') for k in range(a, b))
      pieces.append(nl)
    put_runs(ls, pieces, 'MultiGeometry', kq('MultiGeometry'))

  # all-or-nothing geometry: a single position, or a shape whose meaning changes if a vertex is cut
  for el in [e for e in root.iter() if tag(e.tag) in ('Point', 'Polygon', 'Model')]:
    vals = [v for ce in el.iter() if tag(ce.tag) == 'coordinates' for v in _kml_tuples(ce.text)]
    if tag(el.tag) == 'Model':
      loc = next((c for c in el.iter() if tag(c.tag) == 'Location'), None)
      vals = [_kml_lonlat(loc)] if loc is not None else []
    if not vals or any(removed(v) for v in vals):
      detach(el)
      continue
    for ce in el.iter():
      if tag(ce.tag) == 'coordinates':
        ce.text = ' '.join(fmt(*v, ',') for v in _kml_tuples(ce.text))
    for loc in (c for c in el.iter() if tag(c.tag) == 'Location'):
      _kml_set_lonlat(loc, rules)
  for el in [e for e in root.iter() if tag(e.tag) in ('Camera', 'LookAt')]:
    v = _kml_lonlat(el)
    if v is not None and removed(v):
      detach(el)
      p = parent.get(el)
      if p is not None and tag(p.tag) == 'PhotoOverlay':
        detach(p)   # a photo overlay without its camera has nothing left to show
        rules.counts['features_dropped'] += 1
    elif v is not None:
      _kml_set_lonlat(el, rules)

  _strip_xml(root, rules, KML_EXTENTS)
  # containers left empty, then features without geometry
  for el in reversed([e for e in root.iter() if tag(e.tag) in ('MultiGeometry', 'MultiTrack')]):
    if not any(tag(c.tag) in KML_GEOMETRY for c in el):
      detach(el)
  for el in [e for e in root.iter() if tag(e.tag) in KML_FEATURES]:
    t = tag(el.tag)
    has_geom = any(tag(c.tag) in KML_GEOMETRY for c in el)
    if (t == 'Placemark' and not has_geom) or (t == 'PhotoOverlay' and not any(tag(c.tag) == 'Camera' for c in el)) or \
       (t == 'GroundOverlay' and not any(tag(c.tag) in ('LatLonBox', 'LatLonQuad') for c in el)):
      detach(el)
      rules.counts['features_dropped'] += 1
  if ns:
    ET.register_namespace('', ns)
  ET.register_namespace('gx', KML_GX_NS)
  return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def _kml_lonlat(el) -> tuple[float, float, list[str]] | None:
  lat = next((c.text for c in el if _local(c.tag) == 'latitude'), None)
  lon = next((c.text for c in el if _local(c.tag) == 'longitude'), None)
  try:
    return (float(lat), float(lon), []) if lat is not None and lon is not None else None
  except ValueError:
    return None


def _kml_set_lonlat(el, rules: GeoRules) -> None:
  v = _kml_lonlat(el)
  if v is None:
    return
  a, b = rules.out(v[0], v[1])
  for c in el:
    if _local(c.tag) == 'latitude':
      c.text = f'{a:.7f}'
    elif _local(c.tag) == 'longitude':
      c.text = f'{b:.7f}'


def redact_csv(text: str, rules: GeoRules) -> tuple[list[str], list[list[str]]]:
  rows = list(csv.reader(io.StringIO(text)))
  if not rows:
    return [], []
  header = rows[0]
  low = [h.strip().lower() for h in header]
  lat_i = next((low.index(c) for c in LAT_COLS if c in low), None)
  lon_i = next((low.index(c) for c in LON_COLS if c in low), None)
  if (lat_i is None) != (lon_i is None):
    raise UsageError(f'CSV has a {"latitude" if lat_i is not None else "longitude"} column but no matching ' +
                     f'{"longitude" if lat_i is not None else "latitude"} column; cannot apply location rules')
  drop_cols = {i for i, h in enumerate(low) if h in STRIP_PROPS or rules.tainted(header[i])}
  rules.counts['properties_stripped'] += len(drop_cols)

  def xy(r) -> tuple[float, float] | None:
    if lat_i is None or lon_i is None or max(lat_i, lon_i) >= len(r):
      return None
    try:
      a, b = float(r[lat_i]), float(r[lon_i])
    except ValueError:
      return None
    return (a, b) if math.isfinite(a) and math.isfinite(b) else None

  body = rows[1:]
  pos = [xy(r) for r in body]
  cum_list = rules.set_track([p for p in pos if p is not None])
  out_rows = []
  k = 0
  for r, p in zip(body, pos, strict=True):
    c = None
    if p is not None:
      c = cum_list[k]
      k += 1
      if rules.remove(p[0], p[1], c):
        rules.counts['rows_dropped'] += 1
        continue
      r = list(r)
      a, b = rules.out(*p)
      if rules.grid_m > 0:
        r[lat_i], r[lon_i] = f'{a:.7f}', f'{b:.7f}'
    nr = []
    for i, cell in enumerate(r):
      if i in drop_cols:
        continue
      if rules.tainted(cell):
        rules.counts['properties_stripped'] += 1
        cell = ''
      nr.append(cell)
    out_rows.append(nr)
  return [h for i, h in enumerate(header) if i not in drop_cols], out_rows


def route_context(path: str, route_id: str | None = None) -> tuple[Needles, list[InitInfo], list[gnss.GpsFix]]:
  """Identifiers, initData of every segment, and GPS fixes from every rlog and qlog of the route."""
  route = _resolve([path], route_id)
  sv = survey_logs(route)
  return survey_needles(sv, route), sv.inits, sv.fixes


def cmd_geo(args) -> int:
  out_dir = os.path.abspath(args.out_dir)
  names = [os.path.basename(p) for p in args.inputs]
  if len(set(names)) != len(names):
    raise UsageError('two inputs share a file name; redact them into different --out-dir folders')
  for p in args.inputs:
    if not os.path.isfile(p):
      raise UsageError(f'{p}: no such file')
    if os.path.splitext(p)[1].lower() not in ('.geojson', '.json', '.gpx', '.kml', '.csv'):
      raise UsageError(f'{p}: unsupported file type (use .geojson, .gpx, .kml or .csv)')
    if os.path.abspath(os.path.join(out_dir, os.path.basename(p))) == os.path.abspath(p):
      raise UsageError(f'{p}: output would overwrite the input; choose another --out-dir')
  needles = Needles()
  zones: list[Zone] = [Zone('user', a, b, c) for a, b, c in (args.exclude or ())]
  last_found = None
  if args.identifiers_from:
    needles, inits, fixes = route_context(args.identifiers_from)
    if fixes and args.trim_m > 0:
      zones += [Zone('start', fixes[0].lat, fixes[0].lon, args.trim_m), Zone('end', fixes[-1].lat, fixes[-1].lon, args.trim_m)]
    if args.exclude_last_gps:
      lgs = last_gps_positions(inits)
      last_found = bool(lgs)
      for lg in lgs:
        zones.append(Zone('last_gps', lg[0], lg[1], args.exclude_last_gps))
      if not lgs:
        print('warning: no decodable LastGPSPosition in that route; nothing excluded for --exclude-last-gps', file=sys.stderr)
  elif args.exclude_last_gps:
    raise UsageError('--exclude-last-gps needs --identifiers-from ROUTE (the position is read from its logs)')
  for z in zones:
    needles.add_coord({'start': 'start_coordinates', 'end': 'end_coordinates', 'last_gps': 'home_coordinates',
                       'user': 'exclusion_zone_coordinates'}[z.kind], z.lat, z.lon, z.radius_m)
  ids = needles.identifier_strings()
  os.makedirs(out_dir, exist_ok=True)
  written: list[str] = []
  own: list[tuple[str, Needles]] = []   # per-file needles: that file's own track start and end
  files = []
  try:
    for p in args.inputs:
      rules = GeoRules(zones, args.trim_m, args.grid_m, needles)
      ext = os.path.splitext(p)[1].lower()
      dst = os.path.join(out_dir, os.path.basename(p))
      with open(p, 'rb') as f:
        raw = f.read()
      try:
        if ext in ('.geojson', '.json'):
          kind = 'geojson'
          fc = redact_geojson(json.loads(raw.decode('utf-8')), rules)
          export.write_geojson(dst, fc, identifiers=ids)
        elif ext == '.gpx':
          kind = 'gpx'
          export.write_guarded(dst, redact_gpx(raw, rules), identifiers=ids)
        elif ext == '.kml':
          kind = 'kml'
          export.write_guarded(dst, redact_kml(raw, rules), identifiers=ids)
        else:
          kind = 'csv'
          header, rows = redact_csv(raw.decode('utf-8-sig'), rules)
          export.write_csv(dst, header, rows, identifiers=ids)
      except (json.JSONDecodeError, UnicodeDecodeError, ET.ParseError) as e:
        raise UsageError(f'{p}: cannot parse ({type(e).__name__})') from e
      written.append(dst)
      # the file's own start/end (before trimming) are protected too
      fn = Needles()
      if rules.trim_m > 0:
        for cls, xy in (('start_coordinates', rules.start), ('end_coordinates', rules.end)):
          if xy is not None:
            fn.add_coord(cls, xy[0], xy[1], rules.trim_m)
      own.append((dst, fn))
      files.append({'input': os.path.basename(p), 'output': os.path.basename(dst), 'kind': kind, 'sha256': ev.sha256_file(dst),
                    'counts': {k: rules.counts[k] for k in sorted(rules.counts)}})
    rec = {'schema': GEO_SCHEMA, 'tool': TOOL, 'tool_version': TOOLKIT_VERSION,
           'policy': {'trim_m': args.trim_m, 'n_exclude_zones': len(args.exclude or ()), 'exclude_radii_m': [z[2] for z in (args.exclude or ())],
                      'grid_m': args.grid_m, 'identifiers_from_route': bool(args.identifiers_from),
                      'exclude_last_gps_m': args.exclude_last_gps, 'last_gps_position_found': last_found,
                      'stripped_property_names': sorted(STRIP_PROPS)},
           'files': files, 'limitations': LIMITATIONS[1:4]}
    rec_path = os.path.join(out_dir, GEO_REDACTION)
    export.write_guarded(rec_path, ev.canonical_json(rec) + b'\n', identifiers=ids)
    written.append(rec_path)
  except export.IdentifierLeak:
    _remove(written)
    print('LEAK: an output still contained an identifier; outputs deleted', file=sys.stderr)
    return EX_LEAK
  except BaseException:
    _remove(written)
    raise
  hits = leak_scan(written, needles, out_dir) + [h for dst, fn in own for h in leak_scan([dst], fn, out_dir)]
  if hits:
    _remove(written)
    for rel, cls in hits:
      print(f'LEAK: {rel} contains {", ".join(cls)}', file=sys.stderr)
    print('leak scan failed: outputs deleted', file=sys.stderr)
    return EX_LEAK
  for fe in files:
    c = fe['counts']
    print(f'{fe["output"]}: ' + (', '.join(f'{k}={v}' for k, v in c.items()) or 'nothing removed'))
  print(f'wrote {len(files)} file(s) and {GEO_REDACTION} to {out_dir}')
  return EX_OK


def _remove(paths: list[str]) -> None:
  for p in paths:
    try:
      os.remove(p)
    except OSError:
      pass


# ---------------------------------------------------------------- CLI

class _Parser(argparse.ArgumentParser):
  def error(self, message):
    self.print_usage(sys.stderr)
    print(f'{self.prog}: error: {message}', file=sys.stderr)
    raise SystemExit(EX_USAGE)


def build_parser() -> argparse.ArgumentParser:
  p = _Parser(prog='redact.py', description='Publication-safe derivatives of your own drive.')
  sub = p.add_subparsers(dest='cmd', required=True, parser_class=_Parser)
  lg = sub.add_parser('logs', help='redacted copy of a route (logs and, optionally, road video)')
  lg.add_argument('src', metavar='SRC')
  lg.add_argument('out', metavar='OUT')
  lg.add_argument('--route')
  lg.add_argument('--level', choices=('internal', 'public'), default='public')
  lg.add_argument('--trim-m', type=_nonneg, default=500.0, help='remove GPS within this distance of the start and end')
  lg.add_argument('--exclude', type=parse_zone, action='append', metavar='LAT,LON,R', help='remove GPS within R metres (repeatable)')
  lg.add_argument('--exclude-last-gps', type=_nonneg, default=500.0, metavar='R',
                  help="remove GPS within R metres of the device's stored last position (0 disables)")
  lg.add_argument('--grid-m', type=_nonneg, default=0.0, help='snap remaining positions to a grid of this size')
  lg.add_argument('--seed', required=True, help='secret seed; the same seed and policy give identical outputs')
  lg.add_argument('--keep-video', action='store_true', help='include road video (needs human review); dcamera is never copied')
  lg.add_argument('--operator', default='')
  g = sub.add_parser('geo', help="apply the location rules to .geojson, .gpx, .kml and .csv files")
  g.add_argument('inputs', nargs='+', metavar='IN')
  g.add_argument('--out-dir', required=True)
  g.add_argument('--trim-m', type=_nonneg, default=0.0)
  g.add_argument('--exclude', type=parse_zone, action='append', metavar='LAT,LON,R')
  g.add_argument('--grid-m', type=_nonneg, default=0.0)
  g.add_argument('--identifiers-from', metavar='ROUTE', help='route whose identifiers, start and end must not appear')
  g.add_argument('--exclude-last-gps', type=_nonneg, default=0.0, metavar='R', help='with --identifiers-from')
  v = sub.add_parser('verify-lineage', help='confirm a redacted copy derives from an original')
  v.add_argument('orig', metavar='ORIG_ROOT')
  v.add_argument('redacted', metavar='REDACTED_DIR')
  v.add_argument('--seed', required=True)
  v.add_argument('--exclude', type=parse_zone, action='append', metavar='LAT,LON,R', help='the same zones as the redaction')
  v.add_argument('--route')
  return p


def main(argv: list[str] | None = None) -> int:
  try:
    args = build_parser().parse_args(argv)
  except SystemExit as e:
    return int(e.code) if isinstance(e.code, int) else EX_USAGE
  try:
    if args.cmd in ('logs', 'geo') and getattr(args, 'grid_m', 0) and args.grid_m < 1:
      raise UsageError('--grid-m must be 0 (off) or at least 1 metre')
    return {'logs': cmd_logs, 'geo': cmd_geo, 'verify-lineage': cmd_verify_lineage}[args.cmd](args)
  except UsageError as e:
    print(f'redact.py: error: {e}', file=sys.stderr)
    return EX_USAGE


if __name__ == '__main__':
  sys.exit(main())
