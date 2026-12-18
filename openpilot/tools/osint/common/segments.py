"""Offline route discovery.

openpilot.tools.lib.route.Route rejects the on-device folder layout
(/data/media/0/realdata/<route>--<n>), so the toolkit uses this module to find
segments in a copied device folder, a connect download, or loose files.
"""
import os
import re
from collections import Counter
from dataclasses import dataclass, field

ROLE_FILENAMES: dict[str, tuple[str, ...]] = {
  'rlog': ('rlog.zst', 'rlog.bz2', 'rlog'),
  'qlog': ('qlog.zst', 'qlog.bz2', 'qlog'),
  'fcamera': ('fcamera.hevc',),
  'ecamera': ('ecamera.hevc',),
  'dcamera': ('dcamera.hevc',),
  'qcamera': ('qcamera.ts',),
}

ROUTE_PART = r'(?:[0-9a-f]{8}--[0-9a-z]{10}|\d{4}-\d{2}-\d{2}--\d{2}-\d{2}-\d{2})'
DEVICE_SEG_DIR = rf'^(?P<route>{ROUTE_PART})--(?P<seg>\d+)$'
CONNECT_SEG_DIR = rf'^(?P<dongle>[0-9a-f]{{16}})[|_](?P<route>{ROUTE_PART})--(?P<seg>\d+)$'
FLAT_FILE = rf'^(?P<dongle>[0-9a-f]{{16}})[|_](?P<route>{ROUTE_PART})--(?P<seg>\d+)--(?P<name>.+)$'
DONGLE_DIR = r'^[0-9a-f]{16}$'
ROUTE_DIR = rf'^{ROUTE_PART}$'

_DEVICE_RE = re.compile(DEVICE_SEG_DIR)
_CONNECT_RE = re.compile(CONNECT_SEG_DIR)
_FLAT_RE = re.compile(FLAT_FILE)
_DONGLE_RE = re.compile(DONGLE_DIR)
_ROUTE_RE = re.compile(ROUTE_DIR)

MAX_DEPTH = 3


@dataclass(frozen=True)
class SegmentFiles:
  route_id: str
  seg_num: int
  path: str
  files: dict[str, str]
  locks: tuple[str, ...]
  dongle_hint: str | None


@dataclass
class RouteFiles:
  route_id: str
  root: str
  segments: list[SegmentFiles] = field(default_factory=list)
  missing: list[int] = field(default_factory=list)

  def segment(self, n: int) -> SegmentFiles | None:
    for s in self.segments:
      if s.seg_num == n:
        return s
    return None

  def log_paths(self, prefer: str = 'rlog') -> list[tuple[int, str]]:
    """Preferred log per segment ('rlog' or 'qlog'), falling back to the other kind."""
    other = 'qlog' if prefer == 'rlog' else 'rlog'
    out = []
    for s in self.segments:
      p = s.files.get(prefer) or s.files.get(other)
      if p:
        out.append((s.seg_num, p))
    return out


def _role_files(names: list[str], dirpath: str) -> tuple[dict[str, str], tuple[str, ...]]:
  nameset = set(names)
  files: dict[str, str] = {}
  for role, cands in ROLE_FILENAMES.items():
    for c in cands:
      if c in nameset and os.path.isfile(os.path.join(dirpath, c)):
        files[role] = os.path.abspath(os.path.join(dirpath, c))
        break
  locks = tuple(sorted(os.path.abspath(os.path.join(dirpath, n)) for n in names if n.endswith('.lock')))
  return files, locks


def _match_seg_dir(dirpath: str) -> tuple[str, int, str | None] | None:
  """Returns (route_id, seg_num, dongle_hint) if dirpath is a segment directory in any known layout."""
  name = os.path.basename(os.path.normpath(dirpath))
  parent = os.path.basename(os.path.dirname(os.path.normpath(dirpath)))
  grand = os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(dirpath))))
  m = _CONNECT_RE.match(name)
  if m:
    return m['route'], int(m['seg']), m['dongle']
  m = _DEVICE_RE.match(name)
  if m:
    return m['route'], int(m['seg']), (parent if _DONGLE_RE.match(parent) else None)
  # '<dongle>/<route>/<seg>/'
  if name.isdigit() and _ROUTE_RE.match(parent):
    return parent, int(name), (grand if _DONGLE_RE.match(grand) else None)
  return None


def _finish(routes: dict[str, list[SegmentFiles]], root: str) -> list[RouteFiles]:
  out = []
  for rid in sorted(routes):
    segs = sorted(routes[rid], key=lambda s: s.seg_num)
    # dedupe on seg num (first wins)
    seen: set[int] = set()
    uniq = []
    for s in segs:
      if s.seg_num not in seen:
        seen.add(s.seg_num)
        uniq.append(s)
    nums = [s.seg_num for s in uniq]
    missing = sorted(set(range(min(nums), max(nums) + 1)) - set(nums)) if nums else []
    out.append(RouteFiles(rid, os.path.abspath(root), uniq, missing))
  return out


def discover(root: str) -> list[RouteFiles]:
  """Find every route under root (depth <= 3) in device, connect, nested and flat-file layouts. Never raises on unknown dirs."""
  root = os.path.abspath(root)
  routes: dict[str, list[SegmentFiles]] = {}
  flat: dict[tuple[str, int, str], dict[str, str]] = {}
  if not os.path.isdir(root):
    return []
  base_depth = root.rstrip(os.sep).count(os.sep)
  for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
    depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
    if depth >= MAX_DEPTH:
      dirnames[:] = []
    dirnames.sort()
    m = _match_seg_dir(dirpath)
    if m:
      rid, seg, dongle = m
      files, locks = _role_files(filenames, dirpath)
      routes.setdefault(rid, []).append(SegmentFiles(rid, seg, os.path.abspath(dirpath), files, locks, dongle))
      continue
    for fn in filenames:
      fm = _FLAT_RE.match(fn)
      if not fm:
        continue
      for role, cands in ROLE_FILENAMES.items():
        if fm['name'] in cands:
          key = (fm['route'], int(fm['seg']), fm['dongle'])
          d = flat.setdefault(key, {})
          # keep ROLE_FILENAMES order priority
          prev = d.get(role)
          if prev is None or cands.index(fm['name']) < cands.index(_FLAT_RE.match(os.path.basename(prev))['name']):
            d[role] = os.path.join(dirpath, fn)
  for (rid, seg, dongle), files in flat.items():
    routes.setdefault(rid, []).append(SegmentFiles(rid, seg, '', dict(files), (), dongle))
  return _finish(routes, root)


def resolve_inputs(paths: list[str], route_id: str | None = None) -> RouteFiles:
  """Accept a root of segment dirs, one or more segment dirs, or explicit log files; return one RouteFiles."""
  if not paths:
    raise ValueError("no input paths given")
  paths = [os.path.abspath(p) for p in paths]

  if all(os.path.isfile(p) for p in paths):
    segs = []
    rids = Counter()
    for i, p in enumerate(paths):
      parent = os.path.dirname(p)
      m = _match_seg_dir(parent)
      fm = _FLAT_RE.match(os.path.basename(p))
      if m:
        rid, seg, dongle = m
      elif fm:
        rid, seg, dongle = fm['route'], int(fm['seg']), fm['dongle']
      else:
        rid, seg, dongle = 'local', i, None
      rids[rid] += 1
      name = os.path.basename(p)
      role = 'qlog' if 'qlog' in name else 'rlog'
      for r, cands in ROLE_FILENAMES.items():
        if name in cands or (fm and fm['name'] in cands):
          role = r
      segs.append(SegmentFiles(rid, seg, parent if m else '', {role: p}, (), dongle))
    rid = route_id or (rids.most_common(1)[0][0] if len(rids) == 1 else 'local')
    # merge files that share a seg num
    merged: dict[int, SegmentFiles] = {}
    for s in segs:
      if s.seg_num in merged:
        old = merged[s.seg_num]
        merged[s.seg_num] = SegmentFiles(rid, s.seg_num, old.path, {**s.files, **old.files}, old.locks, old.dongle_hint)
      else:
        merged[s.seg_num] = SegmentFiles(rid, s.seg_num, s.path, s.files, s.locks, s.dongle_hint)
    root = os.path.commonpath([os.path.dirname(p) for p in paths])
    return _finish({rid: list(merged.values())}, root)[0]

  # directories: segment dirs given directly?
  seg_hits = [(_match_seg_dir(p), p) for p in paths if os.path.isdir(p)]
  if seg_hits and all(m is not None for m, _ in seg_hits) and len(seg_hits) == len(paths):
    routes: dict[str, list[SegmentFiles]] = {}
    for m, p in seg_hits:
      assert m is not None
      rid, seg, dongle = m
      files, locks = _role_files(os.listdir(p), p)
      routes.setdefault(rid, []).append(SegmentFiles(rid, seg, p, files, locks, dongle))
    found = _finish(routes, os.path.commonpath(paths) if len(paths) > 1 else os.path.dirname(paths[0]))
  else:
    found = []
    for p in paths:
      found.extend(discover(p))
  if route_id is not None:
    sel = [r for r in found if r.route_id == route_id]
    if not sel:
      raise ValueError(f"route {route_id!r} not found; candidates: {', '.join(r.route_id for r in found) or 'none'}")
    if len(sel) > 1:
      segs = [s for r in sel for s in r.segments]
      return _finish({route_id: segs}, sel[0].root)[0]
    return sel[0]
  ids = sorted({r.route_id for r in found})
  if not ids:
    raise ValueError(f"no openpilot segments found in: {', '.join(paths)}")
  if len(ids) > 1:
    raise ValueError(f"several routes found, choose one with --route: {', '.join(ids)}")
  if len(found) > 1:
    return _finish({ids[0]: [s for r in found for s in r.segments]}, found[0].root)[0]
  return found[0]
