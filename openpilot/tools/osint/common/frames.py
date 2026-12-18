"""Frame index <-> time, video indexing and still extraction.

Never compute a segment frame as frame_id // 1200: dropped frames and the
EncodeIdx segmentNum offset break that. Use the EncodeIdx table instead.
"""
import hashlib
import json
import os
import shutil
import subprocess
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from openpilot.tools.lib import vidindex as vi

CAMERA_ENCODE_SERVICE = {'fcamera': 'narrowRoadEncodeIdx', 'ecamera': 'wideRoadEncodeIdx', 'dcamera': 'cabinEncodeIdx',
                         'qcamera': 'qNarrowRoadEncodeIdx'}
EXPECTED_GOP = {'qcamera': 15}
KEYFRAME_FLAG = 0x8


def expected_gop(camera: str, width: int | None = None) -> int:
  """Expected keyframe interval: 15 for qcamera, else 20 if width <= 1344 else 30."""
  if camera in EXPECTED_GOP:
    return EXPECTED_GOP[camera]
  return 20 if (width is None or width <= 1344) else 30


def _bin(name: str) -> str:
  p = shutil.which(name) or (f'/usr/bin/{name}' if os.path.exists(f'/usr/bin/{name}') else None)
  if p is None:
    raise RuntimeError(f'{name} not found: install ffmpeg (provides {name}) to work with video')
  return p


@dataclass(frozen=True)
class FrameRef:
  camera: str
  seg_num: int
  frame_idx: int
  frame_id: int
  ts_sof: int
  ts_eof: int
  keyframe: bool
  length: int


def build_frame_table(entries, camera: str) -> list[FrameRef]:
  """FrameRefs from EncodeEntry list; corrects the EncodeIdx segmentNum offset (most common segment_num - log_seg)."""
  if not entries:
    return []
  offset = Counter(e.segment_num - e.log_seg for e in entries).most_common(1)[0][0]
  seen: set[tuple[int, int]] = set()
  out = []
  for e in entries:
    seg = e.segment_num - offset
    key = (seg, e.segment_id)
    if key in seen:
      continue
    seen.add(key)
    out.append(FrameRef(camera, seg, e.segment_id, e.frame_id, e.ts_sof, e.ts_eof, bool(e.flags & KEYFRAME_FLAG), e.length))
  out.sort(key=lambda f: (f.ts_sof, f.seg_num, f.frame_idx))
  return out


def frame_at(table: list[FrameRef], mono_ns: int, tol_ns: int = 100_000_000) -> FrameRef | None:
  """Frame with the nearest start-of-frame time, within tol_ns."""
  if not table:
    return None
  ts = [f.ts_sof for f in table]
  i = bisect_left(ts, mono_ns)
  cands = [table[j] for j in (i - 1, i) if 0 <= j < len(table)]
  best = min(cands, key=lambda f: abs(f.ts_sof - mono_ns))
  return best if abs(best.ts_sof - mono_ns) <= tol_ns else None


def find_frame(table: list[FrameRef], seg_num: int, frame_idx: int) -> FrameRef | None:
  for f in table:
    if f.seg_num == seg_num and f.frame_idx == frame_idx:
      return f
  return None


@dataclass
class VideoIndex:
  path: str
  codec: str
  n_frames: int
  keyframes: list[int] = field(default_factory=list)
  frame_sizes: list[int] = field(default_factory=list)
  width: int | None = None
  height: int | None = None
  pts_us: list[int] | None = None
  corrupt: bool = False
  error: str | None = None


def ffprobe_stream(path: str) -> dict:
  """{'width', 'height', 'codec_name', 'has_audio'} of the first video stream (None values if unreadable)."""
  cmd = [_bin('ffprobe'), '-v', 'error', '-show_entries', 'stream=codec_type,codec_name,width,height', '-of', 'json']
  if path.endswith('.hevc'):
    cmd += ['-f', 'hevc']
  r = subprocess.run(cmd + [path], capture_output=True, check=False)
  out = {'width': None, 'height': None, 'codec_name': None, 'has_audio': False}
  try:
    streams = json.loads(r.stdout or b'{}').get('streams', [])
  except json.JSONDecodeError:
    return out
  for s in streams:
    if s.get('codec_type') == 'video' and out['codec_name'] is None:
      out.update(width=s.get('width'), height=s.get('height'), codec_name=s.get('codec_name'))
    elif s.get('codec_type') == 'audio':
      out['has_audio'] = True
  return out


_SLICE = vi.HEVC_CODED_SLICE_SEGMENT_NAL_UNITS


def index_hevc(path: str) -> VideoIndex:
  """Walk HEVC NAL units into access units: count, keyframes (first slice is I) and AU byte sizes (incl. parameter sets)."""
  with open(path, 'rb') as f:
    dat = f.read()
  vidx = VideoIndex(path, 'hevc', 0)
  sizes: list[int] = []
  keys: list[int] = []
  au_start: int | None = None
  prev_slice = False
  i = 1
  try:
    if len(dat) < 4 or dat[0] != 0:
      raise vi.VideoFileInvalid('not an Annex-B HEVC stream')
    while i < len(dat):
      vi.require_nal_unit_start(dat, i)
      n = vi.get_hevc_nal_unit_length(dat, i)
      t = vi.get_hevc_nal_unit_type(dat, i)
      is_slice = t in _SLICE
      if is_slice:
        slice_type, first = vi.get_hevc_slice_type(dat, i, t)
        if au_start is None or (first and prev_slice):
          if au_start is not None:
            sizes.append(i - au_start)
          au_start = i
        if first:
          # the AU index of this picture is len(sizes)
          if slice_type == 2:
            keys.append(len(sizes))
      else:
        if prev_slice or au_start is None:
          if au_start is not None:
            sizes.append(i - au_start)
          au_start = i
      prev_slice = is_slice
      i += n
  except Exception as e:  # keep what was found so far
    vidx.corrupt = True
    vidx.error = f'{type(e).__name__}: {e} at byte {i}'
  if au_start is not None:
    end = i if vidx.corrupt else len(dat)
    if end > au_start:
      sizes.append(end - au_start)
  vidx.frame_sizes = sizes
  vidx.n_frames = len(sizes)
  vidx.keyframes = keys
  try:
    info = ffprobe_stream(path)
    vidx.width, vidx.height = info['width'], info['height']
  except RuntimeError:
    pass
  return vidx


def index_ts(path: str) -> VideoIndex:
  """Index an MPEG-TS (qcamera.ts) with ffprobe packets: keyframes, sizes and pts."""
  cmd = [_bin('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-show_packets', '-show_entries', 'packet=pts_time,flags,size',
         '-of', 'json', path]
  r = subprocess.run(cmd, capture_output=True, check=False)
  vidx = VideoIndex(path, 'h264-ts', 0, pts_us=[])
  try:
    pk = json.loads(r.stdout or b'{}').get('packets', [])
  except json.JSONDecodeError:
    pk = []
  if r.returncode != 0 or r.stderr.strip():
    vidx.corrupt = r.returncode != 0 or bool(pk) is False
    vidx.error = r.stderr.decode(errors='replace').strip()[:500] or None
  for n, p in enumerate(pk):
    if 'K' in p.get('flags', ''):
      vidx.keyframes.append(n)
    vidx.frame_sizes.append(int(p.get('size', 0)))
    pt = p.get('pts_time')
    assert vidx.pts_us is not None
    vidx.pts_us.append(round(float(pt) * 1e6) if pt not in (None, 'N/A') else -1)
  vidx.n_frames = len(pk)
  info = ffprobe_stream(path)
  vidx.width, vidx.height = info['width'], info['height']
  return vidx


def encode_jpeg(rgb: np.ndarray, out_jpg: str) -> None:
  """Encode an RGB uint8 array to JPEG (or PNG by extension) with ffmpeg, without metadata."""
  h, w = rgb.shape[:2]
  cmd = [_bin('ffmpeg'), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-i', '-',
         '-frames:v', '1', '-map_metadata', '-1']
  if not out_jpg.lower().endswith('.png'):
    cmd += ['-q:v', '2']
  tmp = out_jpg + '.tmp' + os.path.splitext(out_jpg)[1]
  r = subprocess.run(cmd + [tmp], input=np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(), capture_output=True, check=False)
  if r.returncode != 0:
    raise RuntimeError(f'ffmpeg failed to encode image: {r.stderr.decode(errors="replace")[:500]}')
  os.replace(tmp, out_jpg)


def extract_still(video_path: str, frame_idx: int, out_jpg: str | None = None) -> tuple[np.ndarray, str]:
  """Decode one frame to RGB uint8 HxWx3; returns (array, sha256 of raw RGB bytes). Optionally writes a metadata-free JPEG."""
  if video_path.endswith('.ts'):
    info = ffprobe_stream(video_path)
    w, h = info['width'], info['height']
    if not w or not h:
      raise RuntimeError(f'cannot read video size of {video_path}')
    cmd = [_bin('ffmpeg'), '-v', 'error', '-i', video_path, '-vf', f'select=eq(n\\,{int(frame_idx)})', '-vsync', '0',
           '-vframes', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    r = subprocess.run(cmd, capture_output=True, check=False)
    if r.returncode != 0 or len(r.stdout) < w * h * 3:
      raise IndexError(f'frame {frame_idx} not available in {video_path}')
    rgb = np.frombuffer(r.stdout[:w * h * 3], dtype=np.uint8).reshape(h, w, 3).copy()
  else:
    _bin('ffmpeg')
    from openpilot.tools.lib.framereader import FrameReader
    fr = FrameReader(video_path, pix_fmt='rgb24')
    if frame_idx < 0 or frame_idx >= fr.frame_count:
      raise IndexError(f'frame {frame_idx} out of range (video has {fr.frame_count} frames)')
    rgb = np.asarray(fr.get(frame_idx), dtype=np.uint8)
    if rgb.ndim == 1 or rgb.shape[-1] != 3:
      rgb = rgb.reshape(fr.h, fr.w, 3)
  digest = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
  if out_jpg:
    encode_jpeg(rgb, out_jpg)
  return rgb, digest
