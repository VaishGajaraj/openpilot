"""Hashing, canonical JSON and an append-only, hash-chained custody ledger.

A sealed manifest shows that files are unchanged since sealing. It does not show
that the recording was authentic before it was sealed.
"""
import hashlib
import hmac
import json
import os
from datetime import datetime, UTC

from openpilot.tools.osint.common import TOOLKIT_VERSION

ZERO_HASH = '0' * 64


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    while True:
      b = f.read(chunk)
      if not b:
        break
      h.update(b)
  return h.hexdigest()


def canonical_json(obj) -> bytes:
  """Deterministic JSON bytes: sorted keys, no whitespace, UTF-8."""
  return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def write_canonical(path: str, obj) -> str:
  """Write canonical JSON + newline atomically; returns sha256 of the canonical bytes (without the newline)."""
  data = canonical_json(obj)
  tmp = f'{path}.tmp'
  with open(tmp, 'wb') as f:
    f.write(data + b'\n')
  os.replace(tmp, path)
  return hashlib.sha256(data).hexdigest()


def salted_hash(value: str, salt: bytes) -> str:
  return hmac.new(salt, value.encode('utf-8'), hashlib.sha256).hexdigest()


def load_or_create_salt(path: str) -> bytes:
  """32 random bytes stored with mode 0600; reused if the file exists."""
  if os.path.exists(path):
    with open(path, 'rb') as f:
      s = f.read()
    if len(s) >= 16:
      return s
  s = os.urandom(32)
  d = os.path.dirname(os.path.abspath(path))
  os.makedirs(d, exist_ok=True)
  fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
  with os.fdopen(fd, 'wb') as f:
    f.write(s)
  os.chmod(path, 0o600)
  return s


def utc_now_iso() -> str:
  return datetime.now(UTC).isoformat(timespec='seconds').replace('+00:00', 'Z')


def _entry_hash(entry: dict) -> str:
  return hashlib.sha256(canonical_json({k: v for k, v in entry.items() if k != 'entry_sha256'})).hexdigest()


class Ledger:
  """Append-only JSON-lines custody log; each entry carries the sha256 of the previous one."""

  def __init__(self, path: str):
    self.path = os.path.abspath(path)
    self.base = os.path.dirname(self.path)

  def entries(self) -> list[dict]:
    if not os.path.exists(self.path):
      return []
    out = []
    with open(self.path, 'rb') as f:
      for line in f:
        line = line.strip()
        if line:
          out.append(json.loads(line))
    return out

  def _rel(self, p: str) -> str:
    ap = os.path.abspath(p)
    if ap == self.base or ap.startswith(self.base + os.sep):
      return os.path.relpath(ap, self.base)
    return ap

  def _file(self, p: str) -> dict:
    ap = os.path.abspath(p)
    return {'path': self._rel(p), 'sha256': sha256_file(ap) if os.path.isfile(ap) else None}

  def append(self, operator: str, action: str, inputs: list[str], outputs: list[str], tool: str, note: str = '',
             extra: dict | None = None) -> dict:
    ents = self.entries()
    prev = ents[-1]['entry_sha256'] if ents else ZERO_HASH
    entry = {
      'seq': len(ents), 'utc': utc_now_iso(), 'operator': operator, 'action': action,
      'inputs': [self._file(p) for p in inputs], 'outputs': [self._file(p) for p in outputs],
      'tool': tool, 'tool_version': TOOLKIT_VERSION, 'note': note, 'extra': extra or {}, 'prev_entry_sha256': prev,
    }
    entry['entry_sha256'] = _entry_hash(entry)
    os.makedirs(self.base, exist_ok=True)
    with open(self.path, 'ab') as f:
      f.write(canonical_json(entry) + b'\n')
      f.flush()
      os.fsync(f.fileno())
    return entry

  def verify(self) -> tuple[bool, int | None, str]:
    """Recompute the chain: (ok, first bad seq, message)."""
    try:
      ents = self.entries()
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
      return False, None, f'ledger is not valid JSON lines: {e}'
    prev = ZERO_HASH
    for i, e in enumerate(ents):
      seq = e.get('seq', i)
      if seq != i:
        return False, i, f'entry {i} has seq {seq}'
      if e.get('prev_entry_sha256') != prev:
        return False, i, f'entry {i} does not chain to the previous entry'
      if _entry_hash(e) != e.get('entry_sha256'):
        return False, i, f'entry {i} content does not match its entry_sha256'
      prev = e['entry_sha256']
    return True, None, f'{len(ents)} entries, chain intact'
