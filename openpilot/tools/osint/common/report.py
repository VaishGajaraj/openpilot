"""Uniform check reports for every tool.

Status meanings: FAIL = 'needs explanation'; WARN = 'irregular but common in real
drives'; PASS = 'no indicators found'. A report never states that a recording is
authentic or fake.
"""
import json
import os
from dataclasses import asdict, dataclass, field
from enum import StrEnum

STATUS_MEANING = {
  'PASS': 'no indicators found',
  'WARN': 'irregular but common in real drives',
  'FAIL': 'needs explanation',
  'SKIP': 'not checked (input missing)',
  'INFO': 'information only',
}


class Status(StrEnum):
  PASS = 'PASS'
  WARN = 'WARN'
  FAIL = 'FAIL'
  SKIP = 'SKIP'
  INFO = 'INFO'


@dataclass
class Check:
  check_id: str
  status: Status
  summary: str
  scope: str = 'route'
  evidence: dict = field(default_factory=dict)
  thresholds: dict = field(default_factory=dict)
  caveat: str = ''


def _jsonable(o):
  if isinstance(o, dict):
    return {str(k): _jsonable(v) for k, v in o.items()}
  if isinstance(o, (list, tuple, set)):
    return [_jsonable(v) for v in o]
  if isinstance(o, StrEnum):
    return str(o)
  if hasattr(o, 'item') and callable(o.item):  # numpy scalar
    return o.item()
  if hasattr(o, 'tolist'):
    return o.tolist()
  if isinstance(o, bytes):
    return o.hex()
  if isinstance(o, float) and o != o:
    return None
  return o


@dataclass
class Report:
  tool: str
  tool_version: str
  params: dict
  inputs: list[dict]
  checks: list[Check]
  limitations: list[str]
  generated_utc: str
  extra: dict = field(default_factory=dict)

  def to_dict(self) -> dict:
    d = asdict(self)
    d['status_meaning'] = STATUS_MEANING
    d['counts'] = {s.value: sum(1 for c in self.checks if c.status == s) for s in Status}
    return _jsonable(d)

  def to_json(self, path: str) -> None:
    tmp = f'{path}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
      json.dump(self.to_dict(), f, indent=1, sort_keys=True, ensure_ascii=False)
      f.write('\n')
    os.replace(tmp, path)

  def to_markdown(self) -> str:
    lines = [f'# {self.tool} report', '', f'- tool version: {self.tool_version}', f'- generated: {self.generated_utc}', '']
    if self.inputs:
      lines += ['## Inputs', '']
      lines += [f"- `{i.get('path')}` sha256 `{i.get('sha256') or 'n/a'}`" for i in self.inputs]
      lines.append('')
    lines += ['## Checks', '', '| status | scope | check | summary |', '|---|---|---|---|']
    for c in self.checks:
      s = c.summary.replace('|', '\\|')
      lines.append(f'| {c.status} ({STATUS_MEANING[str(c.status)]}) | {c.scope} | {c.check_id} | {s} |')
    caveats = [c for c in self.checks if c.caveat]
    if caveats:
      lines += ['', '## Caveats', '']
      lines += [f'- **{c.check_id}** ({c.scope}): {c.caveat}' for c in caveats]
    lines += ['', '## Limitations', '']
    lines += [f'- {x}' for x in self.limitations]
    if self.params:
      lines += ['', '## Parameters', '', '```json', json.dumps(_jsonable(self.params), indent=1, sort_keys=True), '```']
    return '\n'.join(lines) + '\n'

  def to_console(self) -> str:
    rows = [('STATUS', 'SCOPE', 'CHECK', 'SUMMARY')] + [(str(c.status), c.scope, c.check_id, c.summary) for c in self.checks]
    w = [max(len(r[i]) for r in rows) for i in range(3)]
    out = [f'{r[0]:<{w[0]}} | {r[1]:<{w[1]}} | {r[2]:<{w[2]}} | {r[3]}' for r in rows]
    out.insert(1, '-' * (sum(w) + 9 + 20))
    out += ['', 'LIMITATIONS']
    out += [f'  - {x}' for x in self.limitations]
    return '\n'.join(out)

  def exit_code(self) -> int:
    if any(c.status == Status.FAIL for c in self.checks):
      return 2
    if any(c.status == Status.WARN for c in self.checks):
      return 1
    return 0
