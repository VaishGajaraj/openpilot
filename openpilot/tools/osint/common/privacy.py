"""Single source of truth for what the toolkit treats as identifying or sensitive.

Used by redact (publication-safe derivatives) and by every writer's identifier guard.
"""
from openpilot.cereal import log

SENSITIVE_PARAMS = ('DongleId', 'HardwareSerial', 'GithubUsername', 'GithubSshKeys', 'AssistNowToken', 'LastGPSPosition',
                    'NavDestination', 'AthenadRecentlyViewedRoutes', 'CarParamsPrevRoute', 'CalibrationParams',
                    'LocationFilterInitialState', 'AccessToken', 'SecOCKey')
PUBLIC_PARAM_ALLOWLIST = ('RecordFront', 'RecordAudio', 'IsMetric', 'Version', 'GitCommit', 'GitBranch', 'UbloxAvailable')
SENSITIVE_COMMAND_PATTERNS = ('lsblk', 'SOM ID', 'df', 'serial')
KERNEL_ARG_PATTERNS = ('serialno', 'serial', 'androidboot.')

_EVENT_FIELDS = frozenset(log.Event.schema.union_fields)

DROP_SERVICES_ALWAYS = tuple(s for s in ('cabinCameraState', 'cabinEncodeIdx', 'driverStateV2', 'driverMonitoringState', 'rawAudioData',
                                         'driverEncodeData', 'driverAssistance') if s in _EVENT_FIELDS)
DROP_SERVICES_PUBLIC = tuple(s for s in ('operatingSystemLog', 'errorLogMessage', 'logMessage', 'soundPressure', 'thumbnail', 'androidLog',
                                         'procLog', 'bootLog') if s in _EVENT_FIELDS)
RAW_GNSS_SERVICES = ('ubloxRaw', 'ubloxGnss', 'qcomGnss', 'gnssMeasurements')
GPS_SERVICES = ('gpsLocationExternal', 'gpsLocation')
MIN_IDENTIFIER_LEN = 6


def is_sensitive_command(key: str) -> bool:
  k = key.lower()
  return any(p.lower() in k for p in SENSITIVE_COMMAND_PATTERNS)


def is_sensitive_kernel_arg(arg: str) -> bool:
  a = arg.lower()
  return any(p in a for p in KERNEL_ARG_PATTERNS)


def collect_identifiers(init, car_vin: str | None) -> list[str]:
  """Identifiers (>= 6 chars) that must never appear in a publishable output: dongle id, serials, GitHub user, VIN."""
  out: list[str] = []

  def add(v):
    if isinstance(v, (bytes, bytearray)):
      v = bytes(v).decode('utf-8', errors='ignore')
    v = (v or '').strip().strip('\x00')
    if len(v) >= MIN_IDENTIFIER_LEN and v not in out:
      out.append(v)

  if init is not None:
    add(init.dongle_id)
    for k in ('HardwareSerial', 'GithubUsername', 'DongleId'):
      if k in init.params:
        add(init.params[k])
    for a in init.kernel_args:
      if 'androidboot.serialno=' in a:
        add(a.split('androidboot.serialno=', 1)[1].split()[0] if a.split('androidboot.serialno=', 1)[1] else '')
  add(car_vin)
  return out
