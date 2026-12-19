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

# driverStateDEPRECATED: the 2018 driver monitoring output (face position and pose), present in comma2k19
DROP_SERVICES_ALWAYS = tuple(s for s in ('cabinCameraState', 'cabinEncodeIdx', 'driverStateV2', 'driverMonitoringState', 'rawAudioData',
                                         'driverEncodeData', 'driverAssistance', 'driverStateDEPRECATED',
                                         'driverMonitoringStateDEPRECATED') if s in _EVENT_FIELDS)
DROP_SERVICES_PUBLIC = tuple(s for s in ('operatingSystemLog', 'errorLogMessage', 'logMessage', 'soundPressure', 'thumbnail', 'androidLog',
                                         'procLog', 'bootLog') if s in _EVENT_FIELDS)
RAW_GNSS_SERVICES = tuple(s for s in ('ubloxRaw', 'ubloxGnss', 'qcomGnss', 'gnssMeasurements', 'gnssMeasurementsDEPRECATED', 'gpsNMEADEPRECATED',
                                      'androidGnssDEPRECATED') if s in _EVENT_FIELDS)
GPS_SERVICES = ('gpsLocationExternal', 'gpsLocation')
MIN_IDENTIFIER_LEN = 6


def is_sensitive_command(key: str) -> bool:
  k = key.lower()
  return any(p.lower() in k for p in SENSITIVE_COMMAND_PATTERNS)


def is_sensitive_kernel_arg(arg: str) -> bool:
  a = arg.lower()
  return any(p in a for p in KERNEL_ARG_PATTERNS)


def collect_identifiers(init, car_vin: str | None, route=None) -> list[str]:
  """Identifiers (>= 6 chars) that must never appear in a publishable output: dongle id, serials, GitHub user, VIN.

  route (a segments.RouteFiles) adds the dongle ids found in folder and file names (connect layout
  '<dongle>|<route>--<n>', '<dongle>/<route>--<n>'). Logs without initData (2018 EON logs such as comma2k19)
  carry the dongle id only there."""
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
  for seg in getattr(route, 'segments', None) or ():
    add(seg.dongle_hint)
  return out
