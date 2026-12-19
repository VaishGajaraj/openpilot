"""redact.py on real recordings only (see common/realdata.py and conftest.py).

Sources: the 2018 comma2k19 segment (Toyota RAV4, San Francisco: no initData, legacy u-blox GPS without a fix flag,
the dongle id in the folder name and in every swaglog line, Android telephony log, the VIN broadcast on CAN), real CI
drives A and B (January 2021, San Diego: carParams with the real VIN, u-blox GPS; B starts without a fix) and the
model replay (no GPS). Tamper tests change copies of these recordings the way a forger would.
"""
import csv
import glob
import hashlib
import itertools
import json
import os
import re
import shutil

import pytest

from openpilot.tools.osint import evidence as evidence_tool
from openpilot.tools.osint import geolocate, redact
from openpilot.tools.osint.common import frames, geo, realdata, segments
from openpilot.tools.osint.common import evidence as ev
from openpilot.tools.osint.common.logio import iter_timed, load_drive, read_log

SEED = 'real-data-test-seed-0001'
C2K19_DONGLE = realdata.C2K19_ROUTE.split('|')[0]          # b0c9d2329ad1606b, only in the folder name and swaglog
C2K19_ROUTE_NAME = realdata.C2K19_ROUTE.split('|')[1]      # 2018-08-02--08-34-47
# The VIN the 2018 RAV4 broadcasts on bus 0 every ~1.5 s: opendbc toyota_2017 VIN_PART_1/2/3 (0x580, 0x581, 0x582).
C2K19_CAN_VIN = '2T3DFREVXHW665004'
C2K19_VIN_ADDRS = (0x580, 0x581, 0x582)
TOYOTA_2017_DBC = ('dbc', 'generator', 'toyota', '_toyota_2017.dbc')
# serving-cell identity in the 2018 Android telephony log (RILJ DATA_REGISTRATION_STATE: TAC 14452, cell id 21142534)
C2K19_CELL_STRINGS = (b'21142534', b'01429c07', b'REGISTRATION_STATE')
TRIM_M = 500.0


# ---------------------------------------------------------------- helpers

def run(*argv) -> int:
  return redact.main([str(a) for a in argv])


def redact_route(src, out, *extra, seed=SEED) -> int:
  return run('logs', src, out, '--seed', seed, *extra)


def record(d) -> dict:
  with open(os.path.join(d, redact.REDACTION), encoding='utf-8') as f:
    return json.load(f)


def files(d) -> list[str]:
  return sorted(p for p in glob.glob(os.path.join(str(d), '**', '*'), recursive=True) if os.path.isfile(p))


def out_log(d, kind='rlog') -> str:
  (p,) = glob.glob(os.path.join(str(d), '*', f'{kind}.zst'))
  return p


def file_bytes(p) -> bytes:
  return realdata.raw_log_bytes(p) if p.endswith(('.zst', '.bz2')) else open(p, 'rb').read()


def timed(path):
  return list(iter_timed(read_log(path).events))


def svc_counts(path) -> dict[str, int]:
  out: dict[str, int] = {}
  for _, w, _ in timed(path):
    out[w] = out.get(w, 0) + 1
  return out


def positions(path) -> list[tuple[float, float, float]]:
  """(mono s, lat, lon) of every GPS event of a log."""
  return [(mono / 1e9, float(m.latitude), float(m.longitude)) for mono, w, m in timed(path) if w in ('gpsLocationExternal', 'gpsLocation')]


def iso3779_check_digit(vin: str) -> str:
  """Check digit of a 17-character VIN: transliteration and weights of 49 CFR 565.15 (US NHTSA)."""
  tr = {**{str(i): i for i in range(10)}, **dict(zip('ABCDEFGH', range(1, 9), strict=True)), **dict(zip('JKLMN', range(1, 6), strict=True)),
        'P': 7, 'R': 9, **dict(zip('STUVWXYZ', range(2, 10), strict=True))}
  w = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)
  r = sum(tr[c] * k for c, k in zip(vin, w, strict=True)) % 11
  return 'X' if r == 10 else str(r)


def car_vin(src) -> str:
  for _, w, m in timed(out_log_or_src(src)):
    if w == 'carParams':
      return str(m.carVin)
  raise AssertionError('no carParams')


def out_log_or_src(d) -> str:
  (p,) = [p for p in files(d) if os.path.basename(p).startswith('rlog')]
  return p


# ---------------------------------------------------------------- shared real-data runs (module scope: run once)

@pytest.fixture(scope='module')
def c2k(_c2k19_master):
  return str(_c2k19_master)


@pytest.fixture(scope='module')
def drive_a(_ci_masters):
  return str(_ci_masters['A'])


@pytest.fixture(scope='module')
def drive_b(_ci_masters):
  return str(_ci_masters['B'])


@pytest.fixture(scope='module')
def c2k_survey(c2k):
  return redact.survey_logs(segments.resolve_inputs([c2k]))


@pytest.fixture(scope='module')
def a_survey(drive_a):
  return redact.survey_logs(segments.resolve_inputs([drive_a]))


@pytest.fixture(scope='module')
def c2k_pub(c2k, tmp_path_factory):
  out = str(tmp_path_factory.mktemp('c2k_pub') / 'out')
  assert redact_route(c2k, out, '--keep-video') == 0
  return out


@pytest.fixture(scope='module')
def c2k_int(c2k, tmp_path_factory):
  out = str(tmp_path_factory.mktemp('c2k_int') / 'out')
  assert redact_route(c2k, out, '--level', 'internal') == 0
  return out


@pytest.fixture(scope='module')
def a_pub(drive_a, tmp_path_factory):
  out = str(tmp_path_factory.mktemp('a_pub') / 'out')
  assert redact_route(drive_a, out) == 0
  return out


@pytest.fixture(scope='module')
def a_int(drive_a, tmp_path_factory):
  out = str(tmp_path_factory.mktemp('a_int') / 'out')
  assert redact_route(drive_a, out, '--level', 'internal') == 0
  return out


@pytest.fixture(scope='module')
def b_pub(drive_b, tmp_path_factory):
  out = str(tmp_path_factory.mktemp('b_pub') / 'out')
  assert redact_route(drive_b, out) == 0
  return out


@pytest.fixture(scope='module')
def a_geo(drive_a, tmp_path_factory):
  """geolocate.py track outputs (GeoJSON with per-fix points, GPX, KML) of real drive A."""
  d = tmp_path_factory.mktemp('a_geo')
  assert geolocate.main(['track', drive_a, '-o', str(d / 'track'), '--points']) == 0
  return d


# ---------------------------------------------------------------- what the 2018 log holds, and that it is found

def test_c2k19_gps_survey_uses_ublox_judged_by_evidence(c2k_survey):
  """The 2018 u-blox stream never sets hasFix/flags; judged by evidence it gives the 10 Hz track (not 1 Hz Android)."""
  assert c2k_survey.fix_basis == {'gpsLocationExternal': 'evidence', 'gpsLocation': 'evidence'}
  ublox = [f for f in c2k_survey.fixes if f.service == 'gpsLocationExternal']
  android = [f for f in c2k_survey.fixes if f.service == 'gpsLocation']
  assert len(ublox) >= 570 and len(android) <= 30   # 579 u-blox fixes in the 60 s segment, 30 Android
  dt = sorted(b.mono_s - a.mono_s for a, b in itertools.pairwise(ublox))
  assert dt[len(dt) // 2] == pytest.approx(0.1, abs=0.01)
  track = geo.cumulative_distance_m([f.lat for f in ublox], [f.lon for f in ublox])[-1]
  assert 1000 < track < 1300   # 11-20 m/s for 60 s


def test_c2k19_identifiers_found(c2k, c2k_survey):
  route = segments.resolve_inputs([c2k])
  needles = redact.survey_needles(c2k_survey, route)
  vals = {cls: [] for cls, _ in needles.text}
  for cls, b in needles.text:
    vals[cls].append(b.decode())
  assert C2K19_DONGLE in vals['dongle_id']
  assert vals['route_id'] == [C2K19_ROUTE_NAME]
  # the VIN on CAN is a valid ISO 3779 VIN (check digit X) and the three frames carrying it are found
  assert c2k_survey.can_vins == [C2K19_CAN_VIN]
  assert iso3779_check_digit(C2K19_CAN_VIN) == C2K19_CAN_VIN[8]
  assert sorted((src, addr) for src, addr, _ in c2k_survey.can_vin_frames) == [(0, a) for a in C2K19_VIN_ADDRS]
  assert C2K19_CAN_VIN.lower() in vals['vin']
  import opendbc
  with open(os.path.join(os.path.dirname(opendbc.__file__), *TOYOTA_2017_DBC)) as f:
    dbc = f.read()
  for n, a in enumerate(C2K19_VIN_ADDRS, 1):
    assert f'BO_ {a} VIN_PART_{n}:' in dbc


def test_find_can_vins_ignores_other_real_frames(c2k):
  """Of the 175 (bus, address) streams of the real log only the VIN frames match; dropping one part breaks the VIN."""
  payloads: dict = {}
  for _, w, m in timed(segments.resolve_inputs([c2k]).segments[0].files['rlog']):
    if w == 'can':
      for c in m:
        s = payloads.setdefault((int(c.src), int(c.address)), set())
        if len(s) <= redact.CAN_CONST_MAX_PAYLOADS:
          s.add(bytes(c.dat))
  assert len(payloads) > 150
  vins, fr = redact.find_can_vins(payloads)
  assert vins == [C2K19_CAN_VIN] and len(fr) == 3
  del payloads[(0, 0x582)]   # without the last character there is no 17-character VIN
  assert redact.find_can_vins(payloads) == ([], frozenset())


# ---------------------------------------------------------------- no identifier anywhere in any output

@pytest.mark.parametrize('which', ['c2k_pub', 'c2k_int', 'a_pub', 'a_int', 'b_pub'])
def test_no_identifier_in_any_output(which, request, drive_a, drive_b):
  out = request.getfixturevalue(which)
  forbidden = [C2K19_DONGLE.encode(), C2K19_ROUTE_NAME.encode(), C2K19_CAN_VIN.encode().lower(), b'2t3dfrev', b'xhw66500',
               car_vin(drive_a).lower().encode(), car_vin(drive_b).lower().encode(), *[c.lower() for c in C2K19_CELL_STRINGS]]
  for p in files(out):
    data = file_bytes(p).lower()
    assert not [x for x in forbidden if x in data], os.path.relpath(p, out)
  for p in files(out):
    assert C2K19_DONGLE not in p and C2K19_ROUTE_NAME not in p


def test_real_vins_removed_from_car_params(a_pub, b_pub, drive_a, drive_b):
  for out, src in ((a_pub, drive_a), (b_pub, drive_b)):
    vin = car_vin(src)
    assert len(vin) == 17 and iso3779_check_digit(vin) == vin[8]   # both real VINs carry a valid check digit
    cps = [m for _, w, m in timed(out_log(out)) if w == 'carParams']
    assert len(cps) == 2 and all(str(m.carVin) == '' and len(m.carFw) == 0 for m in cps)
    assert record(out)['per_service']['carParams'] == {'kept': 0, 'dropped': 0, 'modified': 2}


def test_public_drops_raw_can(c2k, c2k_pub):
  assert svc_counts(segments.resolve_inputs([c2k]).segments[0].files['rlog'])['can'] == 10314
  assert 'can' not in svc_counts(out_log(c2k_pub))
  assert 'can' in redact.Policy('public').drop_services() and 'can' not in redact.Policy('internal').drop_services()
  ids = record(c2k_pub)['identifiers']
  assert ids['vin_broadcast_on_can'] is True and ids['can_vin_frames_removed'] == 0


def test_internal_removes_only_the_vin_frames(c2k, c2k_int):
  orig = [(int(c.src), int(c.address), bytes(c.dat)) for _, w, m in timed(segments.resolve_inputs([c2k]).segments[0].files['rlog'])
          if w == 'can' for c in m]
  red = [(int(c.src), int(c.address), bytes(c.dat)) for _, w, m in timed(out_log(c2k_int)) if w == 'can' for c in m]
  vin_frames = [f for f in orig if f[0] == 0 and f[1] in C2K19_VIN_ADDRS]
  assert len(vin_frames) == 120   # 40 broadcasts of the 3 parts in 60 s
  assert red == [f for f in orig if f not in vin_frames]   # everything else unchanged and in order
  assert record(c2k_int)['identifiers']['can_vin_frames_removed'] == 120
  assert svc_counts(out_log(c2k_int))['can'] == 10314


def test_internal_rewrites_swaglog_without_dongle_or_route(c2k, c2k_int):
  new_id = record(c2k_int)['route_id']
  orig = [str(m) for _, w, m in timed(segments.resolve_inputs([c2k]).segments[0].files['rlog']) if w == 'logMessage']
  lines = [str(m) for _, w, m in timed(out_log(c2k_int)) if w == 'logMessage']
  assert len(lines) == len(orig) == 6857   # every line kept, every line rewritten (all carry ctx.dongle_id)
  assert record(c2k_int)['identifiers']['log_lines_scrubbed'] == 6857
  pseud = redact.dongle_pseudonym(SEED.encode(), C2K19_DONGLE)
  parsed = [json.loads(s) for s in lines]
  assert all(j['ctx']['dongle_id'] == pseud for j in parsed)
  rot = [j['msg'] for j in parsed if isinstance(j['msg'], str) and j['msg'].startswith('rotated to')]
  assert rot == [f'rotated to /data/media/0/realdata/{new_id}--40']
  # apart from the identifiers the lines are unchanged
  def norm(s, dongle, route):
    return s.replace(dongle, 'D').replace(route, 'R')
  assert [norm(a, C2K19_DONGLE, C2K19_ROUTE_NAME) for a in orig] == [norm(b, pseud, new_id) for b in lines]


def test_internal_drops_radio_entries_of_android_log(c2k, c2k_int):
  orig = [m for _, w, m in timed(segments.resolve_inputs([c2k]).segments[0].files['rlog']) if w == 'operatingSystemLog']
  red = [m for _, w, m in timed(out_log(c2k_int)) if w == 'operatingSystemLog']
  radio = [m for m in orig if redact.os_log_radio(m)]
  assert {str(m.tag) for m in radio} >= {'RILJ', 'GsmSST', 'QtiGsmSST', 'TelephonyRegistry', 'DefaultPhoneNotifier', 'WifiConfigStore'}
  assert any(b'21142534' in str(m.message).encode() for m in radio)   # the serving cell id is among them
  assert len(red) == len(orig) - len(radio) == len(orig) - record(c2k_int)['identifiers']['os_log_radio_entries_dropped']
  assert sum(str(m.tag) == 'frame' for m in red) == 600   # unrelated entries are kept


@pytest.mark.parametrize('which', ['c2k_pub', 'c2k_int'])
def test_2018_driver_and_raw_gnss_services_dropped(which, request):
  out = request.getfixturevalue(which)
  got = svc_counts(out_log(out))
  for s in ('driverStateDEPRECATED', 'gpsNMEADEPRECATED', 'qcomGnss', 'ubloxGnss', 'ubloxRaw'):
    assert s not in got
  per = record(out)['per_service']
  assert per['driverStateDEPRECATED']['dropped'] == 626 and per['gpsNMEADEPRECATED']['dropped'] == 270
  if which == 'c2k_pub':
    for s in ('logMessage', 'operatingSystemLog', 'procLog'):
      assert s not in got


@pytest.mark.parametrize('which', ['c2k_pub', 'c2k_int', 'a_pub', 'b_pub'])
def test_record_counts_match_output(which, request):
  out = request.getfixturevalue(which)
  got = svc_counts(out_log(out))
  per = record(out)['per_service']
  assert {k: v['kept'] + v['modified'] for k, v in per.items() if v['kept'] + v['modified']} == got


# ---------------------------------------------------------------- GPS removal on real tracks

@pytest.mark.parametrize('which,survey', [('c2k_pub', 'c2k_survey'), ('a_pub', 'a_survey')])
def test_no_gps_near_start_or_end(which, survey, request):
  out, sv = request.getfixturevalue(which), request.getfixturevalue(survey)
  st, en = sv.fixes[0], sv.fixes[-1]
  kept = positions(out_log(out))
  assert kept
  for _, lat, lon in kept:
    assert geo.haversine_m(lat, lon, st.lat, st.lon) > TRIM_M and geo.haversine_m(lat, lon, en.lat, en.lon) > TRIM_M
  rec = record(out)
  assert rec['gps_removed']['zone_kinds'] == ['end', 'start'] and rec['gps_removed']['last_gps_position_found'] is False
  ts = [t for t, _, _ in kept]
  for a, b in rec['gps_removed']['windows_mono']:
    assert not [t for t in ts if a <= t <= b]


def test_drive_a_keeps_the_middle(a_pub, a_survey):
  """Drive A: 598 fixes, 1.85 km at 10 Hz. Trimming 500 m at each end leaves about 0.85 km in the middle."""
  kept = positions(out_log(a_pub))
  assert len(a_survey.fixes) == 598 and len(kept) == 269
  mid = geo.cumulative_distance_m([p[1] for p in kept], [p[2] for p in kept])[-1]
  total = geo.cumulative_distance_m([f.lat for f in a_survey.fixes], [f.lon for f in a_survey.fixes])[-1]
  assert total - 2 * TRIM_M - 5 < mid < total - 2 * TRIM_M + 5   # within one 10 Hz step of the cut


def test_drive_b_short_flagged_track_removes_everything(b_pub):
  """Drive B: the receiver flags only 157 of 600 fixes, spanning 113 m, so the whole track is within 2 x 500 m."""
  rec = record(b_pub)
  assert positions(out_log(b_pub)) == []
  assert rec['gps_removed']['n_points'] == 600 and len(rec['gps_removed']['windows_mono']) == 1


def test_exclusion_zone_on_real_track(drive_a, a_survey, tmp_path, capsys):
  mid = a_survey.fixes[len(a_survey.fixes) // 2]
  out = tmp_path / 'out'
  assert redact_route(drive_a, out, '--trim-m', '0', '--exclude', f'{mid.lat},{mid.lon},150') == 0
  assert '--trim-m 0 at the public level' in capsys.readouterr().err
  kept = positions(out_log(out))
  assert min(geo.haversine_m(lat, lon, mid.lat, mid.lon) for _, lat, lon in kept) > 150
  inside = [f for f in a_survey.fixes if geo.haversine_m(f.lat, f.lon, mid.lat, mid.lon) <= 150]
  rec = record(out)
  assert rec['gps_removed']['zone_kinds'] == ['user'] and rec['policy']['exclude_radii_m'] == [150.0]
  # one pass through the zone: one window; only the fixes in it (plus the interpolated edges) are removed
  assert len(rec['gps_removed']['windows_mono']) == 1
  assert len(inside) <= rec['gps_removed']['n_points'] <= len(inside) + 2 and len(kept) == 598 - rec['gps_removed']['n_points']
  assert f'{mid.lat:.4f}' not in json.dumps(rec)


def test_zone_passed_between_two_real_fixes(a_survey):
  """A zone centred between two consecutive real fixes, smaller than their spacing, contains no fix but is crossed."""
  fx = a_survey.fixes
  i = max(range(len(fx) - 1), key=lambda k: geo.haversine_m(fx[k].lat, fx[k].lon, fx[k + 1].lat, fx[k + 1].lon))
  a, b = fx[i], fx[i + 1]
  gap = geo.haversine_m(a.lat, a.lon, b.lat, b.lon)
  assert gap > 2.0   # ~30 m/s at 10 Hz
  lat, lon = (a.lat + b.lat) / 2, (a.lon + b.lon) / 2
  z = redact.Zone('user', lat, lon, gap / 4)
  assert not [f for f in fx if geo.haversine_m(f.lat, f.lon, lat, lon) <= z.radius_m]
  ws = redact.remove_windows(fx, [z], 0.0, fx[0].mono_s, fx[-1].mono_s)
  assert len(ws) == 1 and a.mono_s < ws[0][0] < ws[0][1] < b.mono_s
  # the crossing lasts about half the gap's time (the chord through the centre is half the spacing)
  assert ws[0][1] - ws[0][0] == pytest.approx((b.mono_s - a.mono_s) / 2, rel=0.05)


def test_grid_snapping_on_real_track(drive_a, a_survey, tmp_path):
  out = tmp_path / 'out'
  assert redact_route(drive_a, out, '--grid-m', '50') == 0
  kept = positions(out_log(out))
  cells = {(lat, lon) for _, lat, lon in kept}
  assert 10 < len(cells) < 40   # ~0.85 km of road on a 50 m grid
  for lat, lon in cells:
    assert redact.snap(lat, lon, 50) == pytest.approx((lat, lon), abs=1e-9)
  st, en = a_survey.fixes[0], a_survey.fixes[-1]
  assert all(geo.haversine_m(lat, lon, st.lat, st.lon) > TRIM_M and geo.haversine_m(lat, lon, en.lat, en.lon) > TRIM_M
             for lat, lon in cells)
  # every published cell is within half a cell diagonal of a real fix
  for lat, lon in cells:
    assert min(geo.haversine_m(lat, lon, f.lat, f.lon) for f in a_survey.fixes) <= 50 * 2 ** 0.5 / 2 + 0.5


def test_snap_on_real_positions(a_survey):
  for f in a_survey.fixes[::25]:
    for g in (10.0, 100.0):
      s = redact.snap(f.lat, f.lon, g)
      assert redact.snap(*s, g) == pytest.approx(s, abs=1e-9)
      assert geo.haversine_m(f.lat, f.lon, *s) <= g * 2 ** 0.5 / 2 + 0.01


def test_last_gps_warning_without_init_data(c2k_pub, a_pub):
  for out in (c2k_pub, a_pub):
    w = record(out)['warnings']
    assert any('no initData' in x for x in w)


# ---------------------------------------------------------------- video

def test_keep_video_copies_real_fcamera_and_lists_frames_in_removed_windows(c2k, c2k_pub):
  src_seg = segments.resolve_inputs([c2k]).segments[0]
  (vid,) = glob.glob(os.path.join(c2k_pub, '*', 'fcamera.hevc'))
  assert ev.sha256_file(vid) == ev.sha256_file(src_seg.files['fcamera'])
  rec = record(c2k_pub)
  assert rec['video']['written'] is True
  ranges = rec['video_frames_in_trim_zones']['fcamera']
  listed = {i for _, a, b in ranges for i in range(a, b + 1)}
  # frame times from the real encoder index; the unlisted frames are exactly those outside every removed window
  drive = load_drive(segments.resolve_inputs([c2k]), 'rlog', services={'encode'})
  table = frames.build_frame_table(drive.encode.get(frames.CAMERA_ENCODE_SERVICE['fcamera'], []), 'fcamera')
  assert len(table) == 1200
  ws = rec['gps_removed']['windows_mono']
  for f in table:
    t = f.ts_sof / 1e9
    assert (f.frame_idx in listed) == any(a - 1e-3 <= t <= b + 1e-3 for a, b in ws), f.frame_idx
  unlisted = sorted(set(range(1200)) - listed)
  assert 5 < len(unlisted) < 30   # 0.6 s of kept GPS in the middle of the segment, at 20 fps
  kept_t = [t for t, _, _ in positions(out_log(c2k_pub))]
  assert min(kept_t) - 0.15 < table[unlisted[0]].ts_sof / 1e9 and table[unlisted[-1]].ts_sof / 1e9 < max(kept_t) + 0.15


def test_no_video_by_default(c2k_int):
  assert not [p for p in files(c2k_int) if p.endswith(('.hevc', '.ts'))]
  assert record(c2k_int)['video']['written'] is False
  assert record(c2k_int)['video_frames_in_trim_zones']['fcamera']   # still listed for when video is published


# ---------------------------------------------------------------- output layout, sealing, determinism, lineage

def test_output_is_a_sealed_route_evidence_verifies(c2k_pub, a_pub):
  for out in (c2k_pub, a_pub):
    fails, _, man = evidence_tool.verify_dir(out)
    assert fails == [] and man['derived_from']['kind'] == 'redaction'
    (route,) = segments.discover(out)
    assert route.route_id == record(out)['route_id']
    assert re.fullmatch(segments.ROUTE_PART, route.route_id)
    ents = ev.Ledger(os.path.join(out, redact.CUSTODY)).entries()
    assert ents[0]['action'] == 'seal' and ents[0]['extra']['derived_by'] == 'redaction'
  with open(os.path.join(c2k_pub, redact.REPORT), encoding='utf-8') as f:
    checks = {c['check_id']: c['status'] for c in json.load(f)['checks']}
  # the redacted 2018 copy is still one consistent recording: encoder index and video agree
  assert checks['ENCODE_CONTINUITY'] == 'PASS' and checks['VIDEO_FRAME_COUNT'] == 'PASS' and checks['MONO_ORDER'] == 'PASS'


def test_tampered_redacted_copy_fails_verification(a_pub, tmp_path):
  cp = tmp_path / 'cp'
  shutil.copytree(a_pub, cp)
  realdata.flip_byte(out_log(cp), 1000)
  fails, _, _ = evidence_tool.verify_dir(str(cp))
  assert any(f.startswith('MODIFIED') for f in fails)


def test_deterministic_and_seeded(drive_a, a_pub, tmp_path):
  again = tmp_path / 'again'
  assert redact_route(drive_a, again) == 0
  assert ev.canonical_json(record(again)) == ev.canonical_json(record(a_pub))
  assert ev.sha256_file(out_log(again)) == ev.sha256_file(out_log(a_pub))
  other = tmp_path / 'other'
  assert redact_route(drive_a, other, seed='another-long-seed-0002') == 0
  r1, r2 = record(a_pub), record(other)
  assert r1['route_id'] != r2['route_id'] and r1['seed_check'] != r2['seed_check']
  assert r1['original']['file_commitments'] != r2['original']['file_commitments']


def test_pseudonymous_ids_match_device_layout():
  for rid in (C2K19_ROUTE_NAME, realdata.ci_segment_dir('A').rsplit('--', 1)[0]):
    new = redact.pseudonymous_route_id(SEED.encode(), rid)
    assert re.fullmatch(segments.DEVICE_SEG_DIR, f'{new}--0') and C2K19_ROUTE_NAME not in new
  assert redact.dongle_pseudonym(SEED.encode(), C2K19_DONGLE) != C2K19_DONGLE


def test_verify_lineage_confirms_with_video(c2k, c2k_pub, capsys):
  assert run('verify-lineage', c2k, c2k_pub, '--seed', SEED) == 0
  out = capsys.readouterr().out
  assert 'LINEAGE CONFIRMED' in out and out.count('MATCH ') == 2   # rlog and fcamera


def test_verify_lineage_failures(drive_a, drive_b, a_pub, a_survey, tmp_path, capsys):
  assert run('verify-lineage', drive_a, a_pub, '--seed', 'not-the-seed-12345') == 64
  assert run('verify-lineage', drive_b, a_pub, '--seed', SEED) == 4   # a different real drive
  mid = a_survey.fixes[300]   # a zone the copy was not made with (at a real position of the drive)
  assert run('verify-lineage', drive_a, a_pub, '--seed', SEED, '--exclude', f'{mid.lat},{mid.lon},100') == 64
  # an edited original (one byte of the real log flipped) is detected
  orig = tmp_path / 'orig'
  shutil.copytree(drive_a, orig)
  realdata.flip_byte(out_log_or_src(orig), 5000)
  capsys.readouterr()
  assert run('verify-lineage', orig, a_pub, '--seed', SEED) == 4
  assert 'ORIGINAL DIFFERS' in capsys.readouterr().out
  # an edited published copy, and a file slipped into it
  pub = tmp_path / 'pub'
  shutil.copytree(a_pub, pub)
  realdata.flip_byte(out_log(pub), 2000)
  shutil.copyfile(out_log_or_src(drive_b), os.path.join(os.path.dirname(out_log(pub)), 'qlog.zst'))
  assert run('verify-lineage', drive_a, pub, '--seed', SEED) == 4
  out = capsys.readouterr().out
  assert 'file changed since redaction' in out and 'EXTRA' in out and 'LINEAGE NOT CONFIRMED' in out


def test_verify_lineage_with_zones(drive_a, a_survey, tmp_path, capsys):
  mid = a_survey.fixes[300]
  z = f'{mid.lat},{mid.lon},120'
  out = tmp_path / 'out'
  assert redact_route(drive_a, out, '--exclude', z) == 0
  assert run('verify-lineage', drive_a, out, '--seed', SEED, '--exclude', z) == 0
  assert run('verify-lineage', drive_a, out, '--seed', SEED) == 64


def test_sealed_source_ledger_gets_export_entry(drive_a, tmp_path):
  src = tmp_path / 'src'
  shutil.copytree(drive_a, src)
  evidence_tool.main(['seal', str(src), '--case', 'case-1', '--operator', 'tester'])   # exit code is the integrity verdict
  assert (src / redact.MANIFEST).is_file()
  out = tmp_path / 'out'
  assert redact_route(src, out, '--operator', 'tester') == 0
  ents = ev.Ledger(str(src / redact.CUSTODY)).entries()
  assert [e['action'] for e in ents] == ['seal', 'redacted export']
  assert ents[1]['extra']['level'] == 'public' and ents[1]['outputs']
  assert record(out)['original']['manifest_sha256'] == ev.sha256_file(str(src / redact.MANIFEST))
  assert evidence_tool.verify_dir(str(src))[0] == []


# ---------------------------------------------------------------- damaged, partial and unusual real inputs

def test_truncated_rlog_is_redacted_and_recorded(drive_a, tmp_path):
  src = tmp_path / 'src'
  shutil.copytree(drive_a, src)
  realdata.truncate_file(out_log_or_src(src), 0.5)
  out = tmp_path / 'out'
  assert redact_route(src, out) == 0
  (t,) = record(out)['truncated_inputs']
  assert t['role'] == 'rlog' and not t['decompress_complete'] and 0 < t['events_parsed']


def test_truncated_rlog_does_not_hide_the_qlog_end(drive_a, a_survey, tmp_path):
  """The rlog is cut in half; a full copy of the same real log is present as the qlog. The end zone comes from the qlog."""
  src = tmp_path / 'src'
  shutil.copytree(drive_a, src)
  rl = out_log_or_src(src)
  shutil.copyfile(rl, os.path.join(os.path.dirname(rl), 'qlog.zst'))
  realdata.truncate_file(rl, 0.5)
  sv = redact.survey_logs(segments.resolve_inputs([str(src)]))
  assert sv.fixes[-1].mono_s == a_survey.fixes[-1].mono_s
  out = tmp_path / 'out'
  assert redact_route(src, out) == 0
  en = a_survey.fixes[-1]
  for p in (out_log(out, 'rlog'), out_log(out, 'qlog')):
    assert all(geo.haversine_m(lat, lon, en.lat, en.lon) > TRIM_M for _, lat, lon in positions(p))


def test_route_without_gps_and_with_an_emptied_segment(model_events, tmp_path, capsys):
  """The real model replay has no GPS; segment 1 is a copy of it emptied to 0 bytes (power loss)."""
  src = tmp_path / 'src'
  realdata.write_events(src / '0000002a--0123456789--0' / 'rlog.zst', model_events)
  realdata.write_events(src / '0000002a--0123456789--1' / 'rlog.zst', model_events)
  realdata.truncate_file(src / '0000002a--0123456789--1' / 'rlog.zst', 0.0)
  out = tmp_path / 'out'
  assert redact_route(src, out) == 0
  rec = record(out)
  assert any('no usable GPS fixes' in w for w in rec['warnings'])
  assert [t['seg'] for t in rec['truncated_inputs']] == [1]
  # driverStateV2 (the driver's face model output) is dropped, the road model outputs are kept
  assert rec['per_service']['driverStateV2']['kept'] == 0 and rec['per_service']['modelV2']['kept'] > 0


def test_missing_segment_is_recorded(drive_a, drive_b, tmp_path):
  src = tmp_path / 'src'
  name = realdata.ci_segment_dir('A').rsplit('--', 1)[0]
  shutil.copytree(os.path.join(drive_a, realdata.ci_segment_dir('A')), src / f'{name}--0')
  shutil.copytree(os.path.join(drive_b, realdata.ci_segment_dir('B')), src / f'{name}--2')
  out = tmp_path / 'out'
  assert redact_route(src, out) == 0
  assert record(out)['missing_segments'] == [1]
  assert len(glob.glob(os.path.join(str(out), '*--*', 'rlog.zst'))) == 2


def test_leak_scan_deletes_output(c2k, tmp_path, monkeypatch, capsys):
  """If the per-event guards failed, the final scan still catches the real dongle id and nothing is left behind."""
  monkeypatch.setattr(redact, 'scrub_log_text', lambda text, ctx: text)
  monkeypatch.setattr(redact, 'residual_identifier', lambda data, needles: False)
  out = tmp_path / 'out'
  assert redact_route(c2k, out, '--level', 'internal') == 2
  assert not out.exists()
  err = capsys.readouterr().err
  assert 'LEAK' in err and 'dongle_id' in err and C2K19_DONGLE not in err


def test_residual_identifier_guard_drops_events(c2k, tmp_path, monkeypatch):
  """Without the swaglog rewrite, the per-event guard drops every line that still names the dongle."""
  monkeypatch.setattr(redact, 'scrub_log_text', lambda text, ctx: text)
  out = tmp_path / 'out'
  assert redact_route(c2k, out, '--level', 'internal') == 0
  assert record(out)['dropped_residual_identifier'] == {'logMessage': 6857}


# ---------------------------------------------------------------- CLI

def test_usage_errors(drive_a, a_pub, tmp_path, capsys):
  out = tmp_path / 'x'
  assert redact_route(drive_a, out, seed='') == 64
  assert redact_route(str(tmp_path / 'nope'), out) == 64
  assert redact_route(drive_a, a_pub) == 64                                  # not empty
  assert redact_route(drive_a, os.path.join(drive_a, 'inside')) == 64        # inside SRC
  assert redact_route(drive_a, out, '--exclude', '95,0,10') == 64
  assert redact_route(drive_a, out, '--exclude', '32,-117') == 64
  assert redact_route(drive_a, out, '--grid-m', '0.5') == 64
  assert redact_route(drive_a, out, '--trim-m', '-1') == 64
  assert redact_route(drive_a, out, '--level', 'secret') == 64
  assert run('logs', drive_a, out) == 64                                     # --seed is required
  assert run('verify-lineage', drive_a, tmp_path, '--seed', SEED) == 64      # no REDACTION.json
  assert run() == 64
  assert not out.exists()
  capsys.readouterr()
  assert redact_route(drive_a, out, seed='short') == 0
  assert 'shorter than 12' in capsys.readouterr().err


# ---------------------------------------------------------------- geo: maps and tables made by geolocate.py

def _geojson_line(path) -> list[tuple[float, float]]:
  with open(path, encoding='utf-8') as f:
    fc = json.load(f)
  out = []
  for ft in fc['features']:
    g = ft['geometry'] or {}
    if g.get('type') == 'LineString':
      out += [(c[1], c[0]) for c in g['coordinates']]
    elif g.get('type') == 'MultiLineString':
      out += [(c[1], c[0]) for part in g['coordinates'] for c in part]
  return out


def _gpx_points(path) -> list[tuple[float, float]]:
  return [(float(a), float(b)) for a, b in re.findall(r'<trkpt lat="([-\d.]+)" lon="([-\d.]+)"', open(path).read())]


def _kml_track(path) -> list[tuple[float, float]]:
  return [(float(b), float(a)) for a, b in re.findall(r'<gx:coord>([-\d.]+) ([-\d.]+) [-\d.]+</gx:coord>', open(path).read())]


def _kml_line(path) -> list[tuple[float, float]]:
  out = []
  for blk in re.findall(r'<coordinates>(.*?)</coordinates>', open(path).read(), re.S):
    out += [(float(t.split(',')[1]), float(t.split(',')[0])) for t in blk.split()]
  return out


def test_geo_trims_real_geolocate_outputs(a_geo, drive_a, tmp_path):
  ins = [a_geo / f'track.{e}' for e in ('geojson', 'gpx', 'kml')]
  orig = _gpx_points(ins[1])
  assert len(orig) == 598
  out = tmp_path / 'pub'
  assert run('geo', *ins, '--out-dir', out, '--trim-m', '300', '--identifiers-from', drive_a) == 0
  st, en = orig[0], orig[-1]
  cum = geo.cumulative_distance_m([p[0] for p in orig], [p[1] for p in orig])
  expect = [p for p, c in zip(orig, cum, strict=True) if 300 <= c <= cum[-1] - 300 and
            geo.haversine_m(*p, *st) >= 300 and geo.haversine_m(*p, *en) >= 300]
  got = {'gpx': _gpx_points(out / 'track.gpx'), 'geojson': _geojson_line(out / 'track.geojson'),
         'kml_track': _kml_track(out / 'track.kml'), 'kml_line': _kml_line(out / 'track.kml')}
  for k, pts in got.items():
    assert len(pts) == pytest.approx(len(expect), abs=1), k   # boundary fix differs only by the inputs' rounding
    for lat, lon in pts:
      assert geo.haversine_m(lat, lon, *st) >= 299.9 and geo.haversine_m(lat, lon, *en) >= 299.9, k
  with open(out / redact.GEO_REDACTION, encoding='utf-8') as f:
    rec = json.load(f)
  assert [x['kind'] for x in rec['files']] == ['geojson', 'gpx', 'kml'] and rec['policy']['identifiers_from_route'] is True
  vin = car_vin(drive_a).lower().encode()
  for p in files(out):
    data = open(p, 'rb').read()
    assert vin not in data.lower()
    assert f'{st[0]:.4f}'.encode() not in data or f'{st[1]:.4f}'.encode() not in data


def test_geo_exclusion_zone_and_kml_split(a_geo, a_survey, tmp_path):
  mid = a_survey.fixes[300]
  out = tmp_path / 'pub'
  assert run('geo', a_geo / 'track.kml', a_geo / 'track.geojson', '--out-dir', out, '--exclude', f'{mid.lat},{mid.lon},100') == 0
  kml = open(out / 'track.kml').read()
  assert kml.count('<gx:Track>') == 2 and '<gx:MultiTrack>' in kml   # the track is cut in two around the zone
  assert kml.count('<LineString>') == 2 and '<MultiGeometry>' in kml
  for lat, lon in _kml_track(out / 'track.kml') + _kml_line(out / 'track.kml') + _geojson_line(out / 'track.geojson'):
    assert geo.haversine_m(lat, lon, mid.lat, mid.lon) > 100
  # <when> stays paired with <gx:coord>
  for blk in re.findall(r'<gx:Track>(.*?)</gx:Track>', kml, re.S):
    assert blk.count('<when>') == blk.count('<gx:coord>') > 2


def test_geo_frame_kml_camera_inside_zone_is_removed(c2k, tmp_path):
  d = tmp_path / 'frame'
  assert geolocate.main(['frame', c2k, '--frame', '40:600', '-o', str(d)]) == 0
  with open(d / 'still.json', encoding='utf-8') as f:
    cam = json.load(f)
  out = tmp_path / 'pub'
  assert run('geo', d / 'still.kml', d / 'cone.geojson', '--out-dir', out, '--exclude', f'{cam["lat"]},{cam["lon"]},100') == 0
  kml = open(out / 'still.kml').read()
  assert '<PhotoOverlay' not in kml and '<Placemark' not in kml and '<Camera' not in kml
  assert f'{cam["lat"]:.4f}' not in kml + open(out / 'cone.geojson').read()
  far = tmp_path / 'far'   # a zone 1.5 km away changes nothing
  lat2, lon2 = geo.from_enu(cam['lat'], cam['lon'], 1500.0, 0.0)
  assert run('geo', d / 'still.kml', '--out-dir', far, '--exclude', f'{lat2},{lon2},100') == 0
  kml2 = open(far / 'still.kml').read()
  assert kml2.count('<Placemark>') == 2 and '<PhotoOverlay>' in kml2
  assert f'{cam["lon"]:.7f}' in kml2


def test_geo_csv_from_real_fixes(a_survey, drive_a, tmp_path):
  src = tmp_path / 'fixes.csv'
  with open(src, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['mono_s', 'latitude', 'longitude', 'speed_mps', 'vin'])
    vin = car_vin(drive_a)   # the drive's real VIN, as a careless export would carry it
    for fx in a_survey.fixes:
      w.writerow([f'{fx.mono_s:.3f}', f'{fx.lat:.7f}', f'{fx.lon:.7f}', f'{fx.speed:.2f}', vin])
  out = tmp_path / 'pub'
  assert run('geo', src, '--out-dir', out, '--trim-m', '400', '--grid-m', '25') == 0
  with open(out / 'fixes.csv', newline='') as f:
    rows = list(csv.reader(f))
  assert rows[0] == ['mono_s', 'latitude', 'longitude', 'speed_mps']   # the vin column is stripped
  assert vin.lower() not in (out / 'fixes.csv').read_text().lower()
  st, en = a_survey.fixes[0], a_survey.fixes[-1]
  body = rows[1:]
  assert 0 < len(body) < len(a_survey.fixes)
  for r in body:
    lat, lon = float(r[1]), float(r[2])
    assert redact.snap(lat, lon, 25) == pytest.approx((lat, lon), abs=1e-7)
    assert geo.haversine_m(lat, lon, st.lat, st.lon) > 400 and geo.haversine_m(lat, lon, en.lat, en.lon) > 400
  # a table with a latitude but no longitude column cannot be redacted safely
  bad = tmp_path / 'bad.csv'
  with open(bad, 'w', newline='') as f:
    csv.writer(f).writerows([['latitude', 'speed']] + [[f'{fx.lat:.7f}', f'{fx.speed:.2f}'] for fx in a_survey.fixes[:20]])
  assert run('geo', bad, '--out-dir', tmp_path / 'bad_out') == 64


def test_geo_strips_identifiers_and_bbox(a_geo, drive_a, tmp_path):
  """A copy of the real GeoJSON with the real VIN and dongle-style properties added, and a bbox of the full track."""
  with open(a_geo / 'track.geojson', encoding='utf-8') as f:
    fc = json.load(f)
  vin = car_vin(drive_a)
  lats = [c[1] for ft in fc['features'] if ft['geometry']['type'] == 'LineString' for c in ft['geometry']['coordinates']]
  lons = [c[0] for ft in fc['features'] if ft['geometry']['type'] == 'LineString' for c in ft['geometry']['coordinates']]
  fc['bbox'] = [min(lons), min(lats), max(lons), max(lats)]
  fc['features'][0]['properties'].update({'vin': vin, 'note': f'car {vin}', 'dongle_id': C2K19_DONGLE})   # real identifiers
  src = tmp_path / 'in' / 'track.geojson'
  src.parent.mkdir()
  src.write_text(json.dumps(fc))
  out = tmp_path / 'pub'
  assert run('geo', src, '--out-dir', out, '--trim-m', '300', '--identifiers-from', drive_a) == 0
  data = (out / 'track.geojson').read_text()
  assert vin not in data and '"bbox"' not in data and 'dongle_id' not in data and C2K19_DONGLE not in data
  with open(out / redact.GEO_REDACTION, encoding='utf-8') as f:
    counts = json.load(f)['files'][0]['counts']
  assert counts['bbox_removed'] == 1 and counts['properties_stripped'] >= 3


def test_geo_leak_scan_deletes_outputs(a_geo, drive_a, tmp_path, monkeypatch, capsys):
  with open(a_geo / 'track.geojson', encoding='utf-8') as f:
    fc = json.load(f)
  fc['features'][0]['properties']['note'] = car_vin(drive_a)
  src = tmp_path / 'in' / 'track.geojson'
  src.parent.mkdir()
  src.write_text(json.dumps(fc))
  monkeypatch.setattr(redact, 'strip_props', lambda d, rules: d)   # sabotage the property filter
  out = tmp_path / 'pub'
  assert run('geo', src, '--out-dir', out, '--identifiers-from', drive_a) == 2
  assert not list(out.glob('*'))
  assert 'LEAK' in capsys.readouterr().err


def test_geo_usage_errors(a_geo, tmp_path):
  assert run('geo', a_geo / 'track.kml', '--out-dir', tmp_path / 'o', '--exclude-last-gps', '300') == 64   # needs --identifiers-from
  assert run('geo', a_geo / 'track.kml', a_geo / 'track.kml', '--out-dir', tmp_path / 'o') == 64           # same name twice
  assert run('geo', a_geo / 'track.kml', '--out-dir', a_geo) == 64                                         # would overwrite
  assert run('geo', tmp_path / 'missing.gpx', '--out-dir', tmp_path / 'o') == 64
  other = tmp_path / 'track.txt'
  shutil.copyfile(a_geo / 'track.gpx', other)
  assert run('geo', other, '--out-dir', tmp_path / 'o') == 64                                              # unsupported type
  assert run('geo', a_geo / 'track.gpx', '--out-dir', tmp_path / 'o', '--grid-m', '0.2') == 64


def test_strip_userinfo_on_real_remote():
  assert redact.strip_userinfo('https://github.com/commaai/openpilot.git') == 'https://github.com/commaai/openpilot.git'
  assert redact.strip_userinfo('https://u:t@github.com/commaai/openpilot.git') == 'https://github.com/commaai/openpilot.git'
  assert redact.git_host('git@github.com:commaai/openpilot.git') == 'github.com'


def test_commitment_rule_is_reproducible(c2k, c2k_pub):
  """Anyone holding the original and the seed can recompute the file commitments in REDACTION.json."""
  seg = segments.resolve_inputs([c2k]).segments[0]
  got = {(c['seg'], c['role']): c['commitment'] for c in record(c2k_pub)['original']['file_commitments']}
  for role in ('rlog', 'fcamera'):
    want = hashlib.sha256(SEED.encode() + ev.sha256_file(seg.files[role]).encode('ascii')).hexdigest()
    assert got[(40, role)] == want


# ---------------------------------------------------------------- audit additions (real recordings only)

def test_path_trim_measured_on_one_receiver(c2k_survey):
  """The 2018 log has 10 Hz u-blox and 1 Hz Android fixes ~3 m apart. Interleaved, they zig-zag and overstate the distance
  driven (by ~18% on this segment), which would shorten the trimmed distance; the trim is measured on the u-blox track."""
  fx = c2k_survey.fixes
  ublox = [f for f in fx if f.service == 'gpsLocationExternal']
  merged_m = geo.cumulative_distance_m([f.lat for f in fx], [f.lon for f in fx])[-1]
  cum = geo.cumulative_distance_m([f.lat for f in ublox], [f.lon for f in ublox])
  assert merged_m > 1.1 * cum[-1]   # the zig-zag is real on this recording
  (w0, w1) = redact.remove_windows(fx, [], TRIM_M, c2k_survey.lo_s, c2k_survey.hi_s)
  ts = [f.mono_s for f in ublox]

  def dist_at(t):   # u-blox distance driven at mono time t (linear between 10 Hz fixes)
    i = max(1, min(len(ts) - 1, next(k for k, x in enumerate(ts) if x >= t)))
    return cum[i - 1] + (t - ts[i - 1]) / (ts[i] - ts[i - 1]) * (cum[i] - cum[i - 1])
  assert dist_at(w0[1]) == pytest.approx(TRIM_M, abs=0.5)
  assert dist_at(w1[0]) == pytest.approx(cum[-1] - TRIM_M, abs=0.5)


def test_redaction_record_has_no_coordinates(c2k, c2k_pub, a_pub, c2k_survey, a_survey):
  for out, sv, src in ((c2k_pub, c2k_survey, c2k), (a_pub, a_survey, None)):
    rec = record(out)
    assert rec['schema'] == redact.SCHEMA and rec['limitations'] == redact.LIMITATIONS
    assert rec['seed_check'] == redact.seed_check(SEED.encode())
    txt = json.dumps(rec)
    for f in (sv.fixes[0], sv.fixes[-1]):
      assert f'{f.lat:.4f}' not in txt and f'{f.lon:.4f}' not in txt
    if src is not None:   # one commitment per original file (rlog and the real video)
      assert len(rec['original']['file_commitments']) == sum(len(s.files) for s in segments.resolve_inputs([src]).segments) == 2


def test_leak_scan_finds_real_identifiers_and_positions(drive_a, a_survey, a_pub, a_geo):
  """The scan that guards every output finds the real VIN and the real start position in the original drive (as the
  float64 pair the GPS message stores, and as text in geolocate's GPX), and finds neither in the redacted copy."""
  route = segments.resolve_inputs([drive_a])
  needles = redact.survey_needles(a_survey, route)
  st = a_survey.fixes[0]
  needles.add_coord('start_coordinates', st.lat, st.lon, TRIM_M)
  orig = realdata.raw_log_bytes(out_log_or_src(drive_a))
  assert set(redact.scan_bytes(orig, needles)) >= {'vin', 'start_coordinates'}
  assert 'start_coordinates' in redact.scan_bytes(open(a_geo / 'track.gpx', 'rb').read(), needles)
  assert redact.scan_bytes(realdata.raw_log_bytes(out_log(a_pub)), needles) == []
  # a coordinate pair counts only when lat and lon are printed near each other
  lat_s, lon_s = f'{st.lat:.4f}'.encode(), f'{st.lon:.4f}'.encode()
  assert redact.scan_bytes(lat_s + b' ' * (2 * redact.COORD_STRING_WINDOW) + lon_s, needles) == []


def test_grid_snapping_never_publishes_inside_a_zone(drive_a, a_survey, a_pub, tmp_path):
  """A 300 m grid moves a point by up to 212 m: points just outside the 500 m start/end zones must not snap into them."""
  out = tmp_path / 'g300'
  assert redact_route(drive_a, out, '--grid-m', '300') == 0
  st, en = a_survey.fixes[0], a_survey.fixes[-1]
  kept = positions(out_log(out))
  for _, lat, lon in kept:
    assert geo.haversine_m(lat, lon, st.lat, st.lon) > TRIM_M and geo.haversine_m(lat, lon, en.lat, en.lon) > TRIM_M
  # on this drive the guard does work: fewer positions are published than without the grid
  assert len(kept) < len(positions(out_log(a_pub)))


def test_verify_lineage_rejects_paths_outside_redacted_dir(drive_a, a_pub, tmp_path, capsys):
  """A forger edits the published REDACTION.json to point an output at a file outside the copy."""
  bad = tmp_path / 'esc'
  shutil.copytree(a_pub, bad)
  rec = record(bad)
  rec['outputs'][0]['relpath'] = os.path.join('..', '..', 'etc', 'passwd')
  ev.write_canonical(os.path.join(bad, redact.REDACTION), rec)
  capsys.readouterr()
  assert run('verify-lineage', drive_a, bad, '--seed', SEED) == 4
  assert 'outside the redacted folder' in capsys.readouterr().out


def test_road_frame_images_in_log_follow_video_rules(c2k, c2k_pub, tmp_path):
  """2018 logs left FrameData.image empty; newer devices can embed road frames. Real JPEGs of the segment's own video are
  put into the real narrowRoadCameraState events (k-th event <- k-th frame). Without --keep-video every embedded image is
  cleared; with it, only those inside a removed window are."""
  import subprocess
  seg = segments.resolve_inputs([c2k]).segments[0]
  win = record(c2k_pub)['gps_removed']['windows_mono']
  evs = realdata.load_events(seg.files['rlog'])
  cams = [e for e in evs if e.which() == 'narrowRoadCameraState']
  assert len(cams) == 1200 and all(len(e.narrowRoadCameraState.image) == 0 for e in cams)
  inside = lambda e: any(a <= e.logMonoTime / 1e9 <= b for a, b in win)  # noqa: E731
  outs = [k for k, e in enumerate(cams) if not inside(e)]
  pick = sorted(set(range(0, 1200, 200)) | set(outs[:2]))
  assert any(k in outs for k in pick) and any(k not in outs for k in pick)
  jd = tmp_path / 'jpg'
  jd.mkdir()
  sel = '+'.join(f'eq(n\\,{k})' for k in pick)
  subprocess.run(['ffmpeg', '-v', 'error', '-f', 'hevc', '-i', seg.files['fcamera'], '-vf', f'select={sel}', '-vsync', '0',
                  '-q:v', '8', str(jd / '%02d.jpg')], check=True)
  jpgs = sorted(jd.glob('*.jpg'))
  assert len(jpgs) == len(pick)
  for k, j in zip(pick, jpgs, strict=True):
    cams[k].narrowRoadCameraState.image = j.read_bytes()
  src = tmp_path / 'src'
  sd = src / os.path.basename(os.path.dirname(seg.files['rlog']))
  realdata.write_events(sd / 'rlog.bz2', evs)
  shutil.copyfile(seg.files['fcamera'], sd / 'fcamera.hevc')
  for extra, want_kept in (((), 0), (('--keep-video',), sum(k in outs for k in pick))):
    out = tmp_path / f'out{len(extra)}'
    assert redact_route(src, out, *extra) == 0
    imgs = [bytes(m.image) for _, w, m in timed(out_log(out)) if w == 'narrowRoadCameraState']
    assert len(imgs) == 1200 and sum(len(x) > 0 for x in imgs) == want_kept
    assert record(out)['per_service']['narrowRoadCameraState']['modified'] == len(pick) - want_kept
    assert record(out)['gps_removed']['windows_mono'] == win
