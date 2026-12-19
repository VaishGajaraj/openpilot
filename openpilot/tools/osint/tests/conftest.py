"""Real-recording fixtures. Every test runs on real drives (see common/realdata.py); none are generated.

The pinned files are downloaded once into OSINT_REALDATA_DIR (default ~/.cache/openpilot/osint_realdata). Without
network access the tests that need a missing file are skipped, or fail if OSINT_REQUIRE_REALDATA=1.
"""
import os
import shutil

import pytest

from openpilot.tools.osint.common import realdata


def _need(key: str):
  try:
    return realdata.fetch(key)
  except realdata.RealDataUnavailable as e:
    if os.environ.get('OSINT_REQUIRE_REALDATA') == '1':
      pytest.fail(str(e))
    pytest.skip(f'real data unavailable: {e}')


@pytest.fixture(scope='session')
def real_files():
  """Callable key -> Path of a cached, verified real file (read-only: copy before modifying)."""
  return _need


@pytest.fixture(scope='session')
def _c2k19_master(tmp_path_factory):
  _need('c2k19/rlog')
  _need('c2k19/fcamera')
  return realdata.comma2k19_route(tmp_path_factory.mktemp('c2k19_master'))


@pytest.fixture(scope='session')
def _ci_masters(tmp_path_factory):
  out = {}
  for which in realdata.CI_SEGMENTS:
    for proc in realdata.CI_PROCESSES:
      _need(f'ci{which}/{proc}')
    out[which] = realdata.ci_route(tmp_path_factory.mktemp(f'ci{which}_master'), which)
  return out


@pytest.fixture
def c2k19_route(_c2k19_master, tmp_path):
  """A private copy of the real 2018 comma2k19 segment (rlog.bz2 + fcamera.hevc) as a route folder."""
  dst = tmp_path / 'c2k19'
  shutil.copytree(_c2k19_master, dst)
  return dst


@pytest.fixture
def ci_route_a(_ci_masters, tmp_path):
  """A private copy of real 2021 drive A (u-blox GPS with fix, carState, deviceMotion, calibration, carParams)."""
  dst = tmp_path / 'ciA'
  shutil.copytree(_ci_masters['A'], dst)
  return dst


@pytest.fixture
def ci_route_b(_ci_masters, tmp_path):
  """A private copy of real 2021 drive B (starts while the GPS receiver has no fix)."""
  dst = tmp_path / 'ciB'
  shutil.copytree(_ci_masters['B'], dst)
  return dst


@pytest.fixture(scope='session')
def model_events():
  """Real modelV2 / cameraOdometry / driverStateV2 events from a model replay (20 s, no GPS). Treat as read-only."""
  _need('model/vff2')
  return realdata.model_events()
