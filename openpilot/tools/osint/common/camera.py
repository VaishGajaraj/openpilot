"""Camera intrinsics and pose for geolocation.

Intrinsics come from openpilot.common.transformations.camera.DEVICE_CAMERAS. The
wide (ecamera) and cabin (dcamera) cameras are fisheye lenses; the repo stores
pinhole approximations for them, so anything derived from them is approximate
(fisheye=True).

Calibration sign: extrinsicsCalibration.rpyCalib[2] (yaw) is the yaw of the
device relative to the direction of travel; a positive yaw moves the vanishing
point to the right in the image, so the camera optical axis points
course - yaw.
"""
import math
from dataclasses import dataclass

from openpilot.tools.osint.common.geo import wrap360

QCAMERA_SIZE = (526, 330)
_CAM_ATTR = {'fcamera': 'narrow_road', 'qcamera': 'narrow_road', 'ecamera': 'wide_road', 'dcamera': 'cabin'}


@dataclass(frozen=True)
class CameraModel:
  name: str
  width: int
  height: int
  fx: float
  fy: float
  cx: float
  cy: float
  fisheye: bool

  @property
  def hfov_deg(self) -> float:
    return math.degrees(2 * math.atan(self.width / (2 * self.fx)))

  @property
  def vfov_deg(self) -> float:
    return math.degrees(2 * math.atan(self.height / (2 * self.fy)))

  def bearing_offset_deg(self, u: float) -> float:
    """Horizontal angle of pixel column u from the optical axis (positive = right)."""
    return math.degrees(math.atan((u - self.cx) / self.fx))

  def elevation_offset_deg(self, v: float) -> float:
    """Vertical angle of pixel row v from the optical axis (positive = up)."""
    return math.degrees(math.atan((self.cy - v) / self.fy))

  def pixel_for_offset(self, rel_az_deg: float, rel_el_deg: float) -> tuple[float, float] | None:
    """Pixel (u, v) for image-plane angles: rel_az_deg = atan(x/z), rel_el_deg = atan(y/z) in the camera frame
    (x right, y up, z forward), the exact inverse of bearing_offset_deg and elevation_offset_deg.

    These are NOT world azimuth and elevation relative to the camera: for a direction at azimuth a and elevation e
    off the optical axis, atan(y/z) = atan(tan(e) / cos(a)). Convert first (chrono.camera_offsets and
    geolocate.project_direction do), or the row is off for points above or below the horizon away from the centre.
    None outside the image or behind the camera."""
    if abs(rel_az_deg) >= 90 or abs(rel_el_deg) >= 90:
      return None
    u = self.cx + self.fx * math.tan(math.radians(rel_az_deg))
    v = self.cy - self.fy * math.tan(math.radians(rel_el_deg))
    if not (0 <= u < self.width and 0 <= v < self.height):
      return None
    return u, v


def infer_device(device_type: str | None, sensor: str | None, camera: str, video_size: tuple[int, int]) -> tuple[str, str] | None:
  """The DEVICE_CAMERAS key for a log without (or with partial) device information, from the video's native size.

  Logs without initData (2018 EON logs such as comma2k19) give no device type, and old camera states give no
  sensor. Candidates consistent with what is known whose `camera` has exactly video_size are kept; the answer is
  returned only if they all share one set of intrinsics (e.g. 1164x874 is only the EON 'neo'), else None."""
  from openpilot.common.transformations.camera import DEVICE_CAMERAS
  if camera not in _CAM_ATTR or camera == 'qcamera':
    return None
  dt = device_type if device_type and device_type != 'unknown' else None
  sn = sensor if sensor and sensor != 'unknown' else None
  cands = []
  for (d, s), cfg in DEVICE_CAMERAS.items():
    if (dt and d != dt) or (sn and s != sn):
      continue
    c = getattr(cfg, _CAM_ATTR[camera])
    if c.width and (c.width, c.height) == (int(video_size[0]), int(video_size[1])):
      cands.append(((d, s), (c.width, c.height, c.focal_length)))
  if not cands or len({i for _, i in cands}) != 1:
    return None
  known = [k for k, _ in cands if 'unknown' not in k]
  return (known or [k for k, _ in cands])[0]


def camera_model(device_type: str, sensor: str, camera: str = 'fcamera', video_size: tuple[int, int] | None = None) -> CameraModel:
  """Intrinsics for (device_type, sensor, camera), rescaled to video_size if given (handles OS04C10 binning and qcamera).

  If (device_type, sensor) is not a known pair and video_size is given, the device is inferred from the video size
  when that is unambiguous (infer_device): a 2018 EON log has no initData, and its 1164x874 video identifies it."""
  from openpilot.common.transformations.camera import DEVICE_CAMERAS
  key = (str(device_type), str(sensor))
  if camera not in _CAM_ATTR:
    raise KeyError(f'unknown camera {camera!r}; expected one of {sorted(_CAM_ATTR)}')
  if key not in DEVICE_CAMERAS and video_size is not None:
    key = infer_device(device_type, sensor, camera, video_size) or key
  if key not in DEVICE_CAMERAS:
    raise KeyError(f'no camera intrinsics for device_type={device_type!r} sensor={sensor!r}; known: {sorted(DEVICE_CAMERAS)}')
  cfg = getattr(DEVICE_CAMERAS[key], _CAM_ATTR[camera])
  if not cfg.width:
    raise KeyError(f'device {device_type!r} has no {camera}')
  w, h, f = cfg.width, cfg.height, cfg.focal_length
  m = CameraModel(camera, w, h, f, f, w / 2.0, h / 2.0, camera in ('ecamera', 'dcamera'))
  target = QCAMERA_SIZE if camera == 'qcamera' else None
  if video_size is not None:
    target = (int(video_size[0]), int(video_size[1]))
  if target is not None and target != (w, h):
    sx, sy = target[0] / w, target[1] / h
    m = CameraModel(camera, target[0], target[1], m.fx * sx, m.fy * sy, m.cx * sx, m.cy * sy, m.fisheye)
  return m


def camera_pose(course_deg: float, calib) -> tuple[float, float, float, bool]:
  """(azimuth_deg, pitch_down_deg, sigma_deg, calibrated) of the optical axis from vehicle course and calibration."""
  if calib is not None and str(calib.status) == 'calibrated':
    return wrap360(course_deg - math.degrees(calib.rpy[2])), math.degrees(calib.rpy[1]), 1.0, True
  return wrap360(course_deg), 0.0, 4.0, False
