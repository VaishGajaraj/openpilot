"""GeoJSON / GPX / KML writers. Every writer serializes to bytes, runs the
identifier guard, then writes atomically (tmp file + os.replace), so a device
identifier can never reach a publishable file.
"""
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, UTC

COLORS = {'good': '#2e7d32', 'warn': '#f9a825', 'bad': '#c62828', 'info': '#1565c0', 'neutral': '#757575'}
GPX_NS = 'http://www.topografix.com/GPX/1/1'
OSINT_NS = 'https://github.com/commaai/openpilot/osint'
KML_NS = 'http://www.opengis.net/kml/2.2'
GX_NS = 'http://www.google.com/kml/ext/2.2'
MIN_IDENTIFIER_LEN = 6


class IdentifierLeak(ValueError):
  pass


def assert_no_identifiers(data: bytes, identifiers) -> None:
  """Raise IdentifierLeak if any identifier of >= 6 chars occurs in data (exact UTF-8 or case-insensitive)."""
  low = data.lower()
  for ident in identifiers or ():
    if not ident or len(ident) < MIN_IDENTIFIER_LEN:
      continue
    b = ident.encode('utf-8')
    if b in data or b.lower() in low:
      raise IdentifierLeak(f'refusing to write: output contains a device/owner identifier ({ident[:3]}...)')


def _atomic_write(path: str, data: bytes, identifiers) -> None:
  assert_no_identifiers(data, identifiers)
  d = os.path.dirname(os.path.abspath(path))
  os.makedirs(d, exist_ok=True)
  tmp = f'{path}.tmp'
  with open(tmp, 'wb') as f:
    f.write(data)
  os.replace(tmp, path)


def _iso(t: float) -> str:
  return datetime.fromtimestamp(t, UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


# ---------------------------------------------------------------- GeoJSON

def _ll(lat, lon) -> list[float]:
  return [round(float(lon), 6), round(float(lat), 6)]


def point_feature(lat, lon, props, color: str | None = None) -> dict:
  p = dict(props or {})
  if color:
    p.setdefault('marker-color', color)
  return {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': _ll(lat, lon)}, 'properties': p}


def line_feature(coords, props, color: str | None = None) -> dict:
  """coords are (lat, lon); emitted as [lon, lat] rounded to 6 dp with simplestyle stroke properties."""
  p = dict(props or {})
  if color:
    p.setdefault('stroke', color)
    p.setdefault('stroke-width', 4)
    p.setdefault('marker-color', color)
  return {'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [_ll(a, b) for a, b in coords]}, 'properties': p}


def polygon_feature(ring, props, color: str | None = None) -> dict:
  r = [_ll(a, b) for a, b in ring]
  if r and r[0] != r[-1]:
    r.append(r[0])
  p = dict(props or {})
  if color:
    p.setdefault('stroke', color)
    p.setdefault('stroke-width', 2)
    p.setdefault('fill', color)
    p.setdefault('fill-opacity', 0.25)
  return {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [r]}, 'properties': p}


def feature_collection(features, metadata: dict) -> dict:
  return {'type': 'FeatureCollection', 'metadata': metadata, 'features': list(features)}


def write_geojson(path: str, fc: dict, identifiers=()) -> None:
  data = json.dumps(fc, indent=1, ensure_ascii=False, allow_nan=False, default=str).encode('utf-8') + b'\n'
  _atomic_write(path, data, identifiers)


# ---------------------------------------------------------------- GPX

@dataclass
class TrackPoint:
  lat: float
  lon: float
  ele: float | None = None
  utc_s: float | None = None
  speed: float | None = None
  course: float | None = None
  h_acc: float | None = None
  source: str = ''


@dataclass
class Waypoint:
  lat: float
  lon: float
  utc_s: float | None
  name: str
  desc: str


def write_gpx(path: str, segments, waypoints=(), creator: str = 'openpilot-osint', identifiers=()) -> None:
  """GPX 1.1 with one trk, one trkseg per segment; extras in <extensions> under the osint namespace."""
  ET.register_namespace('', GPX_NS)
  ET.register_namespace('osint', OSINT_NS)
  g = f'{{{GPX_NS}}}'
  o = f'{{{OSINT_NS}}}'
  root = ET.Element(f'{g}gpx', {'version': '1.1', 'creator': creator})
  for w in waypoints:
    wp = ET.SubElement(root, f'{g}wpt', {'lat': f'{w.lat:.7f}', 'lon': f'{w.lon:.7f}'})
    if w.utc_s is not None:
      ET.SubElement(wp, f'{g}time').text = _iso(w.utc_s)
    ET.SubElement(wp, f'{g}name').text = w.name
    if w.desc:
      ET.SubElement(wp, f'{g}desc').text = w.desc
  trk = ET.SubElement(root, f'{g}trk')
  ET.SubElement(trk, f'{g}name').text = 'drive'
  for seg in segments:
    ts = ET.SubElement(trk, f'{g}trkseg')
    for p in seg:
      tp = ET.SubElement(ts, f'{g}trkpt', {'lat': f'{p.lat:.7f}', 'lon': f'{p.lon:.7f}'})
      if p.ele is not None:
        ET.SubElement(tp, f'{g}ele').text = f'{p.ele:.1f}'
      if p.utc_s is not None:
        ET.SubElement(tp, f'{g}time').text = _iso(p.utc_s)
      ext = ET.SubElement(tp, f'{g}extensions')
      if p.h_acc is not None:
        ET.SubElement(ext, f'{o}hacc').text = f'{p.h_acc:.2f}'
      if p.speed is not None:
        ET.SubElement(ext, f'{o}speed').text = f'{p.speed:.2f}'
      if p.course is not None:
        ET.SubElement(ext, f'{o}course').text = f'{p.course:.1f}'
      if p.source:
        ET.SubElement(ext, f'{o}source').text = p.source
  data = ET.tostring(root, encoding='utf-8', xml_declaration=True)
  _atomic_write(path, data, identifiers)


# ---------------------------------------------------------------- KML

def _k(tag: str) -> str:
  return f'{{{KML_NS}}}{tag}'


def _gx(tag: str) -> str:
  return f'{{{GX_NS}}}{tag}'


def _kml_color(color_hex: str, opacity: float = 1.0) -> str:
  """'#rrggbb' -> KML 'aabbggrr'."""
  c = color_hex.lstrip('#')
  a = max(0, min(255, round(opacity * 255)))
  return f'{a:02x}{c[4:6]}{c[2:4]}{c[0:2]}'


def kml_gx_track(points, name: str) -> ET.Element:
  pm = ET.Element(_k('Placemark'))
  ET.SubElement(pm, _k('name')).text = name
  tr = ET.SubElement(pm, _gx('Track'))
  ET.SubElement(tr, _k('altitudeMode')).text = 'clampToGround'
  for p in points:
    if p.utc_s is not None:
      ET.SubElement(tr, _k('when')).text = _iso(p.utc_s)
  for p in points:
    if p.utc_s is not None:
      ET.SubElement(tr, _gx('coord')).text = f'{p.lon:.7f} {p.lat:.7f} {0.0 if p.ele is None else p.ele:.1f}'
  return pm


def kml_linestring(coords, name: str, color_hex: str) -> ET.Element:
  pm = ET.Element(_k('Placemark'))
  ET.SubElement(pm, _k('name')).text = name
  st = ET.SubElement(ET.SubElement(pm, _k('Style')), _k('LineStyle'))
  ET.SubElement(st, _k('color')).text = _kml_color(color_hex)
  ET.SubElement(st, _k('width')).text = '4'
  ls = ET.SubElement(pm, _k('LineString'))
  ET.SubElement(ls, _k('tessellate')).text = '1'
  ET.SubElement(ls, _k('coordinates')).text = ' '.join(f'{lon:.7f},{lat:.7f},0' for lat, lon in coords)
  return pm


def kml_placemark_point(lat, lon, name: str, desc: str, utc_s: float | None = None) -> ET.Element:
  pm = ET.Element(_k('Placemark'))
  ET.SubElement(pm, _k('name')).text = name
  if desc:
    ET.SubElement(pm, _k('description')).text = desc
  if utc_s is not None:
    ET.SubElement(ET.SubElement(pm, _k('TimeStamp')), _k('when')).text = _iso(utc_s)
  ET.SubElement(ET.SubElement(pm, _k('Point')), _k('coordinates')).text = f'{lon:.7f},{lat:.7f},0'
  return pm


def kml_polygon(ring, name: str, color_hex: str, opacity: float = 0.3) -> ET.Element:
  pm = ET.Element(_k('Placemark'))
  ET.SubElement(pm, _k('name')).text = name
  style = ET.SubElement(pm, _k('Style'))
  ls = ET.SubElement(style, _k('LineStyle'))
  ET.SubElement(ls, _k('color')).text = _kml_color(color_hex)
  ps = ET.SubElement(style, _k('PolyStyle'))
  ET.SubElement(ps, _k('color')).text = _kml_color(color_hex, opacity)
  pg = ET.SubElement(pm, _k('Polygon'))
  lr = ET.SubElement(ET.SubElement(pg, _k('outerBoundaryIs')), _k('LinearRing'))
  r = list(ring)
  if r and r[0] != r[-1]:
    r.append(r[0])
  ET.SubElement(lr, _k('coordinates')).text = ' '.join(f'{lon:.7f},{lat:.7f},0' for lat, lon in r)
  return pm


def kml_photo_overlay(image_href: str, lat, lon, alt_m, heading_deg, tilt_deg, roll_deg, hfov_deg, vfov_deg,
                      near_m: float = 10.0, name: str = '') -> ET.Element:
  """PhotoOverlay placing an image at the camera pose (tilt 90 = horizontal view, altitudeMode relativeToGround)."""
  po = ET.Element(_k('PhotoOverlay'))
  ET.SubElement(po, _k('name')).text = name
  cam = ET.SubElement(po, _k('Camera'))
  for tag, val in (('longitude', f'{lon:.7f}'), ('latitude', f'{lat:.7f}'), ('altitude', f'{alt_m:.2f}'),
                   ('heading', f'{heading_deg:.2f}'), ('tilt', f'{tilt_deg:.2f}'), ('roll', f'{roll_deg:.2f}')):
    ET.SubElement(cam, _k(tag)).text = val
  ET.SubElement(cam, _k('altitudeMode')).text = 'relativeToGround'
  ET.SubElement(ET.SubElement(po, _k('Icon')), _k('href')).text = image_href
  vv = ET.SubElement(po, _k('ViewVolume'))
  for tag, val in (('leftFov', -hfov_deg / 2), ('rightFov', hfov_deg / 2), ('bottomFov', -vfov_deg / 2), ('topFov', vfov_deg / 2),
                   ('near', near_m)):
    ET.SubElement(vv, _k(tag)).text = f'{val:.3f}'
  ET.SubElement(ET.SubElement(po, _k('Point')), _k('coordinates')).text = f'{lon:.7f},{lat:.7f},{alt_m:.2f}'
  ET.SubElement(po, _k('shape')).text = 'rectangle'
  return po


def write_kml(path: str, document_children, name: str, identifiers=()) -> None:
  ET.register_namespace('', KML_NS)
  ET.register_namespace('gx', GX_NS)
  root = ET.Element(_k('kml'))
  doc = ET.SubElement(root, _k('Document'))
  ET.SubElement(doc, _k('name')).text = name
  for c in document_children:
    doc.append(c)
  data = ET.tostring(root, encoding='utf-8', xml_declaration=True)
  _atomic_write(path, data, identifiers)


def write_guarded(path: str, data: bytes, identifiers=()) -> None:
  """Public helper for other publishable formats (CSV, JPEG bytes, Markdown): guard then write atomically."""
  _atomic_write(path, data, identifiers)


def write_csv(path: str, header: list[str], rows, identifiers=()) -> None:
  """Write a CSV through the identifier guard."""
  import csv
  import io
  buf = io.StringIO()
  w = csv.writer(buf, lineterminator='\n')
  w.writerow(header)
  for r in rows:
    w.writerow(r)
  _atomic_write(path, buf.getvalue().encode('utf-8'), identifiers)
