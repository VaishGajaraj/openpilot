# openpilot OSINT toolkit

Offline tools for verifying, geolocating and safely publishing **your own** openpilot drive
recordings (road video, GPS, sensors, logs), in the style of open-source investigations
(Bellingcat and others). They answer four questions about a drive and help you publish it safely:

| question | tool |
|---|---|
| Is this the complete, unedited recording, and has it changed since I copied it? | [`evidence.py`](#evidencepy) |
| When exactly was each moment and video frame recorded? | [`chrono.py`](#chronopy) |
| Where was it, and which way was the camera pointing? | [`geolocate.py`](#geolocatepy) |
| Does the GPS agree with sensors that don't depend on GPS? | [`consistency.py`](#consistencypy) |
| How do I publish it without exposing myself or others? | [`redact.py`](#redactpy) |

Typical uses: documenting road damage after a disaster, supporting a human-rights or
public-interest report with dashcam footage, or showing that a clip is complete and unedited
since you copied it. The road condition map in [`tools/road_passability`](../road_passability)
pairs with these tools.

Everything runs offline. Nothing is uploaded, and no map tiles or web APIs are used.

## Scope: what it will never do

No face recognition, licence-plate reading, identification or tracking of people or vehicles,
de-anonymisation of other devices, or anything meant for targeting. Outputs support human
judgment. They never declare footage "authentic" or "fake"; results are worded as
*consistent with*, *no indicators found* or *needs explanation*. Video and stills can show
bystanders and plates: review and blur them by hand before publishing.

## Setup

You need an openpilot checkout, Python 3.12 with `pycapnp==2.1.0`, `numpy` and `zstandard`,
and `ffmpeg`/`ffprobe` on `PATH` for the video features. Nothing has to be compiled.

```bash
git submodule update --init opendbc_repo msgq_repo
export PYTHONPATH=$PWD:$PWD/opendbc_repo:$PWD/msgq_repo
```

## Getting data off the device

Copy `/data/media/0/realdata` from the device (route folders named `<8 hex>--<10 chars>--<n>`),
or use files downloaded from comma connect. The tools accept the device layout, the connect
layout (`dongle|route--n`), nested folders and flat files.

**rlog or qlog?** rlogs have everything: `modelV2`, raw CAN, raw GNSS and the 100 Hz IMU.
qlogs are decimated, with 1 Hz GPS and no `modelV2`. Timing, consistency and road-condition
checks get weaker or are skipped on qlog-only data, and the tools say so in their output.

## Walkthrough

To try it without a device, download a real recording: one minute of a 2018 drive in San
Francisco from the public [comma2k19](https://github.com/commaai/comma2k19) dataset (MIT,
about 45 MB; the download is pinned by SHA-256):

```bash
python -c "from openpilot.tools.osint.common import realdata; realdata.comma2k19_route('drive')"
T=openpilot/tools/osint
```

The commands below were run on that recording. Expected results: `evidence.py inventory`
exits 1 (WARN) only because the route starts at segment 40; the time fit uses 579 u-blox fixes
(±0.20 s); and frame `40:600` is at 37.7257,-122.4721, with the camera heading 2° (north).

1. **Seal it as soon as it's copied**, then send the printed manifest digest to someone you
   trust (email, a public post). The digest they hold is what fixes the files in time.
   ```bash
   $T/evidence.py seal drive --case CASE-001 --operator "your name" --out case001
   $T/evidence.py verify case001          # anyone can re-check later
   ```
2. **Read the integrity report** (`evidence.py inventory drive`): missing segments,
   truncated logs, gaps in the video frame counters, clock jumps.
3. **Fit the time**: GNSS time becomes the reference, and the device clock is checked against it.
   ```bash
   $T/chrono.py fit drive -o timebase.json --frames frames.csv
   ```
4. **Check the GPS track** against wheel speed, visual odometry and the gyro:
   ```bash
   $T/consistency.py drive -o consistency.json --geojson flags.geojson
   ```
5. **Put it on the map** and compare with satellite imagery in Google Earth Pro or QGIS:
   ```bash
   $T/geolocate.py track drive -o track --format gpx,kml,geojson
   $T/geolocate.py frame drive --frame 40:600 -o frame_40_600     # camera position, heading and view cone
   ```
6. **Test the time against shadows** visible in the footage:
   ```bash
   $T/chrono.py sun drive --frame 40:600
   $T/chrono.py shadow-solve --lat 34 --lon -118 --date 2024-06-21 --shadow-az 45
   ```
7. **Make a publishable copy**, and keep the sealed original private:
   ```bash
   $T/redact.py logs drive public_copy --seed "$(openssl rand -hex 16)" --level public
   $T/redact.py geo track.geojson --out-dir public_maps --trim-m 500
   ```
   Store the seed privately. `redact.py verify-lineage` uses it to show that a published copy
   derives from the original.

## Tool reference

Every tool has `--help`. Exit codes are listed at the top of each module.

### evidence.py

`inventory` is a read-only report. `seal` hashes every file into a deterministic
`MANIFEST.json`, writes `INTEGRITY_REPORT.json` and starts a hash-chained custody ledger.
`verify` recomputes the hashes and the chain, and `log` adds custody entries. The checks
include segment gaps, truncated or empty logs, start and end markers, segment durations,
event ordering, and video frame continuity against the encoder index. A clean result means
the files are unchanged since sealing and structurally consistent with one unedited
recording. It does not prove the recording was genuine before sealing.

### chrono.py

`fit` maps device time to UTC (a robust fit to GNSS time, with breaks for suspends and splices)
and states its uncertainty: about ±0.2 s with the u-blox receiver, about ±1 s with Qualcomm.
`when` gives the UTC of a frame, a bookmark or a log time. `sun` gives sun position, shadow
direction and where the sun falls in the frame. `shadow-solve` turns a measured shadow
direction into time windows. `exposure` checks camera brightness against day and night.

### geolocate.py

`track` writes time-stamped GPX, KML (with a Google Earth time slider) and GeoJSON, with
privacy trimming and exclusion zones. `bookmarks` gives one point and still per bookmark
press. `frame` writes a KML PhotoOverlay with the camera's position, heading and field of
view for one frame. `triangulate` locates a landmark from pixel columns picked by hand in
several frames, with an honest error ellipse: bearing errors, a calibration bias shared by
all picks, and GNSS error.

### consistency.py

Compares GNSS speed, distance and heading with wheel speed (`carState`), visual odometry
(`cameraOdometry`) and the gyro, and checks receiver health (signal strength, jamming
indicators, time steps). Flags point to jamming, spoofing, spliced logs, or log and video
from different drives. Agreement is reported as "no indicators found".

### redact.py

`logs` rewrites a route without device, owner and vehicle identifiers, cabin camera, audio
and raw GNSS. It removes GPS near the start, the end, the last parked position and your
exclusion zones, by deletion rather than random fuzzing, which averaging defeats. `geo`
applies the same rules to maps and tables made by the other tools. Every output is re-read
and scanned for identifiers and protected coordinates before success is reported. Video
frames inside removed zones are listed but not cut.

## Reading results honestly

PASS / WARN / FAIL mean *consistent with* / *worth a look* / *needs explanation*, never
proof. Common innocent causes of flags are camera frame drops, tunnels, power-loss
truncation, a clock set after boot, and wheel-speed bias. Every JSON output records the
thresholds used, so cite them. A forger who regenerates a fully consistent log passes the
structural checks, and a careful GNSS spoofer can pass the consistency checks.

## Data facts investigators need

- `logMonoTime` comes from `CLOCK_BOOTTIME` for C++ publishers (camera, EncodeIdx, CAN) and
  `CLOCK_MONOTONIC` for Python ones (GPS, clocks). They differ only after a suspend, which
  appears as a `TIMEBASE_BREAK`.
- Raw `.hevc` files have no timestamps. Frame times come from the encoder index
  (`EncodeIdx.segmentId` and `timestampSof`), never from `frame // 1200`.
- Qualcomm GPS (`gpsLocation`) leaves `horizontalAccuracy` at 0, meaning unknown, not perfect.
  It stores a VDOP in `verticalAccuracy` and uses a hard-coded 18 s leap-second offset.
- The device wall clock is controlled by its owner. GNSS time is the reference.
- Narrow road camera field of view is about 40° (AR0231/OX03C10) or 61° (OS04C10). The wide
  camera is a fisheye that openpilot models as a pinhole, so bearings from it are approximate.
- Device frame: x forward, y right, z down, so a right turn is a positive gyro z rate.
  `carState.yawRate` uses the vehicle convention (positive = left).

## Privacy checklist before publishing

- Run `redact.py`. Raw logs contain the dongle id, hardware serial, GitHub username and SSH
  keys, `LastGPSPosition`, the VIN, Wi-Fi and cell network info, the cabin camera and audio.
- Add `--exclude` zones for homes, offices, shelters and other sensitive places, including in
  the middle of a route. Trimming only hides the endpoints.
- Use a new long random seed for each release. Reusing one links releases together.
- Don't load tracks of sensitive areas into online map tools.

## Shared library (`common/`)

| module | purpose |
|---|---|
| `segments` | Finds segments offline in device, connect, nested and flat-file layouts, and reports missing segments and `.lock` files. |
| `logio` | Strict log reader: detects zstd, bz2 or raw by content, and reports truncated or corrupt files instead of hiding them. Extracts GPS, clocks, EncodeIdx, camera exposure, calibration, carState, visual odometry, IMU, GNSS health and bookmarks into plain dataclasses. |
| `gnss` | Normalises u-blox and Qualcomm GPS, filters fixes, interpolates, and gets course from track geometry. |
| `timebase` | Robust (Theil-Sen) fit of device time to GNSS UTC with stated uncertainty, break detection and comparison with the device clock. |
| `frames` | Frame index to time from EncodeIdx, HEVC/TS indexing, and still extraction without metadata. |
| `camera` | Intrinsics per device and sensor, field of view, pixel to bearing, and camera azimuth from course and calibration. |
| `solar` | NOAA sun position, shadow direction and length, and shadow azimuth to time windows. |
| `geo` | Haversine, bearings, local ENU, uncertainty ellipses and weighted bearing triangulation. |
| `evidence` | SHA-256, canonical JSON, salted identifier hashes, and the append-only hash-chained custody ledger. |
| `report` | Uniform PASS/WARN/FAIL/SKIP/INFO checks with thresholds and caveats; JSON, Markdown and console output. |
| `export` | GeoJSON, GPX 1.1, KML (gx:Track, PhotoOverlay) and CSV writers that refuse to write device identifiers. |
| `privacy` | The single list of sensitive params, commands, kernel args and services. |
| `realdata` | Pinned, hash-checked public recordings (comma2k19, comma CI drives, model replay) and helpers that edit copies of them the way a forger would, for tests. |

## Tests

```bash
pytest openpilot/tools/osint/tests openpilot/tools/road_passability
```

Tests use **only real recordings**: comma2k19 (2018, legacy log format) and two 2021
San Diego drives and a model replay from commaai/ci-artifacts. Each file is pinned by commit
and SHA-256 and cached in `$OSINT_REALDATA_DIR` (default `~/.cache/openpilot/osint_realdata`).
Tamper tests edit copies of those recordings. Without network access the tests are skipped;
set `OSINT_REQUIRE_REALDATA=1` to make that a failure instead. Video tests need `ffmpeg` and
`ffprobe`.

Running on real data found and fixed bugs that synthetic tests had hidden: 2018 u-blox fixes
never set `hasFix` and were all discarded, and genuine 2018 logs raised false tampering FAILs
(duplicated EncodeIdx entries, no init sentinel). Thresholds are still calibrated on only a
few drives.

## Roadmap

- Road roughness map from the IMU, merged with `road_passability`.
- Merging road status from several vehicles, compared against a baseline drive.
- Cutting video frames inside redaction zones (currently only listed).
- Matching social-media clips to drives by perceptual hash.
- Signing manifests on the device with its own key.
