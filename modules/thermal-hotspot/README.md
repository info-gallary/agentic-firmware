# thermal-hotspot

A thermal camera paired with hotspot analysis, as one MCP module.
The binder starts one instance per detected `thermal-camera` (`binds: thermal-camera`).

## Tools

| tool | returns |
|---|---|
| `capture_thermal(save=False)` | `radiometric`, `min`/`max`/`mean` (Celsius when radiometric), `hottest` pixel with `center_offset`; with `save`, a `.npy` of temperatures and a greyscale `.png` preview |
| `find_hotspots(threshold_c=50.0, min_area_px=4)` | regions at or above the threshold, hottest first (max 20): `centroid_px`, `center_offset`, `area_px`, `bbox_px`, `max_c`, `mean_c` |

Every reply carries `device_id` and `simulated`.

## Temperatures

* **Radiometric 16-bit cores** (FLIR Lepton 3.5 in TLinear mode via a
  PureThermal board, radiometric Boson+, Gazebo's thermal sensor): counts are
  Kelvin x 100, so `C = raw * 0.01 - 273.15`. Override with
  `ATLASFW_THERMAL_GAIN` (K per count) and `ATLASFW_THERMAL_OFFSET_C`, or the
  device's `details.kelvin_per_count` / `details.offset_c`.
* Converted values outside -80..1500 C are treated as a camera **not** in a
  radiometric mode: the frame is reported as relative intensity.
* **Non-radiometric cameras** (8-bit AGC video) report `radiometric: false`,
  and `find_hotspots` refuses with `code: not_radiometric`. A temperature
  threshold on relative intensity would be a fabricated number.

## Status

* **Simulation:** tested. The built-in simulator renders targets at their
  scenario temperatures over 20 C ambient. A `gz_topic` address reads
  Gazebo's thermal camera (L_INT16), which is not covered by unit tests.
* **Real hardware:** reads Y16 through OpenCV (`opencv_index` / `v4l2`) and
  recorded `.npy` / 16-bit image frames (`image_dir`). Check your camera's
  output mode. The Y16 path has not been validated on a physical Lepton in
  this release.
