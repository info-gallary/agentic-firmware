# hyperspectral

A hyperspectral imager paired with spectral analysis, as one MCP module.
The binder starts one instance per `hyperspectral-camera` (`binds: hyperspectral-camera`).

## Tools

| tool | returns |
|---|---|
| `capture_cube(save=False)` | lines, samples, bands, wavelength range, mean value; with `save`, the cube as ENVI under the run directory |
| `spectral_index(index="ndvi", threshold=None)` | mean/min/max/p10/p50/p90 of `ndvi`, `ndwi`, `ndre` or `nd:<a_nm>:<b_nm>`, the bands actually used, and with `threshold` the fraction above it |
| `classify_materials(min_fraction=0.01)` | Spectral Angle Mapper: fraction of the scene per library material, plus unclassified fraction, the library name, and whether it is synthetic |

Every reply carries `device_id` and `simulated`.

## Real imagers

Hyperspectral cameras use vendor SDKs (GenICam/GigE Vision, USB3 Vision,
proprietary), and none of them is portable. This module reads **ENVI cubes**
(`.hdr` + raw: bsq/bil/bip, data types 1/2/3/4/5/12/13/14/15, either byte
order, wavelengths in nm or µm, `reflectance scale factor`) from a directory.
Most imagers can export ENVI. Declare the device in the firmware config with
an `envi_dir` address:

```yaml
hardware:
  - id: hsi0
    label: Push-broom VNIR imager
    capabilities: [hyperspectral-camera]
    address: {envi_dir: /data/hsi}
```

It is `declared`, not detected: these imagers do not identify themselves
portably, and the inventory says so.

## Spectral library

The built-in library (`vegetation`, `dry_vegetation`, `soil`, `water`,
`plastic`, `painted_metal`, `char`, `fabric`, `fur`) is **synthetic**. Its
curves are shaped after real features (red edge, chlorophyll and water
absorption, a polymer C-H dip), but they are not measured spectra. Use it to
test the pipeline, never to identify real materials. For real work, set
`ATLASFW_SPECTRAL_LIBRARY` to a measured library (CSV
`wavelength_nm,<material>,...` or JSON `{"wavelengths", "materials"}`). It is
resampled to the sensor's bands. `ATLASFW_SAM_MAX_ANGLE_RAD` (default 0.10)
sets the match threshold.

## Status

* **Simulation:** tested (64x64, 100 bands, 400-1000 nm).
* **Real hardware:** ENVI directory input is tested with written cubes. No
  vendor driver is bundled.
