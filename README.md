# PRISM

**Pivox Reflector Identification and Spatial Mapping**  
**Created by:** Cameron Wagner  
**Contact:** [cameron.j.wagner@erdc.dren.mil](mailto:cameron.j.wagner@erdc.dren.mil)

PRISM is a Python command-line workflow that georegisters Pivox terrestrial lidar point clouds using surveyed retroreflective targets. It detects reflector clusters, matches their centroids to surveyed coordinates, and fits a rigid rotation and translation with scale fixed at 1.0. Each successful run writes five products to `result/`, including a georeferenced LAZ with reflector labels and a matrix that can be applied directly to native sensor-frame coordinates.

The entry point for this version is [`src/20261221_run.py`](src/20261221_run.py). Keep the dated filename and run commands from the repository root.

## 1. Set up Python

Use a Python version supported by the dependencies in your environment. From the PRISM project root in PowerShell:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Use the existing `requirements.txt`, or create one with these packages if it is missing:

```text
numpy
laspy
pandas
scikit-learn
lazrs
matplotlib
pyproj
```

```powershell
python -m pip install -r requirements.txt
```

`lazrs` is the LAZ compression backend used in this setup. PRISM does not import SciPy directly; pip installs it if required by scikit-learn.

If PowerShell blocks activation, you can use the environment without changing the execution policy:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.20261221_run config.json
```

In Visual Studio Code, use **Python: Select Interpreter** to select `.venv\Scripts\python.exe`.

## 2. Prepare the survey file

The first line must identify the coordinate reference system (CRS) for georeferenced export. Use `EPSG:<code>`, replacing `<code>` with the verified code for the surveyed coordinates. Follow it with one headerless row per reflector: **ID, easting, northing, height**. Use commas, tabs, or whitespace as delimiters. For comma-delimited rows, do not add spaces around commas. Use unique IDs without spaces.

Example with illustrative coordinates (`reflectors.csv`):

```text
EPSG:26910
ref-1,500004.250,5000001.810,111.018
ref-2,500011.440,5000004.350,111.587
ref-3,500003.730,5000012.680,112.175
ref-4,500015.320,5000016.420,110.965
```

Use a projected CRS with easting and northing in meters, and provide survey heights in meters with a known vertical reference. The fit assumes compatible units and does not convert units or vertical datums. Document the physical point surveyed and any antenna, rod, or mounting offsets. PRISM uses the **arithmetic mean of the accepted lidar returns** for each centroid; it does not correct the visible returns to the geometric center of a cylindrical target.

The number of survey rows, the number of accepted detection clusters, and `num_targets` must agree **before** any controls are excluded. Plan for at least three noncollinear controls; four or more allow a leave-one-out check. The script checks the count, not whether the geometry is well conditioned.

## 3. Configure and run

Save a JSON file such as `config.json`. Replace the example paths with your own. Relative input paths are resolved from the directory where you launch PRISM, not from the JSON file’s directory.

```json
{
  "laz_file": "test_point_clouds/scan.laz",
  "ref_csv": "reflectors.csv",
  "num_targets": 4,
  "match_mode": "hybrid",
  "print_candidate_diagnostics": true,
  "detection": {
    "intensity_percentile": 99.999,
    "max_range_m": 60.0
  }
}
```

| Key | Required | Meaning |
| --- | --- | --- |
| `laz_file` | Yes | Input LAS or LAZ point cloud in the native sensor frame. |
| `ref_csv` | Yes | Surveyed reflector-coordinate file. |
| `num_targets` | Yes | Exact number of accepted clusters required before matching; not the final number of retained controls. |
| `match_mode` | No | `auto` (default), `hybrid`, or `manual`. |
| `print_candidate_diagnostics` | No | `false` by default. Set to `true` to see acceptance or rejection reasons, point count, range, extent, mean intensity, and ground estimates when available. |
| `detection` | No | Object containing overrides for the defaults below. Omit it to use all defaults. |

Run from the project root:

```powershell
python -m json.tool .\config.json
python -m src.20261221_run config.json
```

The first command checks JSON syntax. The second runs `src/20261221_run.py`. To run the script directly from the repository root in PowerShell, use:

```powershell
python .\src\20261221_run.py config.json
```

## 4. Reflector detection

PRISM reorients the cloud before detection, retains returns at or above the configured scan-wide intensity percentile (including ties), and applies a horizontal search gate. It groups the remaining three-dimensional points with Density-Based Spatial Clustering of Applications with Noise (DBSCAN). It discards noise points and screens clusters by point count, extent, and optionally ground clearance. It does **not** rank clusters, select a top-N subset, or fall back to less restrictive screening. If the accepted count does not equal `num_targets`, the run stops before matching.

### Detection defaults

Set overrides inside `detection` in the JSON file. These settings are starting points, not validated limits for every scan.

| Key | Default | Meaning |
| --- | ---: | --- |
| `intensity_percentile` | 99.999 | Percentile of all input return intensities. Not a percentage of the maximum intensity value. |
| `max_range_m` | 60.0 | Maximum horizontal distance from the scanner origin in the locally reoriented XY plane. This is a search limit, not a guaranteed detection range. |
| `dbscan_eps_m` | 0.15 | DBSCAN neighborhood radius. |
| `dbscan_min_samples` | 3 | Points needed in the neighborhood of a core point, including the point itself. This is not the accepted cluster size. |
| `min_cluster_points` | 50 | Minimum points per accepted cluster. |
| `max_cluster_points` | `null` | No upper point-count limit by default. If set, use a value at least as large as `min_cluster_points`. |
| `min_xy_extent_m` / `max_xy_extent_m` | 0.01 / 0.30 | Allowed horizontal extent, measured as the larger of the X and Y spans. |
| `min_z_extent_m` / `max_z_extent_m` | 0.01 / 0.40 | Allowed Z span. |
| `use_ground_clearance_filter` | `false` | Enable only when the local frame is suitably Z-up and nearby returns represent the ground. |
| `ground_search_radius_m` | 0.50 | Horizontal search radius around a candidate centroid when ground screening is enabled. |
| `ground_percentile` | 20 | Percentile of nearby unfiltered Z values used to estimate local ground. At least 10 nearby points are required; otherwise the candidate is rejected when ground screening is on. |
| `min_height_above_ground_m` / `max_height_above_ground_m` | 0.0 / 3.0 | Allowed centroid height above the estimated ground when ground screening is on. |

When ground screening is off, `N/A` is expected for ground diagnostics. This version does not use intensity-purity or radial-coherence filters. The old `verbose` setting is not read.

## 5. Match and review controls

The script first tests every one-to-one assignment and selects the one with the lowest three-dimensional root-mean-square error (RMSE). For example, six reflectors yield 720 assignments. The script stops if the preliminary fit exceeds **0.50 m** in either overall 3D RMSE or any individual 3D residual. This check runs **before** the prompts in all modes; `manual` does not bypass a failed preliminary fit.

| Mode | What happens after the preliminary fit passes |
| --- | --- |
| `auto` | Uses the automatic assignment without prompting. |
| `hybrid` | Asks you to accept or reject the assignment. After acceptance, you may enter comma-separated detected reflector numbers to exclude from the fit. Leave the exclusion prompt blank to start with all candidates. |
| `manual` | Asks you to assign each detection to a unique, **1-based survey data-row number**, not to a reflector ID. Do not count the EPSG line as a data row. |

Use `hybrid` when reviewing a new site. Confirm physical target identities against field notes, survey IDs, and optical or point-cloud views. At the exclusion prompt, use the **1-based detected reflector numbers** printed in the assignment list, not the DBSCAN labels printed in candidate diagnostics. Record the reason for any exclusion.

PRISM fits a unit-scale Umeyama transform and iteratively screens the remaining controls using a **strictly below 0.50 m** 3D residual threshold. Screening stops when the inlier set stops changing or after five iterations, then the script refits the retained controls. The run stops if fewer than three controls meet the screening threshold. The registration thresholds are set in the code, not in `config.json`.

## 6. Outputs and coordinate frames

A successful run writes these five files to `result/` under the current working directory. Each name starts with the input filename stem. Preserve earlier outputs before rerunning if you need to compare runs with the same stem.

| Filename pattern | Contents |
| --- | --- |
| `*_classified_enu.laz` | Full cloud in the locally reoriented sensor frame, with intensity and PRISM reflector labels. Despite the filename, this is not an Earth-referenced east, north, up (ENU) cloud. |
| `*_georegistered.laz` | Full cloud transformed into the survey coordinate frame. The writer copies other source point dimensions, replaces the source classification with PRISM reflector labels, and checks the EPSG identifier on header readback. |
| `*_control_residuals.png` | Plan view of surveyed and fitted reflector positions, horizontal residual vectors, the estimated scanner origin, and scanner-to-control ranges. |
| `*_control_error_report.csv` | One row per retained control: detection number, survey ID, fitted and surveyed coordinates, signed coordinate differences, and horizontal and 3D error magnitudes. |
| `*_sensor_to_epsg.transform.txt` | Final 4 × 4 homogeneous matrix mapping **native sensor-frame XYZ directly to survey-frame XYZ**. The numeric file does not embed an EPSG identifier. |

Both LAZ files use classification **0** for background and **1** for points in accepted reflector clusters, including clusters later excluded from the fit. Class 1 is not a marker for centroid points or a list of final controls. Use the control-error CSV to identify the controls actually used.

PRISM multiplies native coordinates by `(1, −1, −1)` before detection and fitting. This is a fixed rotation about the sensor X axis, not an Earth-referenced orientation. The text matrix combines that adjustment with the fitted transform. **Apply the exported matrix directly to native sensor coordinates; do not flip Y and Z again.** For a column vector `p = [x, y, z, 1]ᵀ`, the result is `T @ p`. Keep the survey CRS and height reference with the matrix.

PRISM changes XYZ with the fitted matrix; `pyproj` supplies the CRS definition for LAZ metadata. Reading back the expected EPSG confirms the stored identifier, not that the CRS matches the survey, that a vertical datum was established, or that every viewer will interpret the tag the same way.

## 7. Interpret the quality checks

- The printed horizontal, vertical, and 3D RMSE values describe agreement **at the retained controls used to fit the transform**. A low RMSE does not prove that target identities are correct or that the entire cloud is accurate.
- With four or more retained controls, the script prints leave-one-out errors using the established correspondences. This tests sensitivity to the retained controls; it does not provide independently surveyed checkpoint accuracy. With three controls, the check is skipped.
- To assess positional accuracy, use independent checkpoints that did not influence detection review, control selection, or the fit. Do not present the residual of an excluded control as independent evidence if it influenced those decisions.

## 8. Troubleshoot a run

| Symptom | What to check |
| --- | --- |
| JSON parse error | Run `python -m json.tool .\config.json`. Check missing commas, trailing commas, and unescaped Windows backslashes. Forward slashes are convenient in JSON paths. |
| Missing module or LAZ backend | Confirm that the command uses the virtual environment. Run `python -m pip install -r requirements.txt`; check that `lazrs` is installed for compressed LAZ input and output. |
| Wrong number of accepted clusters | Set `print_candidate_diagnostics` to `true`. Check that `num_targets` matches the survey rows. Review the rejection reasons and inspect the scan for missed targets, merged clusters or bright non-target objects. Adjust `detection` settings one at a time; do not change the target count just to force a run. |
| Ground filter rejects plausible targets | Verify that local Z is up and that points under the targets represent ground. Leave the filter disabled if the ground estimate is unreliable. |
| High registration residuals | Verify physical target identities, survey CRS and units, height or mounting offsets, mixed returns, and the spatial spread of the controls. Do not raise the residual thresholds just to obtain an export. |
| CRS missing or unexpected in a viewer | Open the `*_georegistered.laz`, not the local classified file. Check the terminal’s `Verified output CRS` and Z bounds against the survey and expected elevations. Verify the survey definition independently before retagging or reprojecting. |

When finished, run `deactivate` if you activated the virtual environment.
