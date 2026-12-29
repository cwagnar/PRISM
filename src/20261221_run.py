import numpy as np
import laspy
import argparse
from pathlib import Path
from sklearn.cluster import DBSCAN
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import CRS
import json
from itertools import permutations
from sklearn.neighbors import KDTree

# =========================================================
# IO
# =========================================================
def load_laz(file_path):
    las = laspy.read(file_path)
    points = np.vstack((las.x, las.y, las.z)).T
    intensity = las.intensity.astype(np.float32)
    return las, points, intensity

def load_ground_truth(csv_path):
    """
    CSV format:

    First line:
        EPSG:26910

    Remaining rows:
        id,easting,northing,height
    """

    # -------------------------------------------------
    # READ FIRST LINE (EPSG)
    # -------------------------------------------------
    with open(csv_path, "r") as f:
        first_line = f.readline().strip()

    epsg = None

    if first_line.lower().startswith("epsg"):

        # Example accepted formats:
        # EPSG:32618
        # EPSG:32618,,,
        # EPSG=32618
        # epsg 32618

        import re

        match = re.search(r"(\d+)", first_line)

        if match:
            epsg = int(match.group(1))
            print(f"Detected EPSG: {epsg}")
            skiprows = 1
        else:
            raise ValueError(f"Could not parse EPSG from line: {first_line}")

    else:
        skiprows = 0

    # -------------------------------------------------
    # LOAD COORDINATES
    # -------------------------------------------------
    df = pd.read_csv(
        csv_path,
        header=None,
        skiprows=skiprows,
        sep=r"\s+|\t+|,",
        engine="python"
    )

    print("CSV Columns:", df.columns.tolist())

    # -------------------------------------------------
    # Positional No-header CSV
    # -------------------------------------------------
    if all(isinstance(c, (int, np.integer)) for c in df.columns):

        print(
            "Detected numeric/no-header CSV → "
            "using ID column 0 and coordinate columns 1,2,3"
        )

        reflector_ids = df.iloc[:, 0].astype(str).to_numpy()

        coords = df.iloc[:, 1:4].values.astype(float)

        return reflector_ids, coords, epsg

    raise ValueError("Could not parse coordinate CSV")

# =========================================================
# CLUSTERING
# =========================================================
def cluster_points(points, eps=0.25, min_samples=3):
    return DBSCAN(
        eps=eps,
        min_samples=min_samples,
        n_jobs=-1
    ).fit(points).labels_

# =========================================================
# BASIC FILTERS
# =========================================================

def leave_one_out_validation(src, dst):
    """
    Uses all but one matched reflector to estimate a transform,
    then evaluates error at the withheld reflector.
    """

    if len(src) < 4:
        raise ValueError(
            "At least four reflectors are required."
        )

    print("\n====================================")
    print("LEAVE-ONE-OUT VALIDATION")
    print("====================================")

    for held_out in range(len(src)):

        keep = np.ones(len(src), dtype=bool)
        keep[held_out] = False

        T = compute_umeyama(
            src[keep],
            dst[keep],
            with_scale=False
        )

        predicted = apply_transform(
            src[held_out:held_out + 1],
            T
        )[0]

        residual = predicted - dst[held_out]

        horizontal_error = np.linalg.norm(
            residual[:2]
        )

        vertical_error = abs(residual[2])

        error_3d = np.linalg.norm(residual)

        print(
            f"Withheld reflector {held_out + 1}: "
            f"H = {horizontal_error:.3f} m, "
            f"V = {vertical_error:.3f} m, "
            f"3D = {error_3d:.3f} m"
        )

def intensity_filter(points, intensity, percentile=99.999):
    threshold = np.percentile(intensity, percentile)
    mask = intensity >= threshold

    print(
        f"Intensity gate: {percentile:.3f} percentile "
        f"= {threshold:.1f}; retained "
        f"{np.count_nonzero(mask):,} / {len(points):,} points"
    )

    return points[mask], intensity[mask], mask

def compute_centroid(cluster):
    return np.mean(cluster, axis=0)


def save_reflector_configuration_table(
    survey_ids,
    ground_truth,
    T,
    path
):
    """
    Creates a reflector-configuration table relative to
    the transformed Pivox scanner origin.
    """

    # Scanner origin in transformed coordinates.
    scanner_utm = apply_transform(
        np.array([[0.0, 0.0, 0.0]]),
        T
    )[0]

    delta = ground_truth - scanner_utm

    horizontal_range = np.linalg.norm(
        delta[:, :2],
        axis=1
    )

    # Azimuth measured clockwise from north.
    azimuth_deg = (
        np.degrees(
            np.arctan2(
                delta[:, 0],
                delta[:, 1]
            )
        ) + 360.0
    ) % 360.0

    rows = []

    for i, reflector_id in enumerate(survey_ids):

        rows.append({
            "reflector_id": reflector_id,
            "easting_m": ground_truth[i, 0],
            "northing_m": ground_truth[i, 1],
            "height_m": ground_truth[i, 2],
            "horizontal_range_m": horizontal_range[i],
            "azimuth_deg": azimuth_deg[i],
            "relative_elevation_m": delta[i, 2]
        })

    pd.DataFrame(rows).to_csv(
        path,
        index=False
    )

    print(
        "Saved reflector configuration table:",
        path
    )

def estimate_local_ground_z(
    points_enu,
    ground_tree,
    xy,
    search_radius_m=0.50,
    min_ground_points=10,
    ground_percentile=10
):
    """
    Estimates local ground elevation beneath a candidate using nearby
    unfiltered point-cloud returns.

    Assumes points_enu uses a Z-up convention.
    """

    local_idx = ground_tree.query_radius(
        np.asarray(xy).reshape(1, 2),
        r=search_radius_m
    )[0]

    if len(local_idx) < min_ground_points:
        return None

    local_z = points_enu[local_idx, 2]

    return np.percentile(
        local_z,
        ground_percentile
    )

# =========================================================
# DETECTION
# =========================================================
def detect_reflectors(
    points,
    intensity,
    expected_targets,
    settings,
    print_candidate_diagnostics=False
):
    """
    Detect compact elevated reflector candidates.

    Assumptions:
      - points are in a local Z-up orientation frame.
      - reflector footprint is approximately 10 cm diameter.
      - reflector is elevated above local terrain.
    """

    intensity_percentile = settings.get(
        "intensity_percentile",
        99.999
    )

    dbscan_eps_m = settings.get(
        "dbscan_eps_m",
        0.15
    )

    dbscan_min_samples = settings.get(
        "dbscan_min_samples",
        3
    )

    min_cluster_points = settings.get(
        "min_cluster_points",
        50
    )

    max_cluster_points = settings.get(
        "max_cluster_points",
        None
    )

    min_xy_extent_m = settings.get(
        "min_xy_extent_m",
        0.01
    )

    max_xy_extent_m = settings.get(
        "max_xy_extent_m",
        0.30
    )

    min_z_extent_m = settings.get(
        "min_z_extent_m",
        0.01
    )

    max_z_extent_m = settings.get(
        "max_z_extent_m",
        0.40
    )

    max_range_m = settings.get(
        "max_range_m",
        60.0
    )

    use_ground_clearance_filter = settings.get(
        "use_ground_clearance_filter",
        False
    )

    ground_search_radius_m = settings.get("ground_search_radius_m", 0.50)
    ground_percentile = settings.get("ground_percentile", 20)
    min_height_above_ground_m = settings.get("min_height_above_ground_m", 0.0)
    max_height_above_ground_m = settings.get("max_height_above_ground_m", 3.0)

    # -------------------------------------------------
    # PREPARE OPTIONAL GROUND SEARCH
    # -------------------------------------------------

    if use_ground_clearance_filter:
        ground_tree = KDTree(points[:, :2])
    else:
        ground_tree = None

    # -------------------------------------------------
    # HIGH-INTENSITY CANDIDATE POINTS
    # -------------------------------------------------

    pts, inten, intensity_mask = intensity_filter(
        points,
        intensity,
        percentile=intensity_percentile
    )

    filtered_global_idx = np.flatnonzero(
        intensity_mask
    )

    ranges = np.linalg.norm(
        pts[:, :2],
        axis=1
    )

    range_mask = ranges <= max_range_m

    pts = pts[range_mask]
    inten = inten[range_mask]
    filtered_global_idx = filtered_global_idx[
        range_mask
    ]

    if len(pts) == 0:
        raise RuntimeError(
            "No high-intensity points remain after range filtering."
        )

    labels = cluster_points(
        pts,
        eps=dbscan_eps_m,
        min_samples=dbscan_min_samples
    )

    n_clusters = len(set(labels)) - int(-1 in labels)

    print(
        f"Non-noise clusters found: {n_clusters}"
    )

    accepted = []

    # -------------------------------------------------
    # EVALUATE CLUSTERS
    # -------------------------------------------------

    for label in sorted(set(labels)):

        if label == -1:
            continue

        idx = np.where(labels == label)[0]

        cluster = pts[idx]
        cluster_int = inten[idx]

        centroid = compute_centroid(cluster)

        x_span = (
            cluster[:, 0].max() -
            cluster[:, 0].min()
        )

        y_span = (
            cluster[:, 1].max() -
            cluster[:, 1].min()
        )

        z_span = (
            cluster[:, 2].max() -
            cluster[:, 2].min()
        )

        xy_extent = max(
            x_span,
            y_span
        )

        local_ground_z = None

        if use_ground_clearance_filter:
            local_ground_z = estimate_local_ground_z(
                points,
                ground_tree,
                centroid[:2],
                search_radius_m=ground_search_radius_m,
                ground_percentile=ground_percentile
            )

        reject_reasons = []

        if len(cluster) < min_cluster_points:
            reject_reasons.append(
                "too few points"
            )

        if (
            max_cluster_points is not None and
            len(cluster) > max_cluster_points
        ):
            reject_reasons.append(
                "too many points"
            )

        if xy_extent < min_xy_extent_m:
            reject_reasons.append(
                "XY footprint too small"
            )

        if xy_extent > max_xy_extent_m:
            reject_reasons.append(
                "XY footprint too large"
            )

        if z_span < min_z_extent_m:
            reject_reasons.append(
                "Z footprint too small"
            )

        if z_span > max_z_extent_m:
            reject_reasons.append(
                "Z extent too large"
            )

        clearance_m = None

        if local_ground_z is not None:
            clearance_m = (
                centroid[2] -
                local_ground_z
            )

        # Local-ground clearance is printed for diagnostic review,
        # but is not used as an acceptance criterion in this scan.
        if use_ground_clearance_filter:

            if local_ground_z is None:
                reject_reasons.append(
                    "insufficient nearby ground points"
                )

            else:
                if clearance_m < min_height_above_ground_m:
                    reject_reasons.append(
                        "not sufficiently above ground"
                    )

                if clearance_m > max_height_above_ground_m:
                    reject_reasons.append(
                        "too high above local ground"
                    )
        if print_candidate_diagnostics:

            status = (
                "REJECTED: " +
                ", ".join(reject_reasons)
                if reject_reasons
                else "ACCEPTED"
            )

            print(
                f"\nCandidate cluster {label} — {status}"
                f"\n  Points: {len(cluster)}"
                f"\n  Range: "
                f"{np.linalg.norm(centroid[:2]):.2f} m"
                f"\n  XY extent: {xy_extent:.3f} m"
                f"\n  Z extent: {z_span:.3f} m"
                f"\n  Mean intensity: "
                f"{np.mean(cluster_int):.1f}"
                f"\n  Local ground Z: "
                f"{local_ground_z if local_ground_z is not None else 'N/A'}"
                f"\n  Height above ground: "
                f"{clearance_m if clearance_m is not None else 'N/A'}"
            )

        if reject_reasons:
            continue

        accepted.append({
            "label": label,
            "idx": idx,
            "cluster": cluster,
            "cluster_int": cluster_int,
            "centroid": centroid,
            "xy_extent_m": xy_extent,
            "z_extent_m": z_span,
            "height_above_ground_m": clearance_m
        })

    # -------------------------------------------------
    # REQUIRE EXACTLY THE EXPECTED NUMBER OF TARGETS
    # -------------------------------------------------

    print(
        f"\nAccepted compact elevated candidates: "
        f"{len(accepted)}"
    )

    for candidate in accepted:
        clearance = candidate["height_above_ground_m"]
        height_text = "N/A" if clearance is None else f"{clearance:.3f} m"

        print(
            f"  Cluster {candidate['label']}: "
            f"range = {np.linalg.norm(candidate['centroid'][:2]):.2f} m, "
            f"XY = {candidate['xy_extent_m']:.3f} m, "
            f"Z = {candidate['z_extent_m']:.3f} m, "
            f"height above ground = {height_text}"
        )

    if len(accepted) != expected_targets:
        raise RuntimeError(
            f"Expected exactly {expected_targets} compact elevated "
            f"reflector candidates, but found {len(accepted)}."
        )

    # -------------------------------------------------
    # BUILD OUTPUTS
    # -------------------------------------------------

    centroids = np.array([
        candidate["centroid"]
        for candidate in accepted
    ])

    selected_idx = [
        candidate["idx"]
        for candidate in accepted
    ]

    classification = np.zeros(
        len(points),
        dtype=np.uint8
    )

    for candidate in accepted:

        global_idx = filtered_global_idx[
            candidate["idx"]
        ]

        classification[global_idx] = 1

    return (
        centroids,
        intensity_mask,
        selected_idx,
        classification
    )

# =========================================================
# UMeyama TRANSFORM
# =========================================================
def compute_umeyama(src, dst, with_scale=False):

    src = np.asarray(src)
    dst = np.asarray(dst)

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)

    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = src_c.T @ dst_c / len(src)

    U, S, Vt = np.linalg.svd(cov)

    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    if with_scale:
        var = np.var(src_c, axis=0).sum()
        scale = np.sum(S) / var
    else:
        scale = 1.0

    t = mu_dst - scale * (R @ mu_src)

    T = np.eye(4)
    T[:3, :3] = scale * R
    T[:3, 3] = t

    return T


def find_best_geometry_match(detected, reference):
    """
    Find the correspondence between detected reflector centroids
    and surveyed reflector coordinates.

    Every possible correspondence is tested. For each possible
    assignment, a rigid 3-D transformation is calculated and the
    resulting registration RMSE is used to determine the best match.

    This is appropriate for small numbers of reflectors.

    For 6 reflectors:
        6! = 720 possible assignments

    Returns
    -------
    best_T
        Best 4x4 rigid transformation.

    best_perm
        Array giving the ground-truth index corresponding to each
        detected reflector.

    best_residuals
        3-D residual for each detected reflector.

    best_rmse
        Overall registration RMSE.
    """

    detected = np.asarray(detected, dtype=float)
    reference = np.asarray(reference, dtype=float)

    # ---------------------------------------------------------
    # BASIC CHECKS
    # ---------------------------------------------------------

    if len(detected) != len(reference):
        raise ValueError(
            "Detected and reference point counts must match."
        )

    n = len(detected)

    if n < 3:
        raise ValueError(
            "At least 3 reflectors are required."
        )

    print("\nTesting possible reflector correspondences...")
    print(f"Number of reflectors: {n}")

    # Python's math.factorial() is used here.
    import math

    print(
        f"Possible assignments: {math.factorial(n)}"
    )

    # ---------------------------------------------------------
    # SEARCH ALL POSSIBLE ASSIGNMENTS
    # ---------------------------------------------------------

    best_rmse = np.inf
    best_perm = None
    best_T = None
    best_residuals = None

    for perm in permutations(range(n)):

        # Convert tuple to numpy array
        perm = np.array(perm)

        # Rearrange surveyed points according to this
        # possible correspondence.
        candidate_reference = reference[perm]

        # Calculate rigid transformation
        T = compute_umeyama(
            detected,
            candidate_reference,
            with_scale=False
        )

        # Transform detected centroids
        predicted = apply_transform(
            detected,
            T
        )

        # Calculate 3-D residual for every reflector
        residuals = np.linalg.norm(
            predicted - candidate_reference,
            axis=1
        )

        # Overall RMSE
        rmse = np.sqrt(
            np.mean(residuals ** 2)
        )

        # Keep the best assignment
        if rmse < best_rmse:

            best_rmse = rmse
            best_perm = perm.copy()
            best_T = T.copy()
            best_residuals = residuals.copy()

    

    # ---------------------------------------------------------
    # PRINT RESULT
    # ---------------------------------------------------------

    print("\n====================================")
    print("GEOMETRY-BASED REFLECTOR MATCHING")
    print("====================================")

    print(
        f"Best registration RMSE: "
        f"{best_rmse:.4f} m"
    )

    print("\nAssignments:")

    for detected_idx, gt_idx in enumerate(best_perm):

        print(
            f"Detected {detected_idx + 1} "
            f"-> Ground Truth {gt_idx + 1} "
            f"| residual = "
            f"{best_residuals[detected_idx]:.4f} m"
        )

    print("\nResidual summary:")

    for detected_idx, gt_idx in enumerate(best_perm):

        print(
            f"  Detected {detected_idx + 1} "
            f"-> Ground Truth {gt_idx + 1}: "
            f"{best_residuals[detected_idx]:.3f} m"
        )

    print(
        f"\nBest overall RMSE: "
        f"{best_rmse:.3f} m"
    )

    return (
        best_T,
        best_perm,
        best_residuals,
        best_rmse
    )

def umeyama_outlier_rejection(
    detected,
    reference,
    threshold=2.0,
    max_iterations=5
):
    """
    Iterative Umeyama registration with residual-based outlier removal.
    """

    inliers = np.ones(len(detected), dtype=bool)

    for iteration in range(max_iterations):

        # Compute transform using current inliers
        T = compute_umeyama(
            detected[inliers],
            reference[inliers]
        )

        # Apply transform to all detected points
        predicted = apply_transform(
            detected,
            T
        )

        # Calculate residuals
        residuals = np.linalg.norm(
            predicted - reference,
            axis=1
        )

        print(f"\nOutlier rejection iteration {iteration+1}")

        for i, r in enumerate(residuals):
            print(
                f"Reflector {i}: {r:.3f} m"
            )

        # Identify good points
        new_inliers = residuals < threshold


        if np.sum(new_inliers) < 3:
            raise RuntimeError(
                "Registration rejected: fewer than three control points "
                f"meet the {threshold:.3f} m residual threshold. "
                "Inspect reflector detection and correspondence before "
                "creating georegistered outputs."
            )


        # Stop if stable
        if np.array_equal(new_inliers, inliers):
            break

        inliers = new_inliers


    # Final transform
    T = compute_umeyama(
        detected[inliers],
        reference[inliers]
    )

    predicted = apply_transform(
        detected,
        T
    )

    residuals = np.linalg.norm(
        predicted - reference,
        axis=1
    )

    return T, inliers, residuals




# =========================================================
# PIPELINE
# =========================================================
def estimate_transform(centroids, ref_csv, mode="auto"):

    survey_ids, gt, epsg = load_ground_truth(ref_csv)

    if len(centroids) < 3 or len(gt) < 3:
        raise ValueError(
            "Need at least 3 reflectors for registration"
        )

    if len(centroids) != len(gt):
        raise ValueError(
            f"Detected {len(centroids)} reflectors, "
            f"but found {len(gt)} surveyed reflectors. "
            f"These must currently be equal."
        )

    print("\nDetected centroids:")
    for i, c in enumerate(centroids):
        print(f"{i}: {c}")

    print("\nGround truth coordinates:")

    for i, (survey_id, g) in enumerate(
        zip(survey_ids, gt),
        start=1
    ):
        print(
            f"CSV Row {i} | Survey Reflector ID {survey_id}: {g}"
        )

    # =========================================================
    # FIND REFLECTOR CORRESPONDENCES
    # =========================================================

    print("\nFinding reflector correspondences using geometry...")

    (
        T_match,
        assignment,
        matching_residuals,
        matching_rmse
    ) = find_best_geometry_match(
        centroids,
        gt
    )

    max_match_rmse = 0.50  # Tune to mission/survey accuracy requirements.

    if matching_rmse > max_match_rmse:
        raise RuntimeError(
            f"Reflector geometry match failed: RMSE = "
            f"{matching_rmse:.3f} m exceeds the allowed "
            f"{max_match_rmse:.3f} m. "
            "Selected clusters are not a valid reflector configuration."
        )

    max_control_residual_m = 0.50

    if np.max(matching_residuals) > max_control_residual_m:
        raise RuntimeError(
            "Reflector geometry match failed: at least one control "
            f"residual exceeds {max_control_residual_m:.3f} m. "
            f"Maximum residual was "
            f"{np.max(matching_residuals):.3f} m."
        )

    # =========================================================
    # PRINT THE ASSIGNMENTS
    # =========================================================

    print("\n====================================")
    print("FINAL REFLECTOR ASSIGNMENTS")
    print("====================================")

    for detected_idx, gt_idx in enumerate(assignment):

        print(
            f"Detected Cluster {detected_idx + 1} "
            f"-> Survey Reflector ID {survey_ids[gt_idx]} "
            f"(CSV Row {gt_idx + 1})"
        )

    print("\nMatched reflector residuals:")

    for detected_idx, gt_idx in enumerate(assignment):

        print(
            f"Detected Cluster {detected_idx + 1} "
            f"-> Survey Reflector ID {survey_ids[gt_idx]} "
            f"| residual = "
            f"{matching_residuals[detected_idx]:.3f} m"
        )

    print(
        f"\nInitial matching RMSE: "
        f"{matching_rmse:.3f} m"
    )

    # =========================================================
    # HYBRID MODE
    # =========================================================

    if mode == "hybrid":

        print("\nHybrid mode")

        print(
            "The following geometry-based assignments were found:"
        )

        for detected_idx, gt_idx in enumerate(assignment):

            print(
                f"Detected {detected_idx + 1} "
                f"-> Ground Truth {gt_idx + 1}"
            )

        user = input(
            "\nAccept these assignments? [Y/n]: "
        )

        if user.strip().lower() == "n":

            raise ValueError(
                "Automatic assignment rejected. "
                "Run again with match_mode='manual'."
            )

    # =========================================================
    # MANUAL MODE
    # =========================================================

    if mode == "manual":

        print("\nManual matching mode")

        print(
            "Enter the Ground Truth number corresponding "
            "to each detected reflector."
        )

        assignment = []

        used_gt = set()

        for i in range(len(centroids)):

            gt_idx = int(
                input(
                    f"Detected reflector {i + 1} "
                    f"matches Ground Truth: "
                )
            ) - 1

            if gt_idx < 0 or gt_idx >= len(gt):

                raise ValueError(
                    "Invalid Ground Truth number."
                )

            if gt_idx in used_gt:

                raise ValueError(
                    "That Ground Truth point has already "
                    "been assigned."
                )

            used_gt.add(gt_idx)

            assignment.append(gt_idx)

        assignment = np.array(assignment)

    # =========================================================
    # BUILD MATCHED SOURCE / DESTINATION ARRAYS
    # =========================================================

    src = centroids.copy()

    dst = gt[assignment].copy()

    control_detected_indices = np.arange(
        len(centroids)
    )

    # Diagnostic exclusion of selected reflectors.
    # Indices are zero-based: 0 = Reflector 1, 1 = Reflector 2, etc.
    exclude_indices = []

    if mode == "hybrid":

        exclude_text = input(
            "\nExclude any detected reflector numbers for "
            "diagnostic testing? "
            "Enter comma-separated values or press Enter: "
        ).strip()

        if exclude_text:
            exclude_indices = [
                int(value.strip()) - 1
                for value in exclude_text.split(",")
            ]

            keep = np.ones(len(src), dtype=bool)
            keep[exclude_indices] = False

            if np.sum(keep) < 3:
                raise ValueError(
                    "At least three reflectors must remain."
                )

            src = src[keep]
            dst = dst[keep]
            control_detected_indices = (
                control_detected_indices[keep]
            )

            print(
                f"Using {len(src)} reflectors after "
                f"excluding: "
                f"{[index + 1 for index in exclude_indices]}"
            )

    # =========================================================
    # FINAL REGISTRATION + OUTLIER REJECTION
    # =========================================================

    T, inliers, residuals = umeyama_outlier_rejection(
        src,
        dst,
        threshold=0.5
    )

    print("\nFinal reflector selection:")

    for i, keep in enumerate(inliers):

        if keep:

            print(
                f"Reflector {i + 1} ACCEPTED "
                f"({residuals[i]:.3f} m)"
            )

        else:

            print(
                f"Reflector {i + 1} REJECTED "
                f"({residuals[i]:.3f} m)"
            )

    # =========================================================
    # KEEP ONLY ACCEPTED POINTS
    # =========================================================

    src = src[inliers]
    dst = dst[inliers]
    control_detected_indices = (
        control_detected_indices[inliers]
    )

    return (
        T,
        src,
        dst,
        epsg,
        assignment,
        matching_residuals,
        survey_ids,
        gt,
        exclude_indices,
        control_detected_indices
    )
# =========================================================
# OUTPUT
# =========================================================
def save_raw_sensor_to_epsg_transform(
    T_local_to_epsg,
    path
):
    """
    Saves a direct raw Pivox/Livox sensor-frame to survey-EPSG
    transformation matrix.

    Raw sensor frame:
        X -> X
        Y -> -Y
        Z -> -Z

    Local reoriented frame -> EPSG is T_local_to_epsg.
    """

    # Raw sensor frame -> local reoriented frame.
    F_sensor_to_local = np.eye(4)

    F_sensor_to_local[1, 1] = -1.0
    F_sensor_to_local[2, 2] = -1.0

    # Direct raw sensor frame -> survey EPSG frame.
    T_sensor_to_epsg = (
        T_local_to_epsg @
        F_sensor_to_local
    )

    np.savetxt(
        path,
        T_sensor_to_epsg,
        fmt="%.12f"
    )

    print(
        "Saved raw sensor-to-EPSG transform:",
        path
    )

def save_correspondence_table(
    centroids,
    assignment,
    survey_ids,
    ground_truth,
    residuals,
    path
):
    """
    Saves detected-cluster to surveyed-reflector correspondence
    information for quality control and field-note comparison.
    """

    rows = []

    for detected_idx, gt_idx in enumerate(assignment):

        rows.append({
            "detected_cluster_rank": detected_idx + 1,
            "survey_reflector_id": survey_ids[gt_idx],
            "survey_csv_row": gt_idx + 1,

            "sensor_enu_x_m": centroids[detected_idx, 0],
            "sensor_enu_y_m": centroids[detected_idx, 1],
            "sensor_enu_z_m": centroids[detected_idx, 2],

            "survey_easting_m": ground_truth[gt_idx, 0],
            "survey_northing_m": ground_truth[gt_idx, 1],
            "survey_height_m": ground_truth[gt_idx, 2],

            "registration_residual_3d_m": residuals[detected_idx]
        })

    df = pd.DataFrame(rows)

    df.to_csv(path, index=False)

    print("Saved correspondence table:", path)


def save_centroids(centroids, path):
    header = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(header)

    las.x = centroids[:, 0]
    las.y = centroids[:, 1]
    las.z = centroids[:, 2]

    las.write(path)
    print("Saved centroids:", path)

def save_classified_laz(points, intensity, classification, path):

    header = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(header)

    las.x = points[:, 0]
    las.y = points[:, 1]
    las.z = points[:, 2]

    las.intensity = intensity.astype(np.uint16)

    # binary labels
    # 0 = background
    # 1 = reflector
    las.classification = classification.astype(np.uint8)

    las.write(path)

    print("Saved classified point cloud:", path)
    
def apply_transform(points, T):
    """Apply a rigid 4×4 transform to an N×3 point array."""
    return points @ T[:3, :3].T + T[:3, 3]

def save_georegistered_laz(
    las,
    transformed_points,
    path,
    epsg=None,
    *,
    classification=None,
):
    """
    Saves the transformed point cloud in the survey EPSG CRS.

    Writes LAS 1.4 WKT CRS metadata and verifies that the written
    output contains both CRS metadata and non-collapsed Z values.
    """

    if epsg is None:
        raise ValueError(
            "No EPSG code was supplied for the georegistered output."
        )

    output_crs = CRS.from_epsg(epsg)

    # LAS 1.4 supports WKT CRS metadata.
    header = laspy.LasHeader(
        point_format=las.header.point_format,
        version="1.4"
    )

    header.scales = np.array([
        0.001,
        0.001,
        0.001
    ])

    header.offsets = np.min(
        transformed_points,
        axis=0
    )

    header.add_crs(output_crs)

    if classification is not None:
        labels = np.asarray(classification)
        if labels.shape != (len(out_las.points),):
            raise ValueError("Expected one classification label per point.")
    out_las.classification = labels.astype(np.uint8)

    out_las.write(path)

    out_las = laspy.LasData(header)

    # Copy non-coordinate dimensions.
    for dim in las.point_format.dimension_names:

        if dim.lower() in ["x", "y", "z"]:
            continue

        try:
            setattr(
                out_las,
                dim,
                getattr(las, dim)
            )
        except Exception:
            pass

    # Write transformed EPSG coordinates.
    out_las.x = transformed_points[:, 0]
    out_las.y = transformed_points[:, 1]
    out_las.z = transformed_points[:, 2]

    out_las.write(path)

    # -------------------------------------------------
    # VERIFY SAVED OUTPUT
    # -------------------------------------------------

    check_las = laspy.read(path)

    check_crs = check_las.header.parse_crs()

    print(
        "Saved georegistered point cloud:",
        path
    )

    print(
        "Output LAS version:",
        check_las.header.version
    )

    print(
        "Output CRS:",
        check_crs
    )

    print(
        "Output EPSG:",
        check_crs.to_epsg()
        if check_crs is not None
        else None
    )

    print(
        f"Output Z range: "
        f"{check_las.z.min():.3f} to "
        f"{check_las.z.max():.3f} m"
    )

    if check_crs is None:
        raise RuntimeError(
            "Output LAZ was written without a readable CRS tag."
        )

    if check_crs.to_epsg() != epsg:
        raise RuntimeError(
            f"Output CRS verification failed. Expected "
            f"EPSG:{epsg}; found "
            f"EPSG:{check_crs.to_epsg()}."
        )
def save_centroid_plot(points, centroids, path):
    """
    Saves a top-down XY plot with numbered reflector centroids.
    """

    plt.figure(figsize=(10, 10))

    # -------------------------------------------------
    # background point cloud (subsampled for speed)
    # -------------------------------------------------
    step = max(1, len(points) // 200000)

    plt.scatter(
        points[::step, 0],
        points[::step, 1],
        s=0.2
    )

    # -------------------------------------------------
    # centroid markers
    # -------------------------------------------------
    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        s=120,
        marker="x"
    )

    # -------------------------------------------------
    # labels
    # -------------------------------------------------
    for i, c in enumerate(centroids):

        plt.text(
            c[0],
            c[1],
            str(i),
            fontsize=12
        )

    plt.xlabel("X")
    plt.ylabel("Y")

    plt.title("Detected Reflector Centroids")

    plt.axis("equal")

    plt.savefig(path, dpi=300, bbox_inches="tight")

    plt.close()

    print("Saved centroid plot:", path)

# =========================================================
# ERROR STATISTICS
# =========================================================
def print_centroid_statistics(src, dst, T, plot_path=None):
    """
    Prints centroid registration statistics after applying
    the estimated transform.
    """

    transformed = apply_transform(src, T)
    if plot_path is not None:
        plot_registration_residuals(
            transformed,
            dst,
            plot_path
        )

    residuals = transformed - dst

    dx = residuals[:, 0]
    dy = residuals[:, 1]
    dz = residuals[:, 2]

    horizontal = np.sqrt(dx**2 + dy**2)
    total = np.linalg.norm(residuals, axis=1)

    print("\nTransformed reflector locations")

    for i in range(len(src)):
        print(f"""
    Reflector {i+1}
    Detected:
    {src[i]}

    Predicted UTM:
    {transformed[i]}

    Survey:
    {dst[i]}

    Residual:
    {transformed[i]-dst[i]}
    """)

    print("\n====================================")
    print("CENTROID ERROR STATISTICS")
    print("====================================")

    print("Per-reflector residuals:")
    for i in range(len(src)):
        print(
            f"{i+1:2d}: "
            f"dX={dx[i]:7.3f} m  "
            f"dY={dy[i]:7.3f} m  "
            f"dZ={dz[i]:7.3f} m  "
            f"H={horizontal[i]:7.3f} m  "
            f"3D={total[i]:7.3f} m"
        )

    print("\nSummary")
    print("------------------------------------")

    print(f"Mean X error      : {np.mean(dx):.3f} m")
    print(f"Mean Y error      : {np.mean(dy):.3f} m")
    print(f"Mean Z error      : {np.mean(dz):.3f} m")

    print(f"Std X             : {np.std(dx):.3f} m")
    print(f"Std Y             : {np.std(dy):.3f} m")
    print(f"Std Z             : {np.std(dz):.3f} m")

    print(f"Horizontal RMSE   : {np.sqrt(np.mean(horizontal**2)):.3f} m")
    print(f"Vertical RMSE     : {np.sqrt(np.mean(dz**2)):.3f} m")
    print(f"3D RMSE           : {np.sqrt(np.mean(total**2)):.3f} m")

    print(f"Mean Horizontal   : {np.mean(horizontal):.3f} m")
    print(f"Mean 3D Error     : {np.mean(total):.3f} m")

    print(f"Maximum Error     : {np.max(total):.3f} m")
    print(f"Minimum Error     : {np.min(total):.3f} m")

def plot_registration_residuals(transformed, ground_truth, save_path):
    """
    Plot transformed reflector centroids against survey coordinates
    with residual vectors.
    """

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8,8))

    # Survey locations
    plt.scatter(
        ground_truth[:,0],
        ground_truth[:,1],
        s=120,
        marker='o',
        label='Survey'
    )

    # Registered centroids
    plt.scatter(
        transformed[:,0],
        transformed[:,1],
        s=120,
        marker='x',
        label='Detected'
    )

    # Residual vectors
    for i in range(len(ground_truth)):

        plt.plot(
            [ground_truth[i,0], transformed[i,0]],
            [ground_truth[i,1], transformed[i,1]],
            'r-',
            linewidth=2
        )

        plt.text(
            ground_truth[i,0],
            ground_truth[i,1],
            f"G{i}",
            fontsize=10
        )

        plt.text(
            transformed[i,0],
            transformed[i,1],
            f"D{i}",
            fontsize=10
        )

    plt.xlabel("Easting (m)")
    plt.ylabel("Northing (m)")
    plt.title("Reflector Registration Residuals")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved residual plot:", save_path)

def save_registration_error_report(
    src,
    dst,
    T,
    survey_labels,
    detected_indices,
    csv_path,
    plot_path,
    role="control"
):
    """
    Saves a CSV error report and a horizontal residual plot.

    Parameters
    ----------
    src
        Detected reflector centroids in sensor-local orientation frame.

    dst
        Matching surveyed reflector coordinates.

    T
        Final rigid-body transformation.

    survey_labels
        Survey reflector IDs, such as ref-2, ref-5, etc.

    detected_indices
        Original detected-cluster indices.

    csv_path
        Output CSV path.

    plot_path
        Output PNG path.

    role
        Label applied to rows, such as 'control' or 'check_point'.
    """

    transformed = apply_transform(
        src,
        T
    )

    residuals = transformed - dst

    dx = residuals[:, 0]
    dy = residuals[:, 1]
    dz = residuals[:, 2]

    horizontal_error = np.sqrt(
        dx**2 + dy**2
    )

    error_3d = np.linalg.norm(
        residuals,
        axis=1
    )

    rows = []

    for i in range(len(src)):

        rows.append({
            "role": role,
            "detected_cluster": int(
                detected_indices[i] + 1
            ),
            "survey_reflector_id": survey_labels[i],

            "predicted_easting_m": transformed[i, 0],
            "predicted_northing_m": transformed[i, 1],
            "predicted_height_m": transformed[i, 2],

            "survey_easting_m": dst[i, 0],
            "survey_northing_m": dst[i, 1],
            "survey_height_m": dst[i, 2],

            "dE_m": dx[i],
            "dN_m": dy[i],
            "dZ_m": dz[i],

            "horizontal_error_m": horizontal_error[i],
            "error_3d_m": error_3d[i]
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        csv_path,
        index=False
    )

    # -------------------------------------------------
    # CREATE RESIDUAL PLOT
    # Use a local coordinate origin so UTM values are
    # easier to read.
    # -------------------------------------------------

    origin = dst[0, :2]

    survey_xy = dst[:, :2] - origin
    predicted_xy = transformed[:, :2] - origin

        # Pivox scanner origin in transformed coordinates.
    # This represents the lidar sensor origin, not
    # necessarily the physical center of the full Pivox enclosure.
    scanner_utm = apply_transform(
        np.array([[0.0, 0.0, 0.0]]),
        T
    )[0]

    scanner_xy = scanner_utm[:2] - origin

    plt.figure(figsize=(9, 8))

    plt.scatter(
        survey_xy[:, 0],
        survey_xy[:, 1],
        s=100,
        marker="o",
        color="tab:blue",
        label="Surveyed reflector"
    )

    plt.scatter(
        predicted_xy[:, 0],
        predicted_xy[:, 1],
        s=100,
        marker="x",
        color="tab:orange",
        label="Registered Pivox centroid"
    )

    plt.scatter(
        scanner_xy[0],
        scanner_xy[1],
        s=220,
        marker="*",
        color="black",
        edgecolor="white",
        linewidth=0.8,
        label="Pivox scanner origin",
        zorder=5
    )

    plt.text(
        scanner_xy[0],
        scanner_xy[1],
        "Pivox\nscanner",
        fontsize=9,
        ha="left",
        va="bottom",
        color="black"
    )

    # -------------------------------------------------
    # Scanner-to-reflector horizontal ranges
    # -------------------------------------------------

    scanner_ranges_m = np.linalg.norm(
        dst[:, :2] - scanner_utm[:2],
        axis=1
    )

    for i in range(len(dst)):

        # Draw scanner-to-surveyed-reflector range line.
        plt.plot(
            [
                scanner_xy[0],
                survey_xy[i, 0]
            ],
            [
                scanner_xy[1],
                survey_xy[i, 1]
            ],
            linestyle="--",
            color="gray",
            linewidth=0.8,
            alpha=0.6,
            zorder=1
        )

        # Place range label halfway along the line.
        midpoint_x = (
            scanner_xy[0] + survey_xy[i, 0]
        ) / 2

        midpoint_y = (
            scanner_xy[1] + survey_xy[i, 1]
        ) / 2

        plt.text(
            midpoint_x,
            midpoint_y,
            f"{scanner_ranges_m[i]:.1f} m",
            fontsize=8,
            color="dimgray",
            ha="center",
            va="center",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.7,
                "pad": 1
            }
        )

    for i in range(len(src)):

        plt.plot(
            [
                survey_xy[i, 0],
                predicted_xy[i, 0]
            ],
            [
                survey_xy[i, 1],
                predicted_xy[i, 1]
            ],
            color="red",
            linewidth=1.5
        )

        plt.text(
            survey_xy[i, 0],
            survey_xy[i, 1],
            (
                f"{survey_labels[i]}\n"
                f"D{detected_indices[i] + 1}\n"
                f"{error_3d[i]:.3f} m"
            ),
            fontsize=9,
            ha="left",
            va="bottom"
        )

    rmse_3d = np.sqrt(
        np.mean(error_3d**2)
    )

    plt.title(
        f"Reflector Registration Residuals\n"
        f"{role.capitalize()} 3D RMSE: "
        f"{rmse_3d:.3f} m"
    )

    plt.xlabel(
        f"Easting relative to "
        f"{origin[0]:.3f} m"
    )

    plt.ylabel(
        f"Northing relative to "
        f"{origin[1]:.3f} m"
    )

    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Saved registration error CSV:",
        csv_path
    )

    print(
        "Saved registration residual plot:",
        plot_path
    )

def sensor_to_local_orientation(points):
    """
    Applies the current Pivox sensor-axis sign convention.

    Current orientation:
        X -> X
        Y -> -Y
        Z -> -Z

    This is a local sensor-frame orientation adjustment.
    It does not independently establish Earth-referenced ENU.
    """

    enu = points.copy()

    enu[:, 1] *= -1
    enu[:, 2] *= -1

    return enu

# =========================================================
# MAIN
# =========================================================
def main():

        parser = argparse.ArgumentParser(
            description="Reflector-based georegistration"
        )

        parser.add_argument(
            "config",
            help="Path to JSON config file"
        )

        args = parser.parse_args()

        # -------------------------------------------------
        # LOAD JSON CONFIG
        # -------------------------------------------------
        with open(args.config, "r") as f:
            cfg = json.load(f)

        laz_file = cfg["laz_file"]
        num_targets = cfg["num_targets"]
        ref_csv = cfg["ref_csv"]

        match_mode = cfg.get("match_mode", "auto")

        print_candidate_diagnostics = cfg.get(
            "print_candidate_diagnostics",
            False
        )

        # -------------------------------------------------
        # VALIDATE
        # -------------------------------------------------
        if match_mode not in ["auto", "manual", "hybrid"]:
            raise ValueError(
                f"Invalid match_mode: {match_mode}"
            )

        path = Path(laz_file)

        print("====================================")
        print("CONFIG")
        print("====================================")
        print("LAZ File:", laz_file)
        print("Targets:", num_targets)
        print("Reference CSV:", ref_csv)
        print("Match Mode:", match_mode)
        print("====================================\n")

        # -------------------------------------------------
        # LOAD POINT CLOUD
        # -------------------------------------------------
        print("Loading:", path)

        las, points, intensity = load_laz(path)

        # -------------------------------------------------
        # Convert entire point cloud from sensor frame to ENU
        # -------------------------------------------------

        enu_points = sensor_to_local_orientation(points)

        # -------------------------------------------------
        # DETECT REFLECTORS
        # -------------------------------------------------
        print("Detecting reflectors...")

        centroids, _, _, classification = detect_reflectors(
            enu_points,
            intensity,
            num_targets,
            settings=cfg.get("detection", {}),
            print_candidate_diagnostics=print_candidate_diagnostics,
        )
        # -------------------------------------------------
        # Convert reflector centroids from sensor frame to ENU
        # -------------------------------------------------

        print("\nCentroids:")

        for i, c in enumerate(centroids):
            print(i + 1, c)

        # -------------------------------------------------
        # ESTIMATE TRANSFORM
        # -------------------------------------------------
        print("\nEstimating transform...")

        (
            T,
            src,
            dst,
            epsg,
            assignment,
            matching_residuals,
            survey_ids,
            gt,
            excluded_detected_indices,
            control_detected_indices
        ) = estimate_transform(
            centroids,
            ref_csv,
            mode=match_mode
        )

            # Report final-fit statistics to the console without saving a second plot.
        print_centroid_statistics(src, dst, T)

        if len(src) >= 4:
            leave_one_out_validation(src, dst)
        elif len(src) == 3:
            print("\nLeave-one-out validation skipped: only three controls.")
        else:
            raise ValueError("Fewer than three reflectors remain.")

        result_dir = Path("result")
        result_dir.mkdir(parents=True, exist_ok=True)
        stem = path.stem

        control_survey_labels = survey_ids[assignment[control_detected_indices]]

        print("\nApplying survey transform to the full point cloud...")
        transformed_points = apply_transform(enu_points, T)

        save_classified_laz(
            enu_points,
            intensity,
            classification,
            result_dir / f"{stem}_classified_enu.laz",
        )

        save_georegistered_laz(
            las,
            transformed_points,
            result_dir / f"{stem}_georegistered.laz",
            epsg,
            classification=classification,
        )

        save_registration_error_report(
            src,
            dst,
            T,
            control_survey_labels,
            control_detected_indices,
            result_dir / f"{stem}_control_error_report.csv",
            result_dir / f"{stem}_control_residuals.png",
            role="control",
        )

        save_raw_sensor_to_epsg_transform(
            T,
            result_dir / f"{stem}_sensor_to_epsg.transform.txt",
        )

        print(f"\nDone. Results saved to: {result_dir.resolve()}")

if __name__ == "__main__":
    main()
    