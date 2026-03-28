from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage import measure, morphology


@dataclass
class SegmentationResult:
    foreground_mask: np.ndarray
    spheroid_mask: np.ndarray
    neurite_mask: np.ndarray
    skeleton_mask: np.ndarray
    center_xy: tuple[int, int]
    auto_center_xy: tuple[int, int]
    spheroid_radius_px: float
    core_area_px: int
    foreground_area_px: int
    core_area_ratio: float
    core_area_warning: str | None


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels = measure.label(mask.astype(bool), connectivity=2)
    if labels.max() == 0:
        return np.zeros_like(mask, dtype=bool)

    largest_label = 1
    largest_area = 0
    for region in measure.regionprops(labels):
        if region.area > largest_area:
            largest_area = region.area
            largest_label = region.label
    return labels == largest_label


def _component_around_point(mask: np.ndarray, point_xy: tuple[int, int]) -> np.ndarray:
    labels = measure.label(mask.astype(bool), connectivity=2)
    if labels.max() == 0:
        return np.zeros_like(mask, dtype=bool)

    x, y = point_xy
    x = int(np.clip(x, 0, mask.shape[1] - 1))
    y = int(np.clip(y, 0, mask.shape[0] - 1))
    point_label = labels[y, x]
    if point_label > 0:
        return labels == point_label

    best_label = 0
    best_distance = float("inf")
    for region in measure.regionprops(labels):
        cy, cx = region.centroid
        distance = float(np.hypot(cx - x, cy - y))
        if distance < best_distance:
            best_distance = distance
            best_label = region.label
    if best_label == 0:
        return np.zeros_like(mask, dtype=bool)
    return labels == best_label


def _component_centroid(mask: np.ndarray) -> tuple[int, int]:
    moments = cv2.moments(mask.astype(np.uint8))
    if moments["m00"] == 0:
        height, width = mask.shape
        return width // 2, height // 2
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return cx, cy


def _distance_transform(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.float32)
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)


def _threshold_foreground(enhanced_image: np.ndarray, threshold_level: float) -> np.ndarray:
    otsu_threshold, _ = cv2.threshold(enhanced_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adjusted_threshold = int(np.clip(round(float(otsu_threshold) * float(threshold_level)), 0, 255))
    _, thresholded = cv2.threshold(enhanced_image, adjusted_threshold, 255, cv2.THRESH_BINARY)

    foreground = thresholded > 0
    if foreground.mean() > 0.55:
        foreground = enhanced_image < adjusted_threshold
    return foreground


def _distance_peak_center(mask: np.ndarray) -> tuple[int, int] | None:
    distance_map = _distance_transform(mask)
    if not np.any(distance_map > 0):
        return None
    peak_index = int(np.argmax(distance_map))
    peak_y, peak_x = np.unravel_index(peak_index, distance_map.shape)
    return int(peak_x), int(peak_y)


def _disk_mask(shape: tuple[int, int], center_xy: tuple[int, int], radius: float) -> np.ndarray:
    radius = max(0.0, float(radius))
    yy, xx = np.indices(shape)
    cx, cy = center_xy
    return ((xx - float(cx)) ** 2 + (yy - float(cy)) ** 2) <= radius * radius


def _density_map(mask: np.ndarray, sigma: float) -> np.ndarray:
    sigma = max(1.0, float(sigma))
    kernel_size = max(3, int(round(sigma * 6)) | 1)
    density = cv2.GaussianBlur(mask.astype(np.float32), (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma)
    density_max = float(density.max())
    if density_max > 0:
        density /= density_max
    return density


def _mask_circularity(mask: np.ndarray) -> float:
    area = float(mask.sum())
    if area <= 0:
        return 0.0
    perimeter = float(measure.perimeter(mask.astype(np.uint8), neighborhood=8)) or 1.0
    return float(np.clip((4.0 * np.pi * area) / (perimeter * perimeter), 0.0, 1.0))


def _mask_solidity(mask: np.ndarray) -> float:
    labels = measure.label(mask.astype(bool), connectivity=2)
    if labels.max() == 0:
        return 0.0
    region = max(measure.regionprops(labels), key=lambda item: item.area)
    return float(np.clip(region.solidity or 0.0, 0.0, 1.0))


def _radial_fill_profile(mask: np.ndarray, center_xy: tuple[int, int], max_radius: int) -> np.ndarray:
    yy, xx = np.indices(mask.shape)
    cx, cy = center_xy
    radii = np.sqrt((xx - float(cx)) ** 2 + (yy - float(cy)) ** 2)
    radius_index = np.floor(radii).astype(np.int32)
    valid = radius_index <= max_radius
    counts = np.bincount(radius_index[valid].ravel(), minlength=max_radius + 1)
    filled = np.bincount(radius_index[valid].ravel(), weights=mask[valid].astype(np.float32), minlength=max_radius + 1)
    profile = np.divide(filled, np.maximum(counts, 1), dtype=np.float32)
    if profile.size >= 5:
        profile = np.convolve(profile, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    return profile


def _angular_coverage_profile(mask: np.ndarray, center_xy: tuple[int, int], max_radius: int, bins: int = 48) -> np.ndarray:
    yy, xx = np.indices(mask.shape)
    cx, cy = center_xy
    dy = yy - float(cy)
    dx = xx - float(cx)
    radii = np.sqrt(dx * dx + dy * dy)
    radius_index = np.floor(radii).astype(np.int32)
    valid = mask & (radius_index <= max_radius) & (radius_index > 0)
    coverage = np.zeros(max_radius + 1, dtype=np.float32)
    if not np.any(valid):
        return coverage

    angles = (np.arctan2(dy[valid], dx[valid]) + np.pi) / (2.0 * np.pi)
    angle_index = np.clip((angles * bins).astype(np.int32), 0, bins - 1)
    radial_index = radius_index[valid]
    encoded = radial_index.astype(np.int64) * bins + angle_index.astype(np.int64)
    unique = np.unique(encoded)
    radial_bins = unique // bins
    occupied = np.bincount(radial_bins, minlength=max_radius + 1).astype(np.float32)
    coverage[: occupied.shape[0]] = occupied[: max_radius + 1] / float(bins)
    if coverage.size >= 5:
        coverage = np.convolve(coverage, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    return coverage


def _estimate_radius_from_profiles(
    seed_radius: float,
    peak_distance: float,
    fill_profile: np.ndarray,
    coverage_profile: np.ndarray,
) -> float:
    max_radius = min(fill_profile.size, coverage_profile.size) - 1
    if max_radius <= 1:
        return max(1.0, seed_radius)

    start_radius = max(2, int(np.ceil(seed_radius)))
    fill_gradient = np.diff(fill_profile, prepend=fill_profile[0])
    radius_limit = max(start_radius, min(max_radius, int(round(max(peak_distance * 1.15, seed_radius + 2.0)))))

    for radius in range(start_radius, max_radius + 1):
        fill_value = float(fill_profile[radius])
        coverage_value = float(coverage_profile[radius])
        gradient_value = float(fill_gradient[radius])
        if radius > seed_radius and (
            coverage_value < 0.72
            or fill_value < 0.58
            or gradient_value < -0.075
        ):
            radius_limit = max(start_radius, radius - 1)
            break

    radius_limit = min(radius_limit, max_radius)
    radius_limit = min(radius_limit, int(round(max(peak_distance * 1.25, seed_radius))))
    return float(max(seed_radius, radius_limit))


def _refine_core_radius(
    foreground: np.ndarray,
    central_density_region: np.ndarray,
    center_xy: tuple[int, int],
    target_radius: float,
    min_circularity: float,
    min_solidity: float,
) -> np.ndarray:
    radius = max(1.0, float(target_radius))
    for _ in range(8):
        candidate = _disk_mask(foreground.shape, center_xy, radius) & foreground & central_density_region
        candidate = morphology.binary_closing(candidate, morphology.disk(1))
        candidate = morphology.remove_small_holes(candidate, area_threshold=64)
        candidate = _component_around_point(candidate, center_xy)
        if not candidate.any():
            radius *= 0.85
            continue

        if _mask_circularity(candidate) >= min_circularity and _mask_solidity(candidate) >= min_solidity:
            return candidate
        radius *= 0.88

    fallback = _disk_mask(foreground.shape, center_xy, max(1.0, radius)) & foreground
    fallback = _component_around_point(fallback, center_xy)
    return morphology.remove_small_holes(fallback, area_threshold=32)


def _ensure_point_inside_mask(mask: np.ndarray, point_xy: tuple[int, int]) -> tuple[int, int]:
    if mask.any():
        x, y = point_xy
        x = int(np.clip(x, 0, mask.shape[1] - 1))
        y = int(np.clip(y, 0, mask.shape[0] - 1))
        if mask[y, x]:
            return x, y

        points_yx = np.argwhere(mask)
        nearest_index = int(np.argmin((points_yx[:, 0] - y) ** 2 + (points_yx[:, 1] - x) ** 2))
        nearest_y, nearest_x = points_yx[nearest_index]
        return int(nearest_x), int(nearest_y)
    return point_xy


def _weighted_central_distance_peak(mask: np.ndarray) -> tuple[int, int] | None:
    distance_map = _distance_transform(mask)
    if not np.any(distance_map > 0):
        return None

    height, width = mask.shape
    image_center_x = (width - 1) / 2.0
    image_center_y = (height - 1) / 2.0
    yy, xx = np.indices(mask.shape)
    center_distances = np.sqrt((xx - image_center_x) ** 2 + (yy - image_center_y) ** 2)
    max_distance = max(np.hypot(image_center_x, image_center_y), 1.0)
    centrality = 1.0 - np.clip(center_distances / max_distance, 0.0, 1.0)
    centrality = 0.15 + 0.85 * centrality
    weighted_map = distance_map * centrality

    peak_index = int(np.argmax(weighted_map))
    peak_y, peak_x = np.unravel_index(peak_index, weighted_map.shape)
    return int(peak_x), int(peak_y)


def _select_largest_central_component(
    mask: np.ndarray,
    central_point_xy: tuple[int, int],
    use_largest_central_component_only: bool,
) -> np.ndarray:
    labels = measure.label(mask.astype(bool), connectivity=2)
    if labels.max() == 0:
        return np.zeros_like(mask, dtype=bool)

    height, width = mask.shape
    image_center = np.array([(width - 1) / 2.0, (height - 1) / 2.0], dtype=np.float32)
    max_center_distance = max(np.hypot(image_center[0], image_center[1]), 1.0)
    central_limit = 0.32 * min(height, width)

    central_candidates: list[tuple[float, int]] = []
    scored_candidates: list[tuple[float, int]] = []
    for region in measure.regionprops(labels):
        cy, cx = region.centroid
        centroid = np.array([cx, cy], dtype=np.float32)
        center_distance = float(np.linalg.norm(centroid - image_center))
        area = float(region.area)
        perimeter = float(region.perimeter) or 1.0
        circularity = float(np.clip((4.0 * np.pi * area) / (perimeter * perimeter), 0.0, 1.0))
        contains_central_point = labels[central_point_xy[1], central_point_xy[0]] == region.label
        centrality = 1.0 - np.clip(center_distance / max_center_distance, 0.0, 1.0)
        score = area * (0.4 + 0.6 * centrality) * (0.35 + 0.65 * circularity)
        if contains_central_point:
            score *= 2.5

        scored_candidates.append((score, region.label))
        if contains_central_point or center_distance <= central_limit:
            central_candidates.append((area, region.label))

    if use_largest_central_component_only and central_candidates:
        return labels == max(central_candidates, key=lambda item: item[0])[1]

    if central_candidates:
        candidate_labels = {label for _, label in central_candidates}
        best_label = max(
            (item for item in scored_candidates if item[1] in candidate_labels),
            key=lambda item: item[0],
        )[1]
        return labels == best_label

    best_label = max(scored_candidates, key=lambda item: item[0])[1]
    return labels == best_label


def _compactness_score(region: measure._regionprops.RegionProperties) -> float:
    perimeter = float(region.perimeter) or 1.0
    circularity = float(np.clip((4.0 * np.pi * float(region.area)) / (perimeter * perimeter), 0.0, 1.0))
    solidity = float(np.clip(region.solidity or 0.0, 0.0, 1.0))
    extent = float(np.clip(region.extent or 0.0, 0.0, 1.0))
    return 0.45 * circularity + 0.4 * solidity + 0.15 * extent


def _select_compact_central_component(
    mask: np.ndarray,
    central_point_xy: tuple[int, int],
    compactness_threshold: float,
) -> np.ndarray:
    labels = measure.label(mask.astype(bool), connectivity=2)
    if labels.max() == 0:
        return np.zeros_like(mask, dtype=bool)

    height, width = mask.shape
    image_center = np.array([(width - 1) / 2.0, (height - 1) / 2.0], dtype=np.float32)
    max_center_distance = max(np.hypot(image_center[0], image_center[1]), 1.0)
    chosen_label = 0
    chosen_score = float("-inf")
    fallback_label = 0
    fallback_score = float("-inf")

    center_x = int(np.clip(central_point_xy[0], 0, width - 1))
    center_y = int(np.clip(central_point_xy[1], 0, height - 1))
    central_label = int(labels[center_y, center_x])

    for region in measure.regionprops(labels):
        cy, cx = region.centroid
        center_distance = float(np.hypot(cx - image_center[0], cy - image_center[1]))
        centrality = 1.0 - np.clip(center_distance / max_center_distance, 0.0, 1.0)
        compactness = _compactness_score(region)
        contains_central_point = region.label == central_label
        score = float(region.area) * (0.35 + 0.65 * centrality) * (0.2 + 0.8 * compactness)
        if contains_central_point:
            score *= 2.0

        if score > fallback_score:
            fallback_score = score
            fallback_label = region.label

        if compactness >= compactness_threshold and score > chosen_score:
            chosen_score = score
            chosen_label = region.label

    if chosen_label > 0:
        return labels == chosen_label
    if central_label > 0:
        return labels == central_label
    if fallback_label > 0:
        return labels == fallback_label
    return np.zeros_like(mask, dtype=bool)


def _extract_compact_core(
    enhanced_image: np.ndarray,
    foreground: np.ndarray,
    core_threshold_level: float,
    core_compactness: float,
    use_largest_central_component_only: bool,
) -> tuple[np.ndarray, tuple[int, int]]:
    initial_central_peak = _weighted_central_distance_peak(foreground)
    if initial_central_peak is None:
        initial_central_peak = (foreground.shape[1] // 2, foreground.shape[0] // 2)

    foreground_distance = _distance_transform(foreground)
    peak_distance = float(foreground_distance[initial_central_peak[1], initial_central_peak[0]])
    min_dim = min(enhanced_image.shape[:2])
    if peak_distance <= 0:
        peak_distance = max(2.0, min_dim * 0.03)

    density_sigma = max(2.0, peak_distance * 0.5)
    density = _density_map(foreground, sigma=density_sigma)
    center_x = int(np.clip(initial_central_peak[0], 0, foreground.shape[1] - 1))
    center_y = int(np.clip(initial_central_peak[1], 0, foreground.shape[0] - 1))
    center_density = float(density[center_y, center_x])

    strong_erode_radius = max(3, int(round(max(peak_distance * 0.28, min_dim * 0.015))))
    strong_eroded = morphology.binary_erosion(foreground, morphology.disk(strong_erode_radius))
    peak_region = foreground & (foreground_distance >= max(2.0, peak_distance * 0.55))

    bright_foreground = _threshold_foreground(enhanced_image, core_threshold_level)
    bright_foreground = cv2.medianBlur(bright_foreground.astype(np.uint8) * 255, 3) > 0
    bright_foreground &= foreground

    density_threshold = max(0.72, min(0.92, max(center_density * 0.9, float(density.max()) * 0.82)))
    central_density_region = density >= density_threshold
    central_density_region &= foreground
    central_density_region = morphology.binary_closing(central_density_region, morphology.disk(2))
    central_density_region = _component_around_point(central_density_region, initial_central_peak)

    core_seed = strong_eroded & peak_region & central_density_region & bright_foreground
    if not core_seed.any():
        core_seed = strong_eroded & peak_region & central_density_region
    if not core_seed.any():
        core_seed = peak_region & central_density_region
    if not core_seed.any():
        core_seed = _disk_mask(foreground.shape, initial_central_peak, max(2.0, peak_distance * 0.4)) & foreground

    core_seed = _component_around_point(core_seed, initial_central_peak)
    core_seed = morphology.binary_closing(core_seed, morphology.disk(1))
    core_seed = morphology.remove_small_holes(core_seed, area_threshold=64)

    seed_radius = float(max(1.0, np.sqrt(core_seed.sum() / np.pi))) if core_seed.any() else max(1.0, peak_distance * 0.35)
    max_profile_radius = max(6, int(round(max(peak_distance * 1.6, seed_radius + 4.0))))
    fill_profile = _radial_fill_profile(central_density_region & foreground, initial_central_peak, max_profile_radius)
    coverage_profile = _angular_coverage_profile(foreground, initial_central_peak, max_profile_radius)
    growth_radius = _estimate_radius_from_profiles(seed_radius, peak_distance, fill_profile, coverage_profile)

    strict_circularity = max(0.78, 0.72 + 0.18 * float(core_compactness))
    strict_solidity = max(0.9, 0.82 + 0.12 * float(core_compactness))
    compact_core = _refine_core_radius(
        foreground=foreground,
        central_density_region=central_density_region,
        center_xy=initial_central_peak,
        target_radius=growth_radius,
        min_circularity=strict_circularity,
        min_solidity=strict_solidity,
    )

    if not compact_core.any():
        compact_core = core_seed
    if not compact_core.any():
        compact_core = _disk_mask(foreground.shape, initial_central_peak, max(1.0, seed_radius)) & foreground
        compact_core = _component_around_point(compact_core, initial_central_peak)

    compact_core &= central_density_region
    compact_core = morphology.binary_closing(compact_core, morphology.disk(1))
    compact_core = morphology.remove_small_holes(compact_core, area_threshold=64)
    compact_core = _component_around_point(compact_core, initial_central_peak)

    if compact_core.any():
        max_allowed_radius = max(1.0, growth_radius)
        compact_core &= _disk_mask(compact_core.shape, initial_central_peak, max_allowed_radius)
        compact_core = _component_around_point(compact_core, initial_central_peak)
        compact_core = morphology.remove_small_holes(compact_core, area_threshold=64)

    auto_center_xy = _distance_peak_center(compact_core)
    if auto_center_xy is None:
        auto_center_xy = _component_centroid(compact_core)
    auto_center_xy = _ensure_point_inside_mask(compact_core, auto_center_xy)
    return compact_core, auto_center_xy


def _neighbor_count(mask: np.ndarray) -> np.ndarray:
    return cv2.filter2D(
        mask.astype(np.uint8), cv2.CV_16U, np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT
    ) - mask.astype(np.uint8)


def _skeleton_neighbors(point: tuple[int, int], skeleton: np.ndarray) -> list[tuple[int, int]]:
    y, x = point
    neighbors: list[tuple[int, int]] = []
    y0 = max(0, y - 1)
    y1 = min(skeleton.shape[0], y + 2)
    x0 = max(0, x - 1)
    x1 = min(skeleton.shape[1], x + 2)
    for ny in range(y0, y1):
        for nx in range(x0, x1):
            if (ny != y or nx != x) and skeleton[ny, nx]:
                neighbors.append((ny, nx))
    return neighbors


def _prune_short_branches(skeleton: np.ndarray, min_branch_length: int) -> np.ndarray:
    pruned = skeleton.astype(bool).copy()
    if min_branch_length <= 0 or not pruned.any():
        return pruned

    while True:
        neighbor_count = _neighbor_count(pruned)
        endpoints = np.argwhere(pruned & (neighbor_count == 1))
        if endpoints.size == 0:
            break

        removed_any = False
        for endpoint_y, endpoint_x in endpoints:
            if not pruned[endpoint_y, endpoint_x]:
                continue

            branch = [(int(endpoint_y), int(endpoint_x))]
            previous = None
            current = (int(endpoint_y), int(endpoint_x))

            while True:
                next_points = [
                    point for point in _skeleton_neighbors(current, pruned) if point != previous
                ]
                if not next_points:
                    break

                next_point = next_points[0]
                branch.append(next_point)
                previous, current = current, next_point
                current_degree = len(_skeleton_neighbors(current, pruned))
                if current_degree != 2:
                    break

            end_degree = len(_skeleton_neighbors(current, pruned))
            if end_degree >= 3 and len(branch) - 1 < min_branch_length:
                for branch_y, branch_x in branch[:-1]:
                    pruned[branch_y, branch_x] = False
                removed_any = True

        if not removed_any:
            break

    return pruned


def segment_image(
    enhanced_image: np.ndarray,
    neurite_threshold_level: float = 1.0,
    core_threshold_level: float = 0.85,
    core_compactness: float = 0.45,
    min_neurite_size: int = 24,
    prune_branch_length: int = 4,
    use_largest_central_component_only: bool = False,
) -> SegmentationResult:
    """Segment the neuronal spheroid core and neurites with classical morphology."""
    if min_neurite_size < 1:
        raise ValueError("Minimum neurite size must be at least 1 pixel.")
    if neurite_threshold_level <= 0:
        raise ValueError("Neurite threshold level must be greater than zero.")
    if core_threshold_level <= 0:
        raise ValueError("Core threshold level must be greater than zero.")
    if not 0.0 <= core_compactness <= 1.0:
        raise ValueError("Core compactness must be between 0 and 1.")

    foreground = _threshold_foreground(enhanced_image, neurite_threshold_level)

    # Suppress small bright noise before morphological separation.
    foreground = cv2.medianBlur(foreground.astype(np.uint8) * 255, 3) > 0
    foreground = morphology.binary_opening(foreground, morphology.disk(1))
    foreground = morphology.binary_closing(foreground, morphology.disk(2))

    foreground = morphology.remove_small_objects(foreground, min_size=max(96, min_neurite_size))
    foreground = morphology.remove_small_holes(foreground, area_threshold=128)
    if not foreground.any():
        raise ValueError("No foreground was detected. Adjust the neurite threshold and retry.")

    spheroid, auto_center_xy = _extract_compact_core(
        enhanced_image=enhanced_image,
        foreground=foreground,
        core_threshold_level=core_threshold_level,
        core_compactness=core_compactness,
        use_largest_central_component_only=use_largest_central_component_only,
    )

    spheroid_radius_px = float(np.sqrt(spheroid.sum() / np.pi))
    neurite_mask = foreground & ~spheroid
    neurite_mask = morphology.binary_closing(neurite_mask, morphology.disk(1))
    neurite_mask = morphology.remove_small_objects(neurite_mask, min_size=min_neurite_size)
    neurite_mask = morphology.remove_small_holes(neurite_mask, area_threshold=max(32, min_neurite_size))
    neurite_mask &= ~spheroid
    neurite_mask = morphology.remove_small_objects(neurite_mask, min_size=min_neurite_size)

    skeleton = morphology.skeletonize(neurite_mask)
    skeleton = _prune_short_branches(skeleton, prune_branch_length)
    skeleton = morphology.skeletonize(skeleton)

    core_area_px = int(spheroid.sum())
    foreground_area_px = int(foreground.sum())
    core_area_ratio = float(core_area_px / foreground_area_px) if foreground_area_px else 0.0
    core_area_warning = None
    if core_area_ratio > 0.4:
        core_area_warning = (
            f"Compact core covers {core_area_ratio:.1%} of the foreground, which is likely too large."
        )

    return SegmentationResult(
        foreground_mask=foreground,
        spheroid_mask=spheroid,
        neurite_mask=neurite_mask,
        skeleton_mask=skeleton,
        center_xy=auto_center_xy,
        auto_center_xy=auto_center_xy,
        spheroid_radius_px=spheroid_radius_px,
        core_area_px=core_area_px,
        foreground_area_px=foreground_area_px,
        core_area_ratio=core_area_ratio,
        core_area_warning=core_area_warning,
    )
