from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import cv2
import matplotlib
import numpy as np
from skimage import measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class ShollResult:
    radii_px: list[int]
    intersections: list[int]
    critical_radius_px: int | None
    peak_intersections: int
    total_intersections: int
    plot_base64: str
    overlay_base64: str


def _encode_rgb_image(image_rgb: np.ndarray) -> str:
    success, buffer = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise ValueError("Failed to encode analysis image.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def _count_ring_intersections(skeleton_mask: np.ndarray, center_xy: tuple[int, int], radius: int) -> int:
    ring = np.zeros_like(skeleton_mask, dtype=np.uint8)
    cv2.circle(ring, center_xy, int(radius), 1, thickness=1)
    overlap = skeleton_mask.astype(np.uint8) & ring
    # Treat each connected overlap cluster as one crossing event.
    overlap = cv2.dilate(overlap, np.ones((3, 3), dtype=np.uint8), iterations=1)
    labels = measure.label(overlap > 0, connectivity=2)
    return int(labels.max())


def _build_plot(radii_px: list[int], intersections: list[int]) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=140)
    ax.plot(radii_px, intersections, marker="o", linewidth=1.8, color="#115e59")
    ax.set_title("Sholl Profile")
    ax.set_xlabel("Radius (pixels)")
    ax.set_ylabel("Intersections")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _build_overlay(
    original_rgb: np.ndarray,
    neurite_mask: np.ndarray,
    skeleton_mask: np.ndarray,
    spheroid_mask: np.ndarray,
    center_xy: tuple[int, int],
    auto_center_xy: tuple[int, int] | None,
    manual_center_xy: tuple[int, int] | None,
    radii_px: list[int],
) -> str:
    overlay = original_rgb.copy()

    if spheroid_mask.any():
        overlay[spheroid_mask] = (255, 140, 0)
    if neurite_mask.any():
        overlay[neurite_mask] = (102, 204, 153)
    if skeleton_mask.any():
        overlay[skeleton_mask] = (0, 255, 255)

    for radius in radii_px:
        cv2.circle(overlay, center_xy, int(radius), (0, 200, 80), 1)

    if auto_center_xy is not None:
        auto_x, auto_y = auto_center_xy
        cv2.drawMarker(
            overlay,
            (int(auto_x), int(auto_y)),
            (255, 0, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=18,
            thickness=2,
        )

    if manual_center_xy is not None:
        manual_x, manual_y = manual_center_xy
        cv2.drawMarker(
            overlay,
            (int(manual_x), int(manual_y)),
            (255, 255, 0),
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=18,
            thickness=2,
        )

    cv2.circle(overlay, center_xy, 6, (255, 255, 255), 2)
    cv2.circle(overlay, center_xy, 4, (255, 32, 32), -1)

    blended = cv2.addWeighted(original_rgb, 0.6, overlay, 0.4, 0)
    return _encode_rgb_image(blended)


def run_sholl_analysis(
    original_rgb: np.ndarray,
    neurite_mask: np.ndarray,
    skeleton_mask: np.ndarray,
    spheroid_mask: np.ndarray,
    center_xy: tuple[int, int],
    auto_center_xy: tuple[int, int] | None,
    radius_step_px: int,
    start_radius_px: int,
    max_radius_px: int | None = None,
    manual_center_xy: tuple[int, int] | None = None,
) -> ShollResult:
    if radius_step_px <= 0:
        raise ValueError("Radius step must be a positive integer.")

    skeleton_points = np.column_stack(np.nonzero(skeleton_mask))
    if skeleton_points.size == 0:
        raise ValueError("No neurite skeleton was detected for Sholl analysis.")

    center_x, center_y = center_xy
    distances = np.sqrt((skeleton_points[:, 1] - center_x) ** 2 + (skeleton_points[:, 0] - center_y) ** 2)
    detected_limit = int(np.ceil(float(distances.max())))
    analysis_limit = max_radius_px if max_radius_px is not None else detected_limit
    analysis_limit = max(analysis_limit, start_radius_px)

    radii_px = list(range(int(start_radius_px), int(analysis_limit) + 1, int(radius_step_px)))
    intersections = [_count_ring_intersections(skeleton_mask, center_xy, radius) for radius in radii_px]

    peak_intersections = max(intersections) if intersections else 0
    critical_radius_px = radii_px[intersections.index(peak_intersections)] if peak_intersections > 0 else None

    return ShollResult(
        radii_px=radii_px,
        intersections=intersections,
        critical_radius_px=critical_radius_px,
        peak_intersections=peak_intersections,
        total_intersections=sum(intersections),
        plot_base64=_build_plot(radii_px, intersections),
        overlay_base64=_build_overlay(
            original_rgb,
            neurite_mask,
            skeleton_mask,
            spheroid_mask,
            center_xy,
            auto_center_xy,
            manual_center_xy,
            radii_px,
        ),
    )
