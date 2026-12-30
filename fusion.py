"""LiDAR-camera fusion demo.

Projects synthetic LiDAR points into a camera image plane and estimates
the distance to each 2D detection box from the points that fall inside it.

Coordinate frames
-----------------
LiDAR / vehicle frame: x forward, y left, z up (metres).
Camera frame:          x right, y down, z forward (metres).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    """A 2D detection box in image coordinates (pixels)."""

    label: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    confidence: float = 1.0


@dataclass
class FusedDetection:
    label: str
    confidence: float
    distance_m: float | None  # median LiDAR range inside the box
    num_points: int


def lidar_to_camera(points_lidar: np.ndarray) -> np.ndarray:
    """Convert points from the vehicle frame to the camera frame.

    Assumes the camera sits at the vehicle origin with no rotation offset
    beyond the axis convention change. A real setup would use a calibrated
    extrinsic transform here.
    """
    points = np.asarray(points_lidar, dtype=float)
    if points.size == 0:
        return np.empty((0, 3))
    # vehicle (x fwd, y left, z up) -> camera (x right, y down, z fwd)
    return np.column_stack([-points[:, 1], -points[:, 2], points[:, 0]])


def project_to_image(
    points_camera: np.ndarray,
    intrinsic: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-frame points to pixels.

    Returns (pixels, valid_mask). Points behind the camera or outside the
    image are marked invalid.
    """
    width, height = image_size
    points = np.asarray(points_camera, dtype=float)
    if points.size == 0:
        return np.empty((0, 2)), np.zeros(0, dtype=bool)

    depth = points[:, 2]
    in_front = depth > 0.1
    safe_depth = np.where(in_front, depth, 1.0)
    u = intrinsic[0, 0] * points[:, 0] / safe_depth + intrinsic[0, 2]
    v = intrinsic[1, 1] * points[:, 1] / safe_depth + intrinsic[1, 2]
    pixels = np.column_stack([u, v])
    valid = in_front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return pixels, valid


def fuse(
    points_lidar: np.ndarray,
    detections: list[Detection],
    intrinsic: np.ndarray,
    image_size: tuple[int, int],
) -> list[FusedDetection]:
    """Estimate a distance for each detection from LiDAR points in its box."""
    points_camera = lidar_to_camera(points_lidar)
    pixels, valid = project_to_image(points_camera, intrinsic, image_size)
    ranges = np.linalg.norm(np.asarray(points_lidar, dtype=float), axis=1) \
        if len(points_lidar) else np.empty(0)

    results = []
    for det in detections:
        inside = (
            valid
            & (pixels[:, 0] >= det.x_min) & (pixels[:, 0] <= det.x_max)
            & (pixels[:, 1] >= det.y_min) & (pixels[:, 1] <= det.y_max)
        )
        count = int(inside.sum())
        # Median range is robust to a few background points inside the box.
        distance = float(np.median(ranges[inside])) if count else None
        results.append(FusedDetection(det.label, det.confidence, distance, count))
    return results


def synthetic_scene(seed: int = 7) -> tuple[np.ndarray, list[Detection], np.ndarray, tuple[int, int]]:
    """A small synthetic street scene: a car ahead-left, a pedestrian right."""
    rng = np.random.default_rng(seed)
    image_size = (1280, 720)
    intrinsic = np.array([[900.0, 0, 640.0], [0, 900.0, 360.0], [0, 0, 1.0]])

    def cluster(center, spread, n):
        return rng.normal(loc=center, scale=spread, size=(n, 3))

    car = cluster([18.0, 2.5, -0.7], [0.4, 0.9, 0.4], 220)        # ~18 m ahead
    pedestrian = cluster([9.0, -3.2, -0.6], [0.2, 0.25, 0.5], 90)  # ~9.5 m ahead
    ground = np.column_stack([
        rng.uniform(4, 40, 600), rng.uniform(-12, 12, 600), np.full(600, -1.5),
    ])
    points = np.vstack([car, pedestrian, ground])

    # Boxes roughly where the clusters project (see examples/demo.py output).
    detections = [
        Detection("car", 440, 330, 590, 460, 0.94),
        Detection("pedestrian", 900, 300, 1020, 540, 0.88),
        Detection("traffic light", 620, 60, 665, 150, 0.81),  # no LiDAR returns
    ]
    return points, detections, intrinsic, image_size


if __name__ == "__main__":
    points, detections, intrinsic, image_size = synthetic_scene()
    for fused in fuse(points, detections, intrinsic, image_size):
        dist = f"{fused.distance_m:.1f} m" if fused.distance_m else "no LiDAR points"
        print(f"{fused.label:14s} conf={fused.confidence:.2f}  "
              f"distance={dist}  points={fused.num_points}")
