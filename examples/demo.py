"""Visualise the synthetic scene: LiDAR points projected into the image,
coloured by range, with detection boxes and fused distances."""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fusion import fuse, lidar_to_camera, project_to_image, synthetic_scene  # noqa: E402

points, detections, intrinsic, image_size = synthetic_scene()
pixels, valid = project_to_image(lidar_to_camera(points), intrinsic, image_size)
ranges = (points**2).sum(axis=1) ** 0.5

fig, ax = plt.subplots(figsize=(12.8, 7.2))
ax.set_xlim(0, image_size[0])
ax.set_ylim(image_size[1], 0)
ax.set_facecolor("#101418")
scatter = ax.scatter(pixels[valid, 0], pixels[valid, 1], c=ranges[valid],
                     cmap="turbo_r", s=6, vmin=0, vmax=40)
fig.colorbar(scatter, ax=ax, label="LiDAR range (m)")

for det, fused in zip(detections, fuse(points, detections, intrinsic, image_size)):
    ax.add_patch(Rectangle((det.x_min, det.y_min), det.x_max - det.x_min,
                           det.y_max - det.y_min, fill=False,
                           edgecolor="white", linewidth=1.5))
    label = det.label + (f"  {fused.distance_m:.1f} m" if fused.distance_m else "  no LiDAR")
    ax.text(det.x_min, det.y_min - 8, label, color="white", fontsize=11)

ax.set_title("LiDAR points projected into camera image (synthetic scene)")
ax.set_xlabel("u (px)")
ax.set_ylabel("v (px)")
out = os.path.join(os.path.dirname(__file__), "fusion_demo.png")
fig.tight_layout()
fig.savefig(out, dpi=110)
print(f"saved {out}")
