# LiDAR–Camera Fusion Demo

A small, readable example of sensor fusion for autonomous systems: project
LiDAR points into a camera image, then estimate the distance to each 2D
detection (car, pedestrian, …) from the points that fall inside its box.

![Fusion demo](examples/fusion_demo.png)



Built as a learning/portfolio project. The scene is synthetic, so it runs
anywhere with no dataset download.

## Run it

```bash
pip install -r requirements.txt
python fusion.py          # prints a distance estimate per detection
python examples/demo.py   # saves examples/fusion_demo.png
python -m pytest          # 5 tests
```

Example output:

```
car            conf=0.94  distance=18.2 m  points=...
pedestrian     conf=0.88  distance=9.6 m   points=...
traffic light  conf=0.81  distance=no LiDAR points  points=0
```

## How it works

1. **Frame conversion** — LiDAR points in the vehicle frame
   (x forward, y left, z up) are converted to the camera frame
   (x right, y down, z forward). In a real vehicle this step uses a
   calibrated extrinsic transform.
2. **Projection** — points are projected to pixels with the pinhole camera
   model (`u = fx·X/Z + cx`, `v = fy·Y/Z + cy`); points behind the camera
   or outside the image are dropped.
3. **Association + ranging** — points inside a detection box give that
   object's distance as their **median** range, which is robust to a few
   background points leaking into the box. A detection with no LiDAR
   returns (e.g. a distant traffic light) honestly reports no distance.

## Ideas to extend

- Replace the synthetic scene with a real frame (e.g. KITTI) and a YOLO
  detector for the 2D boxes.
- Add a calibrated extrinsic matrix instead of the axis-only conversion.
- Track fused detections over time with a simple Kalman filter.
- Colour projected points by depth in the visualisation.

## Skills shown

Python, NumPy, coordinate-frame transforms, pinhole camera geometry,
sensor fusion, unit testing with pytest.

## Author

Negar Bagherzadeh

## License

MIT — see [LICENSE](LICENSE).
