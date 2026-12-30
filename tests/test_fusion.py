import numpy as np

from fusion import Detection, fuse, lidar_to_camera, project_to_image, synthetic_scene

INTRINSIC = np.array([[900.0, 0, 640.0], [0, 900.0, 360.0], [0, 0, 1.0]])
IMAGE = (1280, 720)


def test_axis_conversion():
    # 10 m ahead, 2 m left, 1 m up -> camera x=-2 (right), y=-1 (down), z=10
    cam = lidar_to_camera(np.array([[10.0, 2.0, 1.0]]))
    assert np.allclose(cam, [[-2.0, -1.0, 10.0]])


def test_point_straight_ahead_projects_to_centre():
    pixels, valid = project_to_image(np.array([[0.0, 0.0, 10.0]]), INTRINSIC, IMAGE)
    assert valid[0]
    assert np.allclose(pixels[0], [640.0, 360.0])


def test_point_behind_camera_is_invalid():
    _, valid = project_to_image(np.array([[0.0, 0.0, -5.0]]), INTRINSIC, IMAGE)
    assert not valid[0]


def test_fuse_recovers_synthetic_distances():
    points, detections, intrinsic, image_size = synthetic_scene()
    results = {r.label: r for r in fuse(points, detections, intrinsic, image_size)}
    assert results["car"].distance_m is not None
    assert 16.0 < results["car"].distance_m < 20.0
    assert results["pedestrian"].distance_m is not None
    assert 8.0 < results["pedestrian"].distance_m < 11.0


def test_detection_without_points_has_no_distance():
    points, detections, intrinsic, image_size = synthetic_scene()
    results = {r.label: r for r in fuse(points, detections, intrinsic, image_size)}
    assert results["traffic light"].distance_m is None
    assert results["traffic light"].num_points == 0
