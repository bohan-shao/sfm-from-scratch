import numpy as np
from conftest import look_at
from scipy.spatial.transform import Rotation

from sfm.visualize import gravity_frame, plot_reconstruction


class FakeRec:
    """Minimal stand-in for Reconstruction with the attributes used by sfm.visualize."""

    def __init__(self, poses, xyz):
        self.poses = dict(enumerate(poses))
        self.xyz = xyz
        self.points = range(len(xyz))

    def center(self, i):
        R, t = self.poses[i]
        return -R.T @ t

    def point_cloud(self):
        return self.xyz, np.full((len(self.xyz), 3), 128, np.uint8)


def ground_scene(with_ground=True, tilt_deg=10.0, seed=0):
    """An object on the ground seen by cameras on a half circle looking down, in a tilted world frame."""
    rng = np.random.default_rng(seed)
    obj = rng.uniform(-0.5, 0.5, (1000, 3)) + [0.0, 1.0, 0.0]
    ground = np.c_[rng.uniform(-6, 6, 3000), np.zeros(3000), rng.uniform(-6, 6, 3000)]
    xyz = np.r_[obj, ground] if with_ground else obj
    target = np.array([0.0, 0.5, 0.0])
    poses = [look_at(np.array([5 * np.sin(a), 3.0, 5 * np.cos(a)]), target) for a in np.radians(np.linspace(-90, 90, 12))]
    Q = Rotation.from_rotvec([np.radians(tilt_deg), 0.0, 0.0]).as_matrix()  # SfM world = tilted frame
    return FakeRec([(R @ Q.T, t) for R, t in poses], xyz @ Q.T), Q @ np.array([0.0, 1.0, 0.0])


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0)))


def test_gravity_frame_is_a_rotation_and_levels_the_ground():
    rec, true_up = ground_scene()
    F = gravity_frame(rec, rec.point_cloud()[0])
    assert np.allclose(F @ F.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(F), 1.0)
    assert angle_deg(F[2], true_up) < 0.5
    # looking down from a half circle biases the camera-only estimate by several degrees
    assert angle_deg(gravity_frame(rec)[2], true_up) > 5.0


def test_gravity_frame_without_ground_falls_back_to_cameras():
    rec, _ = ground_scene(with_ground=False)
    assert np.allclose(gravity_frame(rec, rec.point_cloud()[0]), gravity_frame(rec))


def test_plot_reconstruction_writes_figure(tmp_path):
    rec, _ = ground_scene()
    plot_reconstruction(rec, tmp_path / "rec.png")
    assert (tmp_path / "rec.png").stat().st_size > 10_000
