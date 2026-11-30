"""Run with PYTHONPATH=isaacsim/oceansim python -m unittest discover -s tests."""

import unittest
from unittest.mock import Mock

import numpy as np

from vehicles import CameraMount, FramesNotReady, UnderwaterVehicle, _principal_inertia


class VehicleTests(unittest.TestCase):
    def test_camera_axes_follow_lens_direction_and_image_up(self):
        for forward, up in [((1, 0, 0), (0, 0, 1)), ((0, 0, -1), (1, 0, 0)), ((0, 0, 1), (1, 0, 0))]:
            with self.subTest(forward=forward):
                mount = CameraMount("view", (0, 0, 0), forward, up, 60)
                rotation = mount.usd_rotation()
                np.testing.assert_allclose(rotation @ [0, 0, -1], forward)
                np.testing.assert_allclose(rotation @ [0, 1, 0], up)
                self.assertAlmostEqual(np.linalg.det(rotation), 1)

    def test_bad_mount_does_not_create_a_camera(self):
        with self.assertRaises(ValueError):
            CameraMount("view", (0, 0, 0), (0, 0, 1), (0, 0, 1), 60)

    def test_inertia_principal_axes_recover_asymmetric_tensor(self):
        tensor = np.array([[0.25, 0.01, 0], [0.01, 0.22, -0.025], [0, -0.025, 0.29]])
        moments, axes = _principal_inertia(tensor)
        self.assertAlmostEqual(np.linalg.det(axes), 1)
        np.testing.assert_allclose(axes @ np.diag(moments) @ axes.T, tensor, atol=1e-15)
        with self.assertRaises(ValueError):
            _principal_inertia(np.diag([1, 1, 3]))

    def test_set_state_updates_origin_and_world_velocities_after_validating_input(self):
        vehicle = UnderwaterVehicle.__new__(UnderwaterVehicle)
        vehicle._initialized = True
        vehicle._body = Mock()
        with self.assertRaises(ValueError):
            vehicle.set_state([0, 0, 0], angular_velocity_world_rad_s=[float("nan"), 1, 2])
        vehicle._body.set_world_poses.assert_not_called()
        vehicle.set_state([3, 4, 5], [0, 0, 0, 1], [1, 2, 3], [4, 5, 6])
        pose = vehicle._body.set_world_poses.call_args.kwargs
        np.testing.assert_array_equal(pose["positions"], [[3, 4, 5]])
        np.testing.assert_array_equal(pose["orientations"], [[0, 0, 0, 1]])
        np.testing.assert_array_equal(vehicle._body.set_velocities.call_args.args[0], [[1, 2, 3, 4, 5, 6]])

    def test_synchronized_frames_require_fresh_color_and_depth_for_every_view(self):
        # Independent render products may take a different number of steps to initialize.
        vehicle = UnderwaterVehicle.__new__(UnderwaterVehicle)
        vehicle._initialized = True
        vehicle.last_frame_id = None
        left, right = Mock(), Mock()
        vehicle._cameras = {"left": left, "right": right}
        left.reference_time.return_value = (1, 60)
        right.reference_time.return_value = None
        with self.assertRaises(FramesNotReady):
            vehicle.capture_rgb()
        right.reference_time.return_value = (2, 60)
        with self.assertRaises(FramesNotReady):
            vehicle.capture_rgb()
        left.render.assert_not_called()
        left.reference_time.return_value = (2, 60)
        left.render.return_value = np.zeros((6, 8, 4), dtype=np.uint8)
        right.render.return_value = None
        with self.assertRaises(FramesNotReady):
            vehicle.capture_rgb()
        self.assertIsNone(vehicle.last_frame_id)
        right.render.return_value = np.full((6, 8, 4), 123, dtype=np.uint8)
        images = vehicle.capture_rgb()
        self.assertEqual(vehicle.last_frame_id, (2, 60))
        self.assertEqual(images["left"].shape, (6, 8, 3))
        self.assertTrue(np.all(images["left"] == 0))
        self.assertTrue(np.all(images["right"] == 123))
        with self.assertRaises(FramesNotReady):
            vehicle.capture_rgb()
