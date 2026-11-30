"""Mount OceanSim cameras on a rigid vehicle driven by an external body-wrench model."""

from dataclasses import dataclass
from numbers import Integral
import os

import numpy as np


def _vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return result


@dataclass(frozen=True)
class CameraMount:
    """Body-frame lens pose and effective underwater field of view, assuming square pixels."""

    name: str
    position_m: tuple
    forward: tuple
    up: tuple
    horizontal_fov_deg: float
    resolution: tuple = (640, 480)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.isascii() or not self.name.isidentifier():
            raise ValueError("camera name must be an ASCII USD identifier")
        _vector(self.position_m, 3, "lens position")
        self.usd_rotation()
        if not 0 < self.horizontal_fov_deg < 180:
            raise ValueError("horizontal FOV must be between 0 and 180 degrees")
        if len(self.resolution) != 2 or any(not isinstance(v, Integral) or v <= 0 for v in self.resolution):
            raise ValueError("resolution must be (width, height) in positive integer pixels")

    def usd_rotation(self):
        """Columns are the USD camera's right, up and backward axes in body coordinates."""
        forward = _vector(self.forward, 3, "forward")
        up = _vector(self.up, 3, "up")
        if not np.isclose(np.linalg.norm(forward), 1) or not np.isclose(np.linalg.norm(up), 1):
            raise ValueError("camera forward and up must be unit vectors")
        if not np.isclose(forward @ up, 0, atol=1e-6):
            raise ValueError("camera forward and up must be orthogonal")
        return np.column_stack((np.cross(forward, up), up, -forward))


def _principal_inertia(inertia):
    """Return principal moments and right-handed principal axes in body coordinates."""
    tensor = np.asarray(inertia, dtype=float)
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all() or not np.allclose(tensor, tensor.T):
        raise ValueError("inertia must be a finite symmetric 3x3 tensor about the center of mass")
    moments, axes = np.linalg.eigh(tensor)
    if moments[0] <= 0 or moments[2] > moments[0] + moments[1] + 1e-10 * moments[2]:
        raise ValueError("principal moments must be positive and satisfy the triangle inequality")
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return moments, axes


@dataclass(frozen=True)
class VehicleState:
    """Body-origin world pose (scalar-first quaternion), and world velocities at the COM."""

    position_m: np.ndarray
    orientation_wxyz: np.ndarray
    linear_velocity_world_m_s: np.ndarray
    angular_velocity_world_rad_s: np.ndarray


class FramesNotReady(RuntimeError):
    """Render again before requesting the next synchronized set of camera images."""


class UnderwaterVehicle:
    """Single rigid body in an SI stage, with cameras and a caller-supplied dynamics model.

    The geometry USD must have a default prim, a body-aligned model origin and metre units.
    Its visual subtree should contain no dynamics. The caller owns the simulation clock
    and supplies the combined force and torque about the COM at every physics step.
    """

    def __init__(
        self, prim_path, asset_path, cameras, mass_kg, center_of_mass_m, inertia_kg_m2,
        position_m=(0, 0, 0), orientation_wxyz=(1, 0, 0, 0),
        collision_size_m=None, collision_center_m=(0, 0, 0),
    ):
        from isaacsim.core.prims import RigidPrim
        from isaacsim.core.utils.rotations import rot_matrix_to_quat
        from isaacsim.core.utils.stage import get_current_stage
        from isaacsim.oceansim.sensors.UW_Camera import UW_Camera
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

        cameras = list(cameras)
        if len({cam.name for cam in cameras}) != len(cameras):
            raise ValueError("camera names must be unique within a vehicle")
        if not np.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("mass_kg must be positive")
        path = Sdf.Path(prim_path)
        if not path.IsAbsolutePath() or not path.IsPrimPath():
            raise ValueError("prim_path must be an absolute USD prim path")
        position = _vector(position_m, 3, "position")
        orientation = _vector(orientation_wxyz, 4, "orientation")
        if not np.isclose(np.linalg.norm(orientation), 1):
            raise ValueError("orientation_wxyz must be a unit quaternion")
        self._com = _vector(center_of_mass_m, 3, "center of mass")
        moments, axes = _principal_inertia(inertia_kg_m2)
        if collision_size_m is not None:
            size = _vector(collision_size_m, 3, "collision size")
            if np.any(size <= 0):
                raise ValueError("collision box sides must be positive")
            offset = _vector(collision_center_m, 3, "collision center")

        stage = get_current_stage()
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1):
            raise ValueError("set stage_units_in_meters=1 when creating the World")
        if stage.GetPrimAtPath(prim_path):
            raise ValueError(f"vehicle prim already exists at {prim_path}")
        asset = Usd.Stage.Open(os.fspath(asset_path))
        if not asset or not asset.GetDefaultPrim():
            raise ValueError(f"vehicle USD requires a default prim: {asset_path}")
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(asset), 1):
            raise ValueError("vehicle geometry must be authored in metres")
        if UsdGeom.GetStageUpAxis(asset) != UsdGeom.GetStageUpAxis(stage):
            raise ValueError("vehicle USD and World must use the same up axis")

        self._cameras = {}
        self._initialized = False
        self.last_frame_id = None
        root = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
        try:
            visual = stage.OverridePrim(prim_path + "/Visual")
            visual.GetReferences().AddReference(asset.GetRootLayer().identifier)
            UsdPhysics.RigidBodyAPI.Apply(root)
            mass = UsdPhysics.MassAPI.Apply(root)
            mass.CreateMassAttr(float(mass_kg))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*self._com))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
            q = rot_matrix_to_quat(axes)
            mass.CreatePrincipalAxesAttr(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
            physx = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
            physx.CreateLinearDampingAttr(0.0)
            physx.CreateAngularDampingAttr(0.0)
            if collision_size_m is not None:
                collider = UsdGeom.Cube.Define(stage, prim_path + "/Collision")
                collider.CreateSizeAttr(1.0)
                collider.AddTranslateOp().Set(Gf.Vec3d(*offset))
                collider.AddScaleOp().Set(Gf.Vec3f(*size))
                collider.MakeInvisible()
                UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            self._body = RigidPrim(
                prim_paths_expr=prim_path,
                positions=position[None, :],
                orientations=orientation[None, :],
                prepare_contact_sensors=False,
            )
            for mount in cameras:
                path = f"{prim_path}/Cameras/{mount.name}"
                camera = UW_Camera(path, name=mount.name, resolution=tuple(mount.resolution))
                camera.set_local_pose(
                    translation=np.asarray(mount.position_m),
                    orientation=rot_matrix_to_quat(mount.usd_rotation()),
                    camera_axes="usd",
                )
                focal = camera.get_horizontal_aperture() / (2 * np.tan(np.deg2rad(mount.horizontal_fov_deg) / 2))
                camera.set_focal_length(focal)
                camera.set_clipping_range(near_distance=0.001)
                self._cameras[mount.name] = camera
        except Exception:
            stage.RemovePrim(prim_path)
            raise

    def initialize(self):
        """Call after World.reset(), with a running timeline and the NumPy backend."""
        self._body.initialize()
        if not self._body.is_physics_handle_valid():
            raise RuntimeError("vehicle physics view is unavailable; reset and play the World first")
        self.last_frame_id = None
        if not self._initialized:
            for cam in self._cameras.values():
                cam.initialize(viewport=False)
            self._initialized = True

    def state(self):
        positions, orientations = self._body.get_world_poses()
        velocities = self._body.get_velocities()[0]
        return VehicleState(positions[0], orientations[0], velocities[:3], velocities[3:])

    def set_state(
        self, position_m, orientation_wxyz=(1, 0, 0, 0),
        linear_velocity_world_m_s=(0, 0, 0), angular_velocity_world_rad_s=(0, 0, 0),
    ):
        """Set the body-origin pose and COM velocities between steps, e.g. after World.reset()."""
        if not self._initialized:
            raise RuntimeError("initialize vehicle before setting its state")
        position = _vector(position_m, 3, "position")
        orientation = _vector(orientation_wxyz, 4, "orientation")
        if not np.isclose(np.linalg.norm(orientation), 1):
            raise ValueError("orientation_wxyz must be a unit quaternion")
        linear = _vector(linear_velocity_world_m_s, 3, "linear velocity")
        angular = _vector(angular_velocity_world_rad_s, 3, "angular velocity")
        self._body.set_world_poses(positions=position[None, :], orientations=orientation[None, :])
        self._body.set_velocities(np.concatenate((linear, angular))[None, :])

    def apply_body_wrench(self, force_body_n, torque_body_nm):
        """Apply this step's force at the COM and torque about the COM, both in body axes."""
        from isaacsim.core.utils.rotations import quat_to_rot_matrix

        force = _vector(force_body_n, 3, "body force")
        torque = _vector(torque_body_nm, 3, "body torque")
        positions, orientations = self._body.get_world_poses()
        rotation = quat_to_rot_matrix(orientations[0])
        self._body.apply_forces_and_torques_at_pos(
            forces=np.asarray([rotation @ force], dtype=np.float32),
            torques=np.asarray([rotation @ torque], dtype=np.float32),
            positions=np.asarray([positions[0] + rotation @ self._com], dtype=np.float32),
            is_global=True,
        )

    def capture_rgb(self):
        """Read one fresh underwater RGB frame per camera without advancing simulation time."""
        if not self._initialized:
            raise RuntimeError("initialize vehicle before capturing images")
        if not self._cameras:
            return {}
        stamps = {cam.reference_time() for cam in self._cameras.values()}
        if None in stamps or len(stamps) != 1:
            raise FramesNotReady("waiting for matching render-product timestamps")
        stamp = stamps.pop()
        if stamp == self.last_frame_id:
            raise FramesNotReady("no new camera frame")
        frames = {}
        for name, cam in self._cameras.items():
            rgba = cam.render()
            if rgba is None:
                raise FramesNotReady(f"waiting for {name} color and depth")
            frames[name] = np.ascontiguousarray(rgba[:, :, :3])
        self.last_frame_id = stamp
        return frames

    def close(self):
        """Release the vehicle's camera render products before closing the simulation."""
        for camera in self._cameras.values():
            if self._initialized:
                camera.close()
            camera.pause()
            camera.destroy()
        self._cameras.clear()
        self._initialized = False
