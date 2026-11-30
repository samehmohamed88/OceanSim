"""R4 vehicle configuration in metres, kilograms, seconds and model-body axes."""

import json
from pathlib import Path

import numpy as np
from r4sim import thrust


CAMERAS = ("camera-stereo-port", "camera-stereo-starboard", "camera-down", "camera-up")


def read_description(path):
    desc = json.loads(Path(path).read_text())
    if desc["schema"] != "r4-sim-description/1":
        raise ValueError("expected r4-sim-description/1")
    names = [camera["name"] for camera in desc["cameras"]]
    if sorted(names) != sorted(CAMERAS):
        raise ValueError(f"expected exactly the four R4 camera mounts, got {names}")
    return desc


def camera_mounts(desc, resolution):
    """Use the exterior face of each port and the descriptor's in-water pinhole FOV."""
    width, height = resolution
    aspect = desc["picture"]["shape_wide_to_narrow"]
    if min(width, height) <= 0 or width * aspect[1] != height * aspect[0]:
        raise ValueError(f"camera resolution must have the configured {aspect[0]}:{aspect[1]} aspect")
    hfov = desc["picture"]["angles_for_a_simulator_deg"]["in_water"]["wide"]
    mounts = []
    for camera in desc["cameras"]:
        forward = np.array(camera["viewing_direction"], dtype=float)
        port_exit = max(part["leaves_m"] for part in camera["looks_through"])
        position = np.array(camera["lens_front_m"]) + (port_exit + 0.0001) * forward
        mounts.append(dict(
            name=camera["name"].replace("-", "_"), position_m=position.tolist(),
            forward=forward.tolist(), up=camera["picture_narrow_side_direction"],
            horizontal_fov_deg=hfov, resolution=tuple(resolution),
        ))
    return mounts


def rotation_matrix(q):
    """Body-to-world rotation matrix for a unit scalar-first quaternion."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    s, xyz = q[0], q[1:]
    x, y, z = xyz
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (s * skew + skew @ skew)


def drag_coefficients(size, density, cd):
    """Assumed box drag; integrate face pressure for pure rotation about each axis."""
    if cd < 0 or not np.isfinite(cd):
        raise ValueError("drag coefficient must be finite and nonnegative")
    length = np.asarray(size, dtype=float)
    a, b = np.roll(length, 1), np.roll(length, 2)
    scale = 0.5 * density * cd
    return scale * a * b, scale * length * (a**4 + b**4) / 32


class R4Model:
    def __init__(self, desc, cd=1.0, translational_drag=None, rotational_drag=None):
        self.desc = desc
        self.mass, self.inertia, self.cg = thrust.body_of(desc)
        self.ids = [t["id"] for t in thrust.enabled_thrusters(desc)]
        water = desc["water"]
        self.gravity = water["gravity_m_per_s2"]["value"]
        rho = water["density_kg_per_m3"]["value"]
        self.buoyancy_n = self.gravity * rho * water["displaced_volume_m3"]["value"]
        self.cb = np.asarray(water["centre_of_buoyancy_m"]["value"])
        bounds = desc["bounds"]["without_the_hand_markers_and_the_group_not_fitted_yet"]
        self.size = np.asarray(bounds["size_m"])
        self.center = (np.array(bounds["min_m"]) + bounds["max_m"]) / 2
        self.translation_drag, self.rotation_drag = drag_coefficients(self.size, rho, cd)
        if translational_drag is not None:
            self.translation_drag = np.asarray(translational_drag, dtype=float)
        if rotational_drag is not None:
            self.rotation_drag = np.asarray(rotational_drag, dtype=float)
        for coefficients in (self.translation_drag, self.rotation_drag):
            if coefficients.shape != (3,) or not np.all(np.isfinite(coefficients) & (coefficients >= 0)):
                raise ValueError("drag requires three finite, nonnegative coefficients per vector")

    def command_vector(self, commands):
        unknown = set(commands) - set(self.ids)
        if unknown:
            raise ValueError(f"commands for disabled or unknown motors {sorted(unknown)}; active motors {self.ids}")
        values = np.array([commands.get(name, 0.0) for name in self.ids], dtype=float)
        if not np.all(np.isfinite(values) & (np.abs(values) <= 1)):
            raise ValueError("thruster commands must be finite and in [-1,1]")
        return values

    def default_commands(self):
        # Drive the available horizontal pair(s) together and partially offset the model's wet weight.
        return {name: 0.5 if name in ("T5", "T6") else 0.3 for name in self.ids}

    def forces(self, state, commands):
        """Forces about CG in model axes. PhysX independently applies gravity at CG."""
        forces_n = thrust.forces_from_commands(self.desc, commands)
        motor_wrench = thrust.wrench(self.desc, forces_n)
        world_to_body = rotation_matrix(state.orientation_wxyz).T
        buoyancy = world_to_body @ [0.0, 0.0, self.buoyancy_n]
        velocity = world_to_body @ state.linear_velocity_world_m_s
        omega = world_to_body @ state.angular_velocity_world_rad_s
        drag_force = -self.translation_drag * np.abs(velocity) * velocity
        drag_torque = -self.rotation_drag * np.abs(omega) * omega
        force = motor_wrench[:3] + buoyancy + drag_force
        torque = motor_wrench[3:] + np.cross(self.cb - self.cg, buoyancy) + drag_torque
        return force, torque, forces_n
