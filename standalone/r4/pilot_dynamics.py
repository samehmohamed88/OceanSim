"""Map live velocity requests to the enabled R4 thrusters."""

from copy import copy

import numpy as np
from r4sim import thrust

from r4_model import rotation_matrix


class PilotController:
    """Control horizontal velocity, depth, bank and yaw using the R4 force model."""

    def __init__(self, model, level_trim=False, height_limits=None):
        self.model = copy(model)
        self.height_limits = None
        if height_limits is not None:
            low, high = map(float, height_limits)
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("Pilot height limits require increasing, finite center-of-mass heights in metres.")
            self.height_limits = (low, high)
        self.robot_axes = thrust.robot_axes(model.desc)
        allocation, ids = thrust.allocation_matrix(model.desc)
        if ids != model.ids:
            raise ValueError("Thruster order differs from the R4 model.")
        # Pitch cannot be independently commanded. Allocate the other five
        # wrench components, keeping moments about the descriptor's actual CG.
        controlled = allocation[[0, 1, 2, 3, 5]]
        self.has_independent_sway = np.linalg.matrix_rank(controlled) == 5
        # With just the T3/T4 horizontal pair, a yaw moment necessarily brings
        # a side force. Preserve heading control and omit independent strafing.
        columns = [0, 1, 2, 3, 4] if self.has_independent_sway else [0, 2, 3, 4]
        self.mixer = np.zeros((len(ids), 5))
        self.mixer[:, columns] = np.linalg.pinv(controlled[columns])
        self.pitch_arm = (allocation[4] @ self.mixer)[0]
        ones = np.ones(len(ids))
        self.forward_limit = thrust.forces_from_commands(model.desc, ones)
        self.reverse_limit = -thrust.forces_from_commands(model.desc, -ones)
        self.wet_weight = model.mass * model.gravity - model.buoyancy_n
        self.trim_offset_m = np.zeros(3)
        if level_trim:
            # Illustrate a fore/aft trim adjustment, retaining mass, displacement
            # and all motor mounts. Solve for a buoyancy line of action that
            # balances the actual motors' pitch moment at stationary level hover.
            hydro = np.cross(model.cb - model.cg, [0, 0, model.buoyancy_n])
            hover_forces = self.mixer @ [0, 0, self.wet_weight, -hydro[0], 0]
            self.trim_offset_m[0] = (allocation[4] @ hover_forces + hydro[1]) / model.buoyancy_n
            self.model.cb = model.cb + self.trim_offset_m
        self.reset()

    def reset(self, state=None):
        """Hold the supplied center-of-mass height or latch it on the next tick."""
        self.height = None
        if state is not None:
            up_body = rotation_matrix(state.orientation_wxyz)[2]
            self.height = state.position_m[2] + up_body @ self.model.cg

    def commands(self, state, axes, dt):
        """Return normalized motor commands for (forward, port, up, turn left)."""
        surge, sway, heave, yaw = np.clip(axes, -1, 1)
        if not self.has_independent_sway:
            sway = 0
        model = self.model
        rotation = rotation_matrix(state.orientation_wxyz)
        up_body = rotation[2]
        velocity = np.asarray(state.linear_velocity_world_m_s)
        omega = rotation.T @ state.angular_velocity_world_rad_s
        height = state.position_m[2] + up_body @ model.cg
        if self.height is None:
            self.height = height
        climb = 0.16 * heave
        if self.height_limits is not None:
            low, high = self.height_limits
            # Slow the commanded motion as the COM approaches a configured
            # operating boundary. Contacts and overshoot are resolved by PhysX.
            climb = np.clip(climb, -2 * max(0, height - low), 2 * max(0, high - height))
        # Bound accumulated depth error if the hull rests against the structure.
        self.height = np.clip(self.height + climb * dt, height - 0.22, height + 0.22)
        if self.height_limits is not None:
            self.height = np.clip(self.height, *self.height_limits)

        # The projected port vector gives a horizontal heading even when the nose
        # pitches up. Positive surge and sway follow the configured robot axes.
        port = (rotation @ self.robot_axes[1])[:2]
        port = port / max(np.linalg.norm(port), 1e-8)
        forward = np.array([port[1], -port[0]])
        planar = (surge * forward + sway * port) / max(1, np.hypot(surge, sway))
        target_velocity = np.r_[0.22 * planar, climb + 1.7 * (self.height - height)]
        acceleration = np.clip(2.0 * (target_velocity - velocity), -0.6, 0.6)
        motor_force = rotation.T @ (model.mass * acceleration) + self.wet_weight * up_body
        body_target = rotation.T @ target_velocity
        motor_force += model.translation_drag * np.abs(body_target) * body_target

        # Roll and yaw have actuator authority. Dampen pitch rate with a bounded
        # surge correction using the measured motor lever arm, so any associated
        # longitudinal motion also follows from the physical motor forces.
        target_omega = 0.65 * yaw * up_body
        rate_error = target_omega - omega
        if abs(self.pitch_arm) > 1e-4:
            motor_force[0] += np.clip(0.65 * rate_error[1] / self.pitch_arm, -6, 6)
        hydro_torque = np.cross(model.cb - model.cg, up_body * model.buoyancy_n)
        roll_torque = -1.25 * up_body[1] + 0.52 * rate_error[0] - hydro_torque[0]
        yaw_torque = 0.85 * rate_error[2] - hydro_torque[2]
        yaw_torque += model.rotation_drag[2] * abs(target_omega[2]) * target_omega[2]
        forces = self.mixer @ np.r_[motor_force, roll_torque, yaw_torque]
        limits = np.where(forces >= 0, self.forward_limit, self.reverse_limit)
        return np.clip(forces / limits, -1, 1)
