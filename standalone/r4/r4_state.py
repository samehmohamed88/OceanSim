"""State invariants for camera-only renders and the experiment's requested start."""

import numpy as np


def initial_state(position):
    return {"position_m": list(position), "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            "linear_velocity_world_m_s": [0.0] * 3, "angular_velocity_world_rad_s": [0.0] * 3}


def state_record(state):
    return {
        "position_m": state.position_m.tolist(),
        "orientation_wxyz": state.orientation_wxyz.tolist(),
        "linear_velocity_world_m_s": state.linear_velocity_world_m_s.tolist(),
        "angular_velocity_world_rad_s": state.angular_velocity_world_rad_s.tolist(),
    }


def require_state(actual, expected, when):
    for field in ("position_m", "orientation_wxyz", "linear_velocity_world_m_s", "angular_velocity_world_rad_s"):
        a, b = np.array(actual[field]), np.array(expected[field])
        if field == "orientation_wxyz" and np.dot(a, b) < 0:
            a = -a  # Equivalent signs of a unit quaternion.
        if a.shape != b.shape or not np.allclose(a, b, atol=2e-6, rtol=1e-7):
            raise RuntimeError(f"{when}: {field} is {a}, expected {b}")


def held_renderer(world, vehicle):
    """Return a render-only call that asserts the pose, velocities and physics index stay fixed."""
    pose = state_record(vehicle.state())
    index = world.current_time_step_index

    def render():
        world.render()
        if world.current_time_step_index != index:
            raise RuntimeError("a render-only update advanced the physics clock")
        require_state(state_record(vehicle.state()), pose, "render-only update")

    return render
