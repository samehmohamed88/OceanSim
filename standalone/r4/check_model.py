"""Check the R4 adapter against its input description and the project's thrust implementation."""
import argparse
import sys
from types import SimpleNamespace

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--description", required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.model_root)
    from r4_model import R4Model, camera_mounts, read_description, rotation_matrix
    from r4sim import thrust

    desc = read_description(args.description)
    model = R4Model(desc)
    inert = SimpleNamespace(orientation_wxyz=[1., 0., 0., 0.], linear_velocity_world_m_s=np.zeros(3),
                            angular_velocity_world_rad_s=np.zeros(3))
    zero = model.command_vector({})
    force_at_rest, moment_at_rest, _ = model.forces(inert, zero)
    np.testing.assert_allclose(force_at_rest - [0, 0, model.mass * model.gravity],
                               [0, 0, desc["water"]["net_buoyancy_N"]["value"]], atol=0.0001)
    for name in model.ids:
        for value in (-0.6, 1.0):
            cmd = model.command_vector({name: value})
            force, moment, per_motor = model.forces(inert, cmd)
            np.testing.assert_allclose(np.r_[force - force_at_rest, moment - moment_at_rest],
                                       thrust.wrench(desc, thrust.forces_from_commands(desc, cmd)), atol=1e-12)
            assert np.count_nonzero(per_motor) == 1
    tilted = SimpleNamespace(orientation_wxyz=[0.5, 0.5, 0.5, 0.5], linear_velocity_world_m_s=[0.7, -0.3, 0.5],
                             angular_velocity_world_rad_s=[-0.2, 0.15, 0.3])
    undamped = R4Model(desc, cd=0)
    force_dragged, moment_dragged, _ = model.forces(tilted, zero)
    force, moment, _ = undamped.forces(tilted, zero)
    rotation = rotation_matrix(tilted.orientation_wxyz)
    np.testing.assert_allclose(rotation @ force, [0, 0, model.buoyancy_n], atol=1e-9)
    np.testing.assert_allclose(moment, np.cross(model.cb - model.cg, force), atol=1e-9)
    assert np.dot(rotation @ (force_dragged-force), tilted.linear_velocity_world_m_s) < 0
    assert np.dot(rotation @ (moment_dragged-moment), tilted.angular_velocity_world_rad_s) < 0
    mounts = camera_mounts(desc, (640, 480))
    positions = {m["name"]: np.array(m["position_m"]) for m in mounts}
    np.testing.assert_allclose(np.linalg.norm(positions["camera_stereo_port"] - positions["camera_stereo_starboard"]),
                               desc["camera_notes"]["stereo_baseline_m"])
    for optics, mount in zip(desc["cameras"], mounts):
        offset = np.array(mount["position_m"]) - optics["lens_front_m"]
        assert np.dot(offset, mount["forward"]) > max(row["leaves_m"] for row in optics["looks_through"])
        np.testing.assert_allclose(np.dot(mount["forward"], mount["up"]), 0)
    print(f"{model.ids}: checked all isolated forward/reverse forces, hydrostatics, drag and four cameras")


if __name__ == "__main__":
    main()
