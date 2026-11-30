"""Independently check motion records, image files and, optionally, the default stereo target."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from r4_state import initial_state, require_state


def check(run_dir, check_targets=False):
    data = json.loads((run_dir / "run.json").read_text())
    with Image.open(run_dir / data["overview"]) as overview:
        if overview.size != (960, 720) or overview.mode != "RGB":
            raise ValueError("missing RGB external inspection view at the expected resolution")
    motion = [json.loads(line) for line in (run_dir / data["motion"]).read_text().splitlines()]
    if [s["step"] for s in motion] != list(range(data["steps"] + 1)):
        raise ValueError("missing or out-of-order physics steps")
    requested = initial_state(data["commanded_initial"]["position_m"])
    require_state(data["initial"], requested, "initial state")
    require_state(motion[0], requested, "motion sample zero")
    require_state(data["final"], motion[-1], "final state")
    if data["physics_index_at_end"] - data["physics_index_at_start"] != data["steps"]:
        raise ValueError("physics advanced outside the commanded steps")
    for state in motion:
        for field in ("position_m", "orientation_wxyz", "linear_velocity_world_m_s", "angular_velocity_world_rad_s"):
            if not np.isfinite(state[field]).all():
                raise ValueError(f"non-finite {field} at {state['step']}")
        if abs(np.linalg.norm(state["orientation_wxyz"]) - 1) > 0.001:
            raise ValueError(f"invalid orientation at {state['step']}")
    mounts = {c["name"]: c for c in data["cameras"]}
    if len(mounts) != 4 or data["frames"][0]["step"] != 0 or data["frames"][-1]["step"] != data["steps"]:
        raise ValueError("four cameras and initial/final frame sets are required")
    ids = [tuple(item["render_frame_id"]) for item in data["frames"]]
    if len(ids) != len(set(ids)):
        raise ValueError("camera frame reused across distinct physics poses")
    first_images = {}
    for capture in data["frames"]:
        if set(capture["images"]) != set(mounts):
            raise ValueError(f"incomplete image set at step {capture['step']}")
        for camera, filename in capture["images"].items():
            with Image.open(run_dir / filename) as image:
                if image.mode != "RGB" or tuple(image.size) != tuple(mounts[camera]["resolution"]):
                    raise ValueError(f"incorrect color channels or dimensions: {filename}")
                if capture["step"] == 0:
                    first_images[camera] = np.asarray(image).copy()

    delta = np.asarray(motion[-1]["position_m"]) - motion[0]["position_m"]
    result = {"physics_steps": data["steps"], "synchronized_sets": len(ids),
              "displacement_world_m": delta.tolist(), "verified_camera_names": sorted(mounts)}
    if check_targets:
        if data["scene"] != "calibration targets":
            raise ValueError("target checks require the built-in calibration scene")
        expected_channel = {"camera_stereo_port": 0, "camera_stereo_starboard": 0,
                            "camera_down": 1, "camera_up": 2}
        for camera, image in first_images.items():
            if np.ptp(image, axis=(0, 1)).max() < 8:
                raise ValueError(f"no visible calibration pattern in {camera}")
            height, width = image.shape[:2]
            middle = image[height//4:3*height//4, width//4:3*width//4]
            color = np.median(middle, axis=(0, 1))
            if int(np.argmax(color)) != expected_channel[camera]:
                raise ValueError(f"{camera} does not see its expected target color: {color}")
        if any(np.array_equal(first_images[a], first_images[b]) for a in mounts for b in mounts if a < b):
            raise ValueError("a camera returned an identical initial image to another mount")
        left_name = "camera_stereo_port"
        left = first_images[left_name].astype(float)
        right = first_images["camera_stereo_starboard"].astype(float)
        height, width = left.shape[:2]
        baseline = np.linalg.norm(np.array(mounts[left_name]["position_m"]) - mounts["camera_stereo_starboard"]["position_m"])
        focal_px = width / (2 * np.tan(np.radians(mounts[left_name]["horizontal_fov_deg"]) / 2))
        # Front board's marker faces are near x=1.27 m relative to the start.
        expected_px = baseline * focal_px / (1.27 - mounts[left_name]["position_m"][0])
        max_shift = max(3, int(2.5 * expected_px))
        x0, x1 = max_shift, width - max_shift
        rows = slice(height // 6, height * 5 // 6)
        shifts = range(-max_shift, max_shift + 1)
        errors = [np.mean(np.abs(left[rows, x0:x1] - right[rows, x0-d:x1-d])) for d in shifts]
        disparity = shifts[int(np.argmin(errors))]
        if abs(disparity - expected_px) > max(2.0, 0.25 * expected_px):
            raise ValueError(f"stereo target disparity {disparity}px, expected around {expected_px:.2f}px")
        result["stereo_disparity_px"] = disparity
        result["expected_disparity_px"] = expected_px
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--targets", action="store_true", help="also validate default calibration imagery")
    args = parser.parse_args()
    print(json.dumps(check(args.run_dir, args.targets), indent=2))
