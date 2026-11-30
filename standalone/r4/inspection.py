"""External render and interactive review of a recorded two-box R4 run."""

import json
import time

import numpy as np


def inspection_view(position, center):
    target = np.asarray(position, dtype=float) + center
    eye = target + np.array([0.62, -0.74, 0.44])
    return eye, target


def save_overview(render_frozen, position, center, path):
    from isaacsim.core.utils.rotations import rot_matrix_to_quat
    from isaacsim.sensors.camera import Camera
    from PIL import Image

    eye, target = inspection_view(position, center)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.column_stack((right, np.cross(right, forward), -forward))
    camera = Camera("/World/InspectionCamera", name="inspection_camera", resolution=(960, 720))
    camera.set_world_pose(position=eye, orientation=rot_matrix_to_quat(rotation), camera_axes="usd")
    camera.set_focal_length(camera.get_horizontal_aperture() / (2 * np.tan(np.deg2rad(36) / 2)))
    camera.set_clipping_range(near_distance=0.005)
    camera.initialize()
    try:
        for _ in range(120):
            render_frozen()
            rgba = camera.get_rgba(device="cpu")
            if rgba is not None and rgba.shape == (720, 960, 4) and np.ptp(rgba[:, :, :3], axis=(0, 1)).max() > 2:
                Image.fromarray(np.ascontiguousarray(rgba[:, :, :3])).save(path)
                return
        raise RuntimeError("the overview camera did not produce a lit color frame")
    finally:
        camera.destroy()


def inspect_run(app, args, recorded, add_environment, stop_requested):
    import omni.kit.app
    import omni.timeline
    import omni.ui as ui
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom

    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate("isaacsim.core.utils", True)
    from isaacsim.core.utils.viewports import set_camera_view

    # A streaming experience can advance its physics clock on app.update().
    # This stage contains visual CAD only. Every displayed pose and camera set
    # comes from the recording made in the independent headless process.
    omni.timeline.get_timeline_interface().stop()
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        omni.usd.get_context().new_stage()
        stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    add_environment(stage, args.scene, recorded["commanded_initial"]["position_m"])
    root = UsdGeom.Xform.Define(stage, "/World/R4")
    translate = root.AddTranslateOp()
    orient = root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    stage.OverridePrim("/World/R4/Visual").GetReferences().AddReference(str(args.asset.resolve()))
    bounds = json.loads(args.description.read_text())["bounds"]["without_the_hand_markers_and_the_group_not_fitted_yet"]
    center = (np.asarray(bounds["min_m"]) + bounds["max_m"]) / 2
    trajectory = [json.loads(line) for line in (args.replay / recorded["motion"]).read_text().splitlines()]
    steps, hz = recorded["steps"], recorded["physics_hz"]
    last_step = steps

    def set_pose(step):
        row = trajectory[step]
        translate.Set(Gf.Vec3d(*row["position_m"]))
        w, x, y, z = row["orientation_wxyz"]
        orient.Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))

    set_pose(steps)
    view = ui.Window("R4 inspection", width=480, height=410)
    providers = {}
    label = None
    keyframes = {f["step"]: f for f in recorded["frames"]}
    replay = {"start": None, "exit": False}
    latest_images = {}

    def show_current_images(step):
        capture = keyframes.get(step)
        if capture is None:
            return
        for camera, filename in capture["images"].items():
            with Image.open(args.replay / filename) as img:
                rgba = np.asarray(img.convert("RGBA"))
                latest_images[camera] = rgba
                providers[camera].set_data_array(rgba, [img.width, img.height])

    def frame_vehicle():
        eye, target = inspection_view(trajectory[last_step]["position_m"], center)
        set_camera_view(eye=eye, target=target)

    def replay_motion():
        replay["start"] = time.monotonic()

    def close():
        replay["exit"] = True

    with view.frame:
        with ui.VStack(spacing=4):
            with ui.HStack(height=28):
                ui.Button("Replay recorded run", clicked_fn=replay_motion)
                ui.Button("Frame R4", clicked_fn=frame_vehicle)
                ui.Button("End session", clicked_fn=close)
            label = ui.Label("Final pose", height=20)
            cameras = (("camera_stereo_port", "Stereo port"), ("camera_stereo_starboard", "Stereo starboard"),
                       ("camera_down", "Down"), ("camera_up", "Up"))
            for pair in (cameras[:2], cameras[2:]):
                with ui.HStack(spacing=4):
                    for camera, title in pair:
                        with ui.VStack():
                            ui.Label(title, height=18)
                            provider = ui.ByteImageProvider()
                            providers[camera] = provider
                            ui.ImageWithProvider(provider, fill_policy=ui.FillPolicy.PRESERVE_ASPECT_FIT)
    frame_vehicle()
    show_current_images(steps)
    captured_steps = sorted(keyframes)
    last_image = steps
    print("R4 inspection is ready. Orbit in the viewport or select Replay recorded run.", flush=True)
    try:
        while app.is_running() and not replay["exit"] and not stop_requested():
            if replay["start"] is not None:
                step = min(steps, int((time.monotonic() - replay["start"]) * hz))
                if step != last_step:
                    set_pose(step)
                    image_step = max(n for n in captured_steps if n <= step)
                    if image_step != last_image:
                        show_current_images(image_step)
                        last_image = image_step
                    label.text = f"Pose {step}/{steps}   Camera capture {image_step}"
                    last_step = step
                if step == steps:
                    replay["start"] = None
            app.update()
            # Keep the GUI responsive without re-integrating the recorded motion.
            time.sleep(1 / 60)
    finally:
        view.destroy()
