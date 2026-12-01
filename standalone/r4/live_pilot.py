"""Interactive R4 physics, chase view and synchronized underwater camera feeds."""

import json
import time
import zlib

import numpy as np


def make_chase_view(stage, center):
    from inspection import inspection_view
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, UsdGeom

    # The camera follows the simulated rigid body through its USD parent. Keeping
    # its local pose editable also allows ordinary viewport camera navigation.
    camera = UsdGeom.Camera.Define(stage, "/World/R4/PilotView")
    aperture = camera.GetHorizontalApertureAttr().Get()
    camera.GetFocalLengthAttr().Set(float(aperture / (2 * np.tan(np.deg2rad(48) / 2))))
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 500))
    eye, target = inspection_view((0, 0, 0), center, wide=True)
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))

    def frame():
        camera.MakeMatrixXform().Set(transform.GetInverse())
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = camera.GetPath()

    frame()
    return frame


def run_live(app, args, model, mounts, stop_requested):
    from pilot_dynamics import PilotController
    from pilot_ui import PilotUI
    from r4_state import initial_state
    from run_r4 import prepare_vehicle

    render_dt = max(1, round(args.hz / 30)) / args.hz
    world, vehicle, FramesNotReady = prepare_vehicle(args, model, mounts, rendering_dt=render_dt)
    import carb.settings

    controller = PilotController(model, level_trim=args.level_trim, height_limits=args.pilot_height_limits)
    initial = initial_state(args.start_position)
    settings = carb.settings.get_settings()
    grid_key = "/app/viewport/grid/enabled"
    previous_grid = settings.get(grid_key)
    if args.scene:
        settings.set_bool(grid_key, False)
    frame = make_chase_view(world.stage, model.center)
    ui = PilotUI()
    ui.set_status("Starting four underwater cameras…")
    # Author cameras and timeline settings before acquiring native PhysX views.
    world.reset()
    vehicle.initialize()
    vehicle.set_state(**initial)
    controller.reset()
    callback_name = "r4_live_thrusters"
    stage = world.stage
    bound_view = world.physics_sim_view
    body_ready = True
    recovery_step = None
    callback_error = None
    physics_steps = 0
    applied_axes = (0.0, 0.0, 0.0, 0.0)
    capture_count = 0
    logged_axes = None
    last_log = last_status = 0.0
    last_capture = time.monotonic()
    trim_text = "Level trim on" if args.level_trim else "As-built trim"
    print(f"R4 live starting. {trim_text}; buoyancy-center offset in body metres: "
          f"{controller.trim_offset_m}", flush=True)

    def binding_is_current():
        # Native Stop invalidates this tensor view even if Stop and Play happen
        # in a single Kit update. A newly playing world can already have a new view.
        return bound_view is not None and bound_view is world.physics_sim_view and bound_view.is_valid

    def apply_thrusters(dt):
        nonlocal physics_steps, callback_error, applied_axes
        if not body_ready or callback_error is not None or not binding_is_current():
            return
        try:
            state = vehicle.state()
            applied_axes = tuple(float(value) for value in ui.axes())
            commands = controller.commands(state, applied_axes, dt)
            force, torque, _ = controller.model.forces(state, commands)
            vehicle.apply_body_wrench(force, torque)
            physics_steps += 1
        except Exception as error:
            # Kit swallows callback exceptions. Propagate through the main loop.
            callback_error = error

    world.add_physics_callback(callback_name, apply_thrusters)
    try:
        while app.is_running() and not stop_requested():
            started = time.monotonic()
            # Kit advances its own timeline in this render. The pre-step callback
            # applies exactly one wrench for each actual PhysX substep.
            world.step(render=True)
            if callback_error is not None:
                raise callback_error

            reset = ui.take_reset()
            if reset and not world.is_playing():
                world.play()
            if ui.take_frame():
                frame()
            if world.is_playing():
                if not body_ready or not binding_is_current():
                    # A native Stop + Play invalidates all PhysX tensor handles.
                    if world.stage != stage:
                        raise RuntimeError("The live R4 stage was replaced during the session")
                    body_ready = False
                    current = world.physics_sim_view
                    if current is not None and not current.is_valid:
                        # initialize_physics() only creates a view when none exists.
                        # Explicitly retire the stale view on Isaac 6. Older SDKs
                        # retire it as part of a normal hard reset.
                        from isaacsim.core.simulation_manager import SimulationManager
                        if recovery_step is not None:
                            raise RuntimeError("PhysX invalidated the rebuilt R4 view before a live frame")
                        recovery_step = physics_steps
                        if hasattr(SimulationManager, "invalidate_physics"):
                            SimulationManager.invalidate_physics()
                        else:
                            world.reset()
                    world.initialize_physics()
                    bound_view = world.physics_sim_view
                    if bound_view is None or not bound_view.is_valid:
                        raise RuntimeError("The playing R4 stage has no valid physics tensor view")
                    vehicle.initialize()
                    if not world.physics_callback_exists(callback_name):
                        world.add_physics_callback(callback_name, apply_thrusters)
                    body_ready = True
                    reset = True
                if reset:
                    vehicle.set_state(**initial)
                    ui.clear_input()
                    controller.reset()
                    frame()
                    logged_axes = None
                    print("R4 live Home restored the starting pose.", flush=True)
                if ui.take_brake():
                    ui.clear_input()
                    controller.reset()
                now = time.monotonic()
                try:
                    images = vehicle.capture_rgb()
                except FramesNotReady as error:
                    if now - last_capture > 3:
                        ui.set_status(f"Waiting for four cameras · {error}")
                else:
                    last_capture = now
                    if recovery_step is not None and physics_steps > recovery_step:
                        recovery_step = None
                    capture_count += 1
                    ui.update_frames(images)
                    if capture_count == 1:
                        print("R4 live ready: four synchronized underwater cameras.", flush=True)
                    if applied_axes != logged_axes or now - last_log >= (5 if any(applied_axes) else 30):
                        state = vehicle.state()
                        sample = {
                            "step": physics_steps, "frame": capture_count, "stamp": vehicle.last_frame_id,
                            "axes": applied_axes, "position_m": state.position_m.round(4).tolist(),
                            "orientation_wxyz": state.orientation_wxyz.round(4).tolist(),
                            "camera_crc": {name: f"{zlib.crc32(rgb[::16, ::16].tobytes()):08x}"
                                           for name, rgb in images.items()},
                        }
                        print("R4 live sample " + json.dumps(sample), flush=True)
                        last_log, logged_axes = now, applied_axes
                    if now - last_status >= 0.25:
                        ui.set_status(f"Live · Four cameras · Frame {capture_count} · {trim_text}")
                        last_status = now
            else:
                body_ready = body_ready and not world.is_stopped()
                ui.clear_input()
                controller.reset()
                ui.set_status("Paused · Press Isaac Play to drive")
                last_capture = time.monotonic()
            # Standalone experiences may leave Kit's wall-clock limiter disabled.
            time.sleep(max(0.0, started + render_dt - time.monotonic()))
    finally:
        if world.physics_callback_exists(callback_name):
            world.remove_physics_callback(callback_name)
        ui.close()
        vehicle.close()
        if args.scene and previous_grid is not None:
            settings.set_bool(grid_key, previous_grid)
