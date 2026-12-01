"""Drive the R4 live in Isaac Sim or record and replay synchronized underwater images."""

import argparse
import hashlib
import inspect
import ipaddress
import json
import math
import os
import signal
import subprocess
from pathlib import Path
import sys
import time
import traceback


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-root", type=Path, help="directory containing the project's r4sim package")
    parser.add_argument("--description", required=True, type=Path, help="r4-sim-description/1 JSON")
    parser.add_argument("--asset", required=True, type=Path, help="matching Z-up, metre R4 visual USD")
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--output", type=Path, help="record to a new or empty run directory")
    run.add_argument("--replay", type=Path, help="view an existing, verified recording with --view")
    run.add_argument("--pilot", action="store_true", help="drive with a keyboard and watch four live underwater cameras")
    parser.add_argument("--level-trim", action="store_true",
                        help="simulate a fore/aft buoyancy adjustment for level hover during keyboard piloting")
    parser.add_argument("--pilot-height-limits", type=float, nargs=2, metavar=("MIN_Z", "MAX_Z"),
                        help="limit the pilot's commanded center-of-mass height, in world metres")
    parser.add_argument("--scene", type=Path, help="optional Z-up, metre environment USD, in world coordinates")
    parser.add_argument("--start-position", nargs=3, type=float, metavar=("X", "Y", "Z"), default=(0, 0, 0))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--hz", type=int, default=60, help="physics steps per simulated second")
    parser.add_argument("--capture-every", type=int, default=0,
                        help="also save every Nth step; initial and final frames are always saved")
    parser.add_argument("--resolution", nargs=2, type=int, default=(640, 480), metavar=("WIDTH", "HEIGHT"))
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--commands", nargs="+", metavar="ID=VALUE",
                          help="normalized commands for enabled T1..T6. Omitted motors receive zero")
    commands.add_argument("--sequence", type=Path,
                          help='JSON array of {"step":0,"commands":{"T3":0.3}} command changes')
    parser.add_argument("--drag-cd", type=float, default=1.0, help="assumed box drag coefficient")
    parser.add_argument("--translational-drag", nargs=3, type=float, help="quadratic drag X Y Z in N/(m/s)^2")
    parser.add_argument("--rotational-drag", nargs=3, type=float, help="quadratic drag X Y Z in Nm/(rad/s)^2")
    parser.add_argument("--view", choices=["webrtc", "window"],
                        help="keep the R4 open for orbit and recorded motion review")
    parser.add_argument("--lan-ip", help="private IPv4 address of the simulation host to advertise to the WebRTC client")
    args = parser.parse_args()
    if args.pilot and not args.view:
        parser.error("--pilot requires --view window or --view webrtc")
    if args.pilot and (args.commands or args.sequence):
        parser.error("--pilot takes motor requests from the keyboard")
    if args.level_trim and not args.pilot:
        parser.error("--level-trim requires --pilot")
    if args.pilot_height_limits is not None:
        lower, upper = args.pilot_height_limits
        if not args.pilot or not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            parser.error("--pilot-height-limits requires --pilot and two finite, increasing heights")
    if args.view == "webrtc":
        try:
            address = ipaddress.IPv4Address(args.lan_ip)
        except (ipaddress.AddressValueError, TypeError):
            parser.error("--view webrtc requires --lan-ip with the host's private LAN IPv4 address")
        networks = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
        if not any(address in ipaddress.ip_network(network) for network in networks):
            parser.error("--lan-ip must be an RFC 1918 private IPv4 address")
    elif args.lan_ip:
        parser.error("--lan-ip is used with --view webrtc")
    if args.steps < 1 or args.hz < 1 or args.capture_every < 0:
        parser.error("steps and hz must be positive; capture-every must be nonnegative")
    for path in (args.description, args.asset, args.scene, args.sequence):
        if path and not path.is_file():
            parser.error(f"missing file: {path}")
    if args.replay and (not args.view or not (args.replay / "run.json").is_file()):
        parser.error("--replay requires --view and a recording directory containing run.json")
    if args.output and args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty run directory")
    return args


def command_schedule(args, model):
    if args.sequence:
        sequence = json.loads(args.sequence.read_text())
    else:
        command = model.default_commands()
        if args.commands:
            command = {}
            for spec in args.commands:
                motor, value = spec.split("=", 1)
                if motor in command:
                    raise ValueError(f"duplicate command for {motor}")
                command[motor] = float(value)
        sequence = [{"step": 0, "commands": command}]

    schedule = {}
    for change in sequence:
        step = change["step"]
        if type(step) is not int or not 0 <= step < args.steps or step in schedule:
            raise ValueError("command steps must be unique integers from zero to steps-1")
        schedule[step] = model.command_vector(change["commands"])
    if 0 not in schedule:
        raise ValueError("provide initial commands at step 0")
    return schedule


def add_tank_targets(stage, origin):
    """Stationary, illuminated calibration boards in front, above and below the initial pose."""
    import numpy as np
    from pxr import Gf, UsdGeom, UsdLux

    dome = UsdLux.DomeLight.Define(stage, "/World/Tank/Light")
    dome.CreateIntensityAttr(1200)
    origin = np.asarray(origin)

    def block(name, center, size, color):
        cube = UsdGeom.Cube.Define(stage, "/World/Tank/" + name)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*(origin + center).tolist()))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    # Large, asymmetric colored marks give the stereo pair common correspondences.
    # Up and down use different colors and mark arrangements to make swaps visible.
    panels = [
        ("front", (1.3, 0, 0.2), (0.025, 1.8, 1.4), (0.60, 0.14, 0.10), (0, 1, 0), (0, 0, 1), (-1, 0, 0)),
        ("up", (0.14, 0, 1.7), (1.7, 1.8, 0.025), (0.10, 0.16, 0.60), (0, -1, 0), (1, 0, 0), (0, 0, -1)),
        ("down", (0.18, 0, -1.6), (1.7, 1.8, 0.025), (0.10, 0.55, 0.18), (0, 1, 0), (1, 0, 0), (0, 0, 1)),
    ]
    for board_index, (name, center, size, color, across, up, normal) in enumerate(panels):
        center, across, up, normal = map(np.array, (center, across, up, normal))
        block(name, center, size, color)
        for i, (u, v) in enumerate([(-0.21, 0.13), (0.17, -0.08), (0, 0), (0.34, 0.20)][:2 + board_index]):
            marker = center + across * u + up * v + normal * 0.02
            extent = abs(across) * 0.055 + abs(up) * (0.08 + 0.012 * i) + abs(normal) * 0.012
            block(f"{name}_mark_{i}", marker, extent.tolist(), (0.86, 0.83, 0.74))


def render_step(render_frozen, vehicle, frames_not_ready, output, step, resolution):
    import numpy as np
    from PIL import Image

    # Rendering at a fixed pose avoids advancing physics while buffers initialize.
    for _ in range(120):
        render_frozen()
        try:
            images = vehicle.capture_rgb()
            break
        except frames_not_ready as error:
            last_error = str(error)
    else:
        raise RuntimeError(f"did not receive synchronized camera frames at step {step}: {last_error}")

    frame_dir = output / f"step-{step:06d}"
    frame_dir.mkdir()
    records = {}
    for camera, rgb in images.items():
        if rgb.dtype != np.uint8 or rgb.shape != (resolution[1], resolution[0], 3):
            raise RuntimeError(f"{camera} returned unexpected {rgb.shape}, {rgb.dtype}")
        path = frame_dir / (camera + ".png")
        Image.fromarray(rgb).save(path)
        records[camera] = str(path.relative_to(output))
    return {"step": step, "render_frame_id": vehicle.last_frame_id, "images": records}


def validated_asset(args):
    from pxr import Usd, UsdGeom

    desc_hash = hashlib.sha256(args.description.read_bytes()).hexdigest()
    asset_stage = Usd.Stage.Open(str(args.asset.resolve()))
    if not asset_stage or not asset_stage.GetDefaultPrim() or UsdGeom.GetStageUpAxis(asset_stage) != UsdGeom.Tokens.z:
        raise ValueError("vehicle USD requires a default prim and Z-up coordinates")
    if abs(UsdGeom.GetStageMetersPerUnit(asset_stage) - 1.0) > 1e-8:
        raise ValueError("vehicle USD must declare metres per unit = 1")
    asset_hash = asset_stage.GetRootLayer().customLayerData.get("r4DescriptionSha256")
    if asset_hash is not None and asset_hash != desc_hash:
        raise ValueError("R4 visual asset was exported for a different vehicle description")
    return desc_hash, asset_hash


def add_environment(stage, scene_path, origin):
    from pxr import Usd, UsdGeom, UsdLux

    if scene_path:
        scene = Usd.Stage.Open(str(scene_path.resolve()))
        if not scene or not scene.GetDefaultPrim() or UsdGeom.GetStageUpAxis(scene) != UsdGeom.Tokens.z or abs(UsdGeom.GetStageMetersPerUnit(scene) - 1.0) > 1e-8:
            raise ValueError("--scene must have a default prim and Z-up metre coordinates")
        # Kit's full GUI experience can start with a studio floor and lights.
        # The external scene supplies its own terrain and, when authored, lighting.
        for path in ("/Environment/ground", "/Environment/groundCollider"):
            prim = stage.GetPrimAtPath(path)
            if prim:
                prim.SetActive(False)
        template = stage.GetPrimAtPath("/Environment")
        if template and any(prim.HasAPI(UsdLux.LightAPI) for prim in Usd.PrimRange(scene.GetDefaultPrim())):
            template.SetActive(False)
        stage.OverridePrim("/World/Environment").GetReferences().AddReference(str(scene_path.resolve()))
    else:
        add_tank_targets(stage, origin)


def prepare_vehicle(args, model, mounts, rendering_dt=None):
    import isaacsim
    import omni.kit.app

    # Make this checkout available even when it is outside Isaac's extension folders.
    # The upstream camera implementation uses Isaac's camera and Replicator extensions.
    # In Isaac 6 the compatible 5.x API extensions are installed under extsDeprecated.
    manager = omni.kit.app.get_app().get_extension_manager()
    for extension in ("isaacsim.core.api", "omni.replicator.core", "isaacsim.sensors.camera",
                      "isaacsim.sensors.physx", "isaacsim.replicator.writers"):
        manager.set_extension_enabled_immediate(extension, True)
        if not manager.is_extension_enabled(extension):
            raise RuntimeError(f"could not load required Isaac extension {extension}")
    checkout_package = Path(__file__).resolve().parents[2] / "isaacsim"
    isaacsim.__path__ = [str(checkout_package), *isaacsim.__path__]
    from isaacsim.core.api import World
    from isaacsim.oceansim.vehicles import CameraMount, FramesNotReady, UnderwaterVehicle

    world = World(stage_units_in_meters=1.0, physics_dt=1 / args.hz,
                  rendering_dt=1 / args.hz if rendering_dt is None else rendering_dt)
    world.get_physics_context().set_gravity(-model.gravity)
    add_environment(world.stage, args.scene, args.start_position)
    vehicle = UnderwaterVehicle(
        prim_path="/World/R4", asset_path=str(args.asset.resolve()),
        cameras=[CameraMount(**mount) for mount in mounts], mass_kg=model.mass,
        center_of_mass_m=model.cg, inertia_kg_m2=model.inertia, position_m=args.start_position,
        collision_size_m=model.size, collision_center_m=model.center,
    )
    return world, vehicle, FramesNotReady


def simulate(args, model, mounts, schedule, stop_requested):
    from r4_state import held_renderer, initial_state, require_state, state_record

    desc_hash, asset_hash = validated_asset(args)
    world, vehicle, FramesNotReady = prepare_vehicle(args, model, mounts)
    world.reset()
    vehicle.initialize()
    # World.reset() can step a newly-created free body under gravity during startup.
    # Establish the experiment's initial state only AFTER physics handles exist.
    commanded_initial = initial_state(args.start_position)
    vehicle.set_state(**commanded_initial)
    initial = state_record(vehicle.state())
    require_state(initial, commanded_initial, "step zero")
    start_index = world.current_time_step_index
    args.output.mkdir(parents=True, exist_ok=True)
    frame_records = []
    # Synchronous stepping: apply exactly one body-frame wrench before each step.
    with (args.output / "motion.jsonl").open("x") as motion:
        motion.write(json.dumps({"step": 0, "time_s": 0, **initial}) + "\n")
        render_frozen = held_renderer(world, vehicle)
        frame_records.append(render_step(render_frozen, vehicle, FramesNotReady, args.output, 0, args.resolution))
        from inspection import save_overview
        save_overview(render_frozen, initial["position_m"], model.center, args.output / "overview.png",
                      wide=bool(args.scene))
        require_state(state_record(vehicle.state()), commanded_initial, "after initializing camera captures")
        commands = schedule[0]
        for step in range(1, args.steps + 1):
            if stop_requested():
                raise KeyboardInterrupt("run interrupted")
            commands = schedule.get(step - 1, commands)
            force, torque, thruster_forces = model.forces(vehicle.state(), commands)
            vehicle.apply_body_wrench(force, torque)
            world.step(render=False)
            if world.current_time_step_index != start_index + step:
                raise RuntimeError(f"unexpected number of physics steps at {step}")
            final = state_record(vehicle.state())
            sample = dict(step=step, time_s=step / args.hz, commands=commands.tolist(),
                          thrust_n=thruster_forces.tolist(), force_body_n=force.tolist(),
                          torque_about_cg_body_nm=torque.tolist(), **final)
            motion.write(json.dumps(sample, allow_nan=False) + "\n")
            if step == args.steps or (args.capture_every and step % args.capture_every == 0):
                frame_records.append(render_step(held_renderer(world, vehicle), vehicle, FramesNotReady,
                                                 args.output, step, args.resolution))
    summary = {
        "build_state": model.desc["mass_properties"]["build_state"], "description_sha256": desc_hash,
        "asset_description_hash_verified": asset_hash is not None,
        "asset": args.asset.name, "scene": args.scene.name if args.scene else "calibration targets",
        "steps": args.steps, "physics_hz": args.hz, "simulated_time_s": args.steps / args.hz,
        "enabled_motor_order": model.ids, "mass_kg": model.mass, "buoyancy_n": model.buoyancy_n,
        "translational_quadratic_drag": model.translation_drag.tolist(),
        "rotational_quadratic_drag": model.rotation_drag.tolist(), "cameras": mounts,
        "commanded_initial": commanded_initial, "physics_index_at_start": int(start_index),
        "physics_index_at_end": int(world.current_time_step_index),
        "initial": initial, "final": final, "frames": frame_records, "motion": "motion.jsonl",
        "overview": "overview.png",
    }
    (args.output / "run.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"R4 completed {args.steps} steps, {len(frame_records)} synchronized image sets in {args.output}", flush=True)
    vehicle.close()


def record_before_view():
    """Run with the deterministic headless Kit experience before starting the streaming UI."""
    argv = iter(sys.argv[1:])
    recorder_args = []
    for token in argv:
        option, equal, _ = token.partition("=")
        if option in ("--view", "--lan-ip"):
            if not equal:
                next(argv)
        else:
            recorder_args.append(token)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), *recorder_args], check=True)


def main():
    args = parse_args()
    if args.view and args.output:
        record_before_view()
        args.replay = args.output
    if args.replay:
        from check_run import check
        check(args.replay)
        recorded = json.loads((args.replay / "run.json").read_text())
        expected_scene = args.scene.name if args.scene else "calibration targets"
        if recorded["scene"] != expected_scene:
            raise ValueError("pass the same --scene used to create the recording")
    else:
        if args.model_root:
            sys.path.insert(0, str(args.model_root.resolve()))
        from r4_model import R4Model, camera_mounts, read_description
        desc = read_description(args.description)
        model = R4Model(desc, args.drag_cd, args.translational_drag, args.rotational_drag)
        mounts = camera_mounts(desc, args.resolution)
        if not args.pilot:
            schedule = command_schedule(args, model)

    # Kit processes sys.argv too. The R4 arguments have already been consumed.
    del sys.argv[1:]
    from isaacsim import SimulationApp
    # Older Isaac releases cannot preserve a failed recording's status through fast shutdown.
    fast_headless = not args.view and "exit_code" in inspect.signature(SimulationApp.close).parameters
    config = {"headless": args.view != "window", "renderer": "RayTracedLighting", "multi_gpu": False,
              "fast_shutdown": fast_headless}
    experience = ""
    if args.view:
        config.update(hide_ui=False, width=1280, height=720, window_width=1440, window_height=900)
        apps = Path(os.environ["EXP_PATH"])
        filename = "isaacsim.exp.full.streaming.kit" if args.view == "webrtc" else "isaacsim.exp.full.kit"
        experience = str((apps / filename).resolve(strict=True))
    if args.view == "webrtc":
        prefix = "--/exts/omni.kit.livestream.app/primaryStream/"
        config["extra_args"] = [prefix + "publicIp=" + args.lan_ip, prefix + "signalPort=49100",
                                prefix + "streamPort=47998", "--/app/window/drawMouse=true"]
    if args.pilot:
        # The full GUI can asynchronously replace SimulationApp's initial stage
        # with an empty studio stage, invalidating already-created physics handles.
        config.setdefault("extra_args", []).append("--/isaac/startup/create_new_stage=false")
    app = SimulationApp(config, experience=experience)
    stopped = False

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True

    original_term = signal.signal(signal.SIGTERM, request_stop)
    exit_code = 1
    try:
        if args.replay:
            desc_hash, _ = validated_asset(args)
            if recorded["description_sha256"] != desc_hash:
                raise ValueError("recording and selected vehicle description differ")
            from inspection import inspect_run
            inspect_run(app, args, recorded, add_environment, lambda: stopped)
        elif args.pilot:
            import omni.kit.app
            from omni.kit.viewport.utility import get_active_viewport
            from live_pilot import run_live
            deadline = time.monotonic() + 150
            while app.is_running() and not stopped:
                app.update()
                viewport = get_active_viewport()
                if (omni.kit.app.get_app().is_app_ready() and viewport is not None
                        and viewport.frame_info.get("viewport_handle") is not None):
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("Isaac's interactive viewport did not become ready")
            if stopped or not app.is_running():
                return
            validated_asset(args)
            run_live(app, args, model, mounts, lambda: stopped)
        else:
            simulate(args, model, mounts, schedule, lambda: stopped)
        exit_code = 0
    except KeyboardInterrupt:
        exit_code = 130
        raise
    except Exception:
        # Emit before shutdown: streaming Kit may spend minutes draining the renderer.
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        signal.signal(signal.SIGTERM, original_term)
        if fast_headless:
            app.close(exit_code=exit_code)
        else:
            app.close()


if __name__ == "__main__":
    main()
