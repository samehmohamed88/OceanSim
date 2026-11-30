# Mount cameras and drive your own vehicle

An Isaac Sim 5.0 standalone program can use OceanSim's underwater camera model with a user-supplied rigid vehicle and an external force model. Start `SimulationApp` and enable OceanSim before importing `isaacsim.oceansim.vehicles`. Create a `World(stage_units_in_meters=1.0, backend="numpy")` and add lights and an environment to see in the camera images.

Supply a visual USD with a default prim, metre coordinates, and the same up axis as the world. Express the camera positions, center of mass, and inertia about that center in the asset's body axes. Use separate positive-definite physical inertia and mass values. Set the optional box collider's full side lengths and center independently of the visual bounds.

```python
from isaacsim.oceansim.vehicles import CameraMount, FramesNotReady, UnderwaterVehicle

vehicle = UnderwaterVehicle(
    "/World/Vehicle", "/absolute/path/to/vehicle.usd",
    cameras=[
        CameraMount("front", (0.25, 0, 0.1), (1, 0, 0), (0, 0, 1), 70),
        CameraMount("down", (0.1, 0, -0.1), (0, 0, -1), (1, 0, 0), 70),
    ],
    mass_kg=6.0, center_of_mass_m=(0, 0, -0.02),
    inertia_kg_m2=[[0.12, 0, 0], [0, 0.16, 0], [0, 0, 0.20]],
    position_m=(0, 0, 1),
    collision_size_m=(0.5, 0.3, 0.3),
)
world.reset()
vehicle.initialize()
vehicle.set_state((0, 0, 1))  # Start from rest following any initialization steps.

def apply_dynamics(dt):
    # The caller's controller and water model compute the combined body-frame
    # force (N) and torque (N m), about the center of mass, once per step.
    force, torque = dynamics(vehicle.state(), dt)
    vehicle.apply_body_wrench(force, torque)

world.add_physics_callback("vehicle_dynamics", apply_dynamics)
try:
    while simulation_app.is_running():
        world.step(render=True)
        try:
            images = vehicle.capture_rgb()
        except FramesNotReady:
            continue
        # Each named array is uint8 RGB, shape (height, width, 3).
        # last_frame_id is the shared render product ReferenceTime (numerator, denominator).
        consume(vehicle.last_frame_id, images)
finally:
    world.remove_physics_callback("vehicle_dynamics")
    vehicle.close()
```

`dynamics` and `consume` above are application callbacks. PhysX integrates the body pose and applies world gravity. For a submerged vehicle, the dynamics callback should add buoyancy, drag, and actuator forces and moments. Positive force units are newtons and torque units are newton-metres. Body-origin position and orientation are given in world axes. The orientation quaternion is scalar first. Velocities are world-frame COM velocity (m/s) and angular velocity (rad/s).

Each mount takes its lens position, unit viewing direction, orthogonal unit image-up direction, effective underwater horizontal FOV in degrees, and optional `resolution=(width, height)`. Each view owns a render product and receives the same water image-formation model. Model window refraction in the effective FOV when the asset uses transparent or omitted camera ports.

Run the geometry and frame-pairing tests from the checkout with `PYTHONPATH=isaacsim/oceansim python -m unittest discover -s tests`. They require NumPy.
