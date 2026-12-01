# Two-box R4 underwater simulation

This example loads the external two-box R4 assembly and applies its
`r4sim.thrust` model at each physics step. Drive it with a keyboard and four
live cameras, or record a repeatable run and inspect it later.

## Inputs

The R4 path uses OceanSim's Isaac Sim 5.x APIs. It has also been run with the
compatible extensions shipped in Isaac Sim 6.0.0. Supply the R4 model package,
generated descriptor and matching visual USD from local project storage. The
built-in target scene requires no downloaded OceanSim environment assets.

- `--model-root` points to the directory containing `r4sim/thrust.py`.
- `--description` takes an `r4-sim-description/1` JSON generated from the current
  sealed-box checks and simulation parameters. To run the four-motor variant, set
  `switches.with_t1_t2` to false in a copy of the source parameters and regenerate
  the description and visual USD. This also selects the corresponding mass,
  inertia and displaced volume.
- `--asset` takes a visual USD with a default prim, metres per unit of 1, Z up,
  and the original R4 model origin and axes. Filter the descriptor's hidden roles
  when exporting. The runner checks its description digest when the USD contains
  the custom layer attribute `r4DescriptionSha256`.
- Store local assets and generated outputs outside the repository or under the
  ignored directories `standalone/r4/private/` and `standalone/r4/runs/`.

To create the visual USD, use a Python environment with CadQuery and the
OpenUSD `usdcat` executable on PATH. The exporter applies the STEP assembly
transforms, removes the descriptor's hidden geometry, checks model bounds, and
embeds the descriptor SHA-256. The two gray enclosure bases are opaque. The two
clear polycarbonate lids and two acrylic camera ports use the Isaac RTX runtime's
bundled OmniGlass material with their modeled thickness. The material uses
nominal indices of refraction of 1.586 and 1.49, respectively. Other components
retain their CAD colors. Each clear material also connects a low-opacity
`UsdPreviewSurface` for viewers that use universal USD materials.

Apple's standalone `usdchecker` reports an unresolved `OmniGlass.mdl` and an
unknown `mdl` shader source type because it lacks the Isaac MDL resolver and
shader registry. Verify transmission and refraction in the Isaac RTX view.

```sh
python standalone/r4/export_cad.py --step /path/to/r4-sealed-boxes-installed.step \
  --description /path/to/r4-description.json --out standalone/r4/private/r4.usdc
```

## Launch and verify

Run from the checkout. Generate a shallow pier scene with
a rippled surface, sand, vegetation and steel piles. Keep the USD and the
three generated textures together. The R4 starts at the origin facing the piles.
Replace the model, descriptor and vehicle asset paths with the local inputs.

```sh
python3.11 -m venv /tmp/oceansim-scene
/tmp/oceansim-scene/bin/python -m pip install usd-core numpy pillow
/tmp/oceansim-scene/bin/python standalone/build_inspection_scene.py \
  standalone/r4/private/pier/scene.usda

"$ISAAC_ROOT/python.sh" standalone/r4/run_r4.py \
  --model-root /path/to/r4-sim-work \
  --description /path/to/r4-description.json \
  --asset /path/to/r4.usd \
  --scene standalone/r4/private/pier/scene.usda \
  --output standalone/r4/runs/first-run \
  --steps 60 --hz 60 --capture-every 15 --resolution 640 480

"$ISAAC_ROOT/python.sh" standalone/r4/check_run.py standalone/r4/runs/first-run
```

For camera calibration, omit `--scene` and record to a new directory. This selects
a red forward target, green lower target and blue upper target. Pass `--targets`
to `check_run.py` for that recording to check camera assignment and stereo disparity.
Each `step-*` directory contains four PNGs. `motion.jsonl`
records the post-step vehicle pose and velocity, normalized motor inputs, individual
forces, and applied body-frame force and torque about the center of gravity.
`run.json` lists camera extrinsics, input digest, model settings and image paths.
`--scene` accepts a separately supplied metric Z-up environment USD with a default
prim. Use `--start-position` to place the vehicle in it.

The default commands apply 0.3 to the enabled horizontal motors and 0.5 to the
vertical pair. Override them with individual commands such as `--commands T3=0.25
T4=0.25 T5=0.4 T6=0.4`. Omitted motors receive zero. For multiple maneuvers,
supply a JSON file with `--sequence`. Commands starting at step zero drive
the transition from pose zero to pose one and persist until the next entry.

```json
[
  {"step": 0, "commands": {"T3": 0.4, "T4": 0.4}},
  {"step": 30, "commands": {"T5": 0.6, "T6": 0.6}}
]
```

The model adapter can also be checked on a CPU with Python and NumPy.

```sh
python standalone/r4/check_model.py --model-root /path/to/r4-sim-work --description /path/to/r4-description.json
```

## What the model computes

- The descriptor selects enabled motor IDs. Its external model maps signed motor
  inputs to newtons and sums the forces and their moments about the center of
  gravity. The model's force signs and forward/reverse response need calibration.
- PhysX integrates the descriptor's mass and full inertia tensor and applies gravity
  at the center of gravity. The adapter adds buoyancy at the specified center of
  buoyancy using constant density and fully submerged displacement.
- Translational and rotational quadratic drag default to a box approximation
  using the model envelope and a nominal drag coefficient of 1.0. Override it
  with `--drag-cd`, or supply per-axis quadratic coefficients using
  `--translational-drag` and `--rotational-drag`. Water is still and the model
  omits added mass, surface crossings and tether loads. The collision box is the
  model's bounding envelope.
- Each camera uses its model viewing direction and takes the descriptor's narrow
  picture axis as image up. The camera sits 0.1 mm outside its port, accounting
  for the drawn distance from the lens to the outer face. The configured underwater
  horizontal field of view approximates the flat port optics. Stereo separation
  is retained. The sensor mode, distortion and actual camera roll remain
  calibration inputs. The default image size is 640 × 480, with 4:3 framing.

## Inspect the vehicle on a monitor or from a Mac

### Drive with a keyboard

Start the pilot on the simulation host. Generate the pier scene as described
above to include collisions with the piles, braces, rocks and sand.

```sh
"$ISAAC_ROOT/python.sh" standalone/r4/run_r4.py \
  --model-root /path/to/r4-sim-work \
  --description /path/to/r4-description.json --asset /path/to/r4.usdc \
  --scene standalone/r4/private/pier/scene.usda \
  --pilot --view window --resolution 320 240 \
  --level-trim --pilot-height-limits -0.53 0.85
```

To drive from a Mac, replace `--view window` with `--view webrtc --lan-ip`
followed by the host's private LAN address. Connect to the stream and click inside
the viewport. Live piloting starts automatically. Holding keys requests movement,
and releasing them requests zero speed. The panel updates both stereo feeds and
the up and down cameras from the current simulation. The exterior camera follows the R4.

| Keys | Action |
| --- | --- |
| W / S | Forward / back |
| A / D | Strafe left / right |
| Q / E | Turn left / right |
| R / F | Rise / descend |
| Space or **Brake** | Clear held movement commands and brake |
| Home or **Reset** | Return to the starting pose and reframe |

The pilot converts speed requests into signed thrust from the enabled motors.
The six-motor configuration supports independent strafing. The four-motor
configuration uses its horizontal pair for forward motion and turning.
Pitch is coupled to translation in this layout. The optional `--level-trim`
shifts the modeled center of buoyancy fore or aft to balance pitch at stationary
level hover. Omit the flag for the descriptor's original trim. The optional
height limits bound commanded center-of-mass height in world metres. The limits
in the example suit the shallow pier. The vehicle's actual pose follows physics.

### Review a recording

The initial `overview.png` is a 960 × 720 external render of the assembly. To
orbit around the R4 and replay an existing recording on the simulation host's
monitor, open its run directory with the corresponding description and asset.

```sh
"$ISAAC_ROOT/python.sh" standalone/r4/run_r4.py \
  --description /path/to/r4-description.json --asset /path/to/r4.usdc \
  --scene standalone/r4/private/pier/scene.usda \
  --replay standalone/r4/runs/first-run --view window
```

For a Mac client, launch the same command on the simulation host with
`--view webrtc --lan-ip 192.168.1.30` in place of `--view window`. Substitute
the host's LAN address. If the recording used a custom `--scene`, supply the
original environment USD for replay. Replay reads the recorded trajectory,
camera images, dimensions and timing. It needs no `--model-root` or `--output`.
To record a new maneuver and then inspect it in one command, add `--view` with
the desired mode to the recording command above. Choose `--capture-every 5`
during recording for more camera keyframes during playback.

The streaming process needs its advertised LAN IPv4 address on a real interface
inside its network namespace. For a bare-metal workstation, use the workstation's
LAN address. For a container, NVIDIA documents host networking. A bridged
deployment needs both an in-namespace interface with the advertised address and
working port forwarding. Verify TCP 49100 for signaling and UDP 47998 for video
from the client. Limit access to the intended LAN. Open the NVIDIA Isaac Sim
WebRTC Streaming Client on the Mac and enter the simulation host's LAN address.
[NVIDIA streaming client instructions](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/manual_livestream_clients.html)

The viewport opens at the initial pose with the four camera views in the right
panel. Orbit with the ordinary Isaac viewport controls. **Replay** moves the R4
along its recorded trajectory and displays the corresponding camera captures.
**Home** returns the vehicle, exterior view and cameras to the start.
**Frame R4** centers the exterior view on the current vehicle pose.
**End session**, closing Isaac, or Ctrl-C in its terminal ends the process.
