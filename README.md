# TX001 5-DOF Robotic Arm

**A low-cost 5-DOF desktop robot arm for ROS, simulation and physical AI, designed from scratch in Fusion 360. Built to be the cheapest possible on-ramp to reinforcement-learning experiments on real hardware.**

Every part in this repo is original: the link geometry, the motor housings, the magnet-located covers, the ball-tip probe and the print layouts. Nothing is a remix of an existing arm. The motors are $3 hobby steppers: all five, with drivers, cost about $15.

<p align="center">
  <img src="docs/images/tx001-home-pose.png" width="45%" alt="TX001 at its upright home pose with the straight probe">
  <img src="docs/images/tx001-working-pose.png" width="45%" alt="TX001 in a working pose, shoulder 70 degrees and elbow 115 degrees, with the straight probe">
</p>
<p align="center"><sub>Fusion 360 renders of the full assembly with the straight ball-tip probe: home pose (left) and a CAD pose with the shoulder at 70° and elbow at 115° (right).</sub></p>

| | |
|---|---|
| **Joints** | 5 revolute: base yaw, shoulder, elbow, wrist pitch, wrist roll |
| **Actuators** | 5 × 28BYJ-48 geared steppers (5 V) with ULN2003 drivers |
| **Structure** | 16 PLA parts (FDM) + 3 SLS PA12 nylon base parts |
| **Mass** | ≈ 835 g, of which 175 g is motors |
| **Tool** | Interchangeable ball-tip probes: straight (on-axis) and "Pointer 90" (45 mm offset) |
| **Status** | CAD complete, stress-tested, print files ready, URDF + MuJoCo model with an RL reach task |

### Engineering highlights

- **Designed from a blank sketch.** Full parametric assembly in Fusion 360 with defined joints: 19 custom parts, magnet-located covers, heat-set tool flange and a custom ball-tip probe.
- **Sized with numbers, not guesses.** Mass budget for every part and a joint-space sweep that produces ROS joint limits.
- **Validated with FEA.** Fusion 360 static stress on six parts with load cases derived from the mass budget and motor loads. Every PLA link holds a safety factor above 5 with under 0.25 mm deflection.
- **Simulation-ready.** A script turns the Fusion assembly into a ROS 2 URDF package and a MuJoCo model with CAD-exact joint frames and inertias, a 28BYJ-48 motor model and a Gymnasium reach task for reinforcement learning.
- **Built to be made.** Print orientations chosen by an automated support-volume search over about 190 directions per part, delivered as ready-to-slice 3MF plates.

---

## Why build this

Open-source learning arms such as the [SO-101](https://techcrunch.com/2025/04/28/hugging-face-releases-a-3d-printed-robotic-arm-starting-at-100) made low-cost manipulation research accessible, starting at around $100 in parts per arm, mostly for six smart servos. I wanted to see how far the price floor could go for someone who just wants to *start*: get a URDF into simulation, wire up ROS, and close an RL loop on real hardware, before investing in better actuators.

So I designed an arm from a blank sketch around the cheapest motor I could find, then did the engineering to find out exactly where that choice breaks.

### Where it sits next to the SO-101

| | TX001 | SO-101 (reference) |
|---|---|---|
| Design | Original, from scratch | Open-source (TheRobotStudio / Hugging Face) |
| Actuators | 5 × 28BYJ-48 stepper, about $15 for all five | 6 × Feetech STS3215 smart servo |
| Total build cost | **under $40** | from ≈ $100 per arm |
| Position feedback | None (open-loop steps, needs homing) | Built-in encoders |
| Best for | First steps in ROS, URDF, sim-to-real, RL loops | Teleoperation, imitation learning, real manipulation |

To be clear about the trade-off: the SO-101 is the more capable arm. TX001 is a starter platform that costs well under half as much.

**Build cost** (typical retail prices):

| Item | Approx. cost |
|---|---|
| 5 × 28BYJ-48 + ULN2003 driver boards | ≈ $14 |
| Microcontroller (Arduino Nano or ESP32) | ≈ $6 |
| ≈ 225 g PLA for the links | ≈ $5 |
| M3 screws and nuts, 24 × 3×2 mm magnets, 4 × M3 heat-set inserts | ≈ $6 |
| 5 V 3 A power supply | ≈ $6 |
| **Total** | **under $40** |

---

## Design

The arm was modelled as a single Fusion 360 assembly with joints defined, then each part was split into printable bodies.

- **Base yaw.** A stepper in the SLS nylon base turns Link 1. The base is heavy on purpose (≈ 347 g) so the arm doesn't tip.
- **Shoulder.** A stepper fixed in Link 2 drives Link 3.
- **Elbow.** A stepper rides inside Link 4 and its shaft engages Link 3.
- **Wrist pitch and roll.** Two steppers live in Link 5. The lower one pitches Link 5 on Link 4, the upper one rolls Link 6.
- **Tool.** Link 6 is a 43 mm flange with four M3 heat-set inserts, and two interchangeable ball-tip probes bolt on with 4 × M3×6 screws. The **straight probe** puts the tip on the roll axis, 50 mm above the flange, for simple point-to-point reaching. **Pointer 90** puts it 45 mm off the roll axis and 9.5 mm above the flange, so wrist roll moves the tip in a measurable circle and the roll joint becomes observable to an RL policy.
- **Covers.** Link 3 and Link 4 halves take snap-on covers located by 3×2 mm magnets in 3.2 to 3.4 mm pockets, so the wiring stays accessible.

<p align="center">
  <img src="docs/images/probe-straight.png" width="40%" alt="Straight ball-tip probe">
  <img src="docs/images/probe-pointer90.png" width="40%" alt="Pointer 90 offset probe">
</p>
<p align="center"><sub>Straight probe (left) and Pointer 90 offset probe (right). FEA figures below use Pointer 90, the heavier worst case.</sub></p>

### Materials

| Part group | Material | Why |
|---|---|---|
| Base, base cover, main body ring | SLS PA12 nylon | Mass for stability, dimensional accuracy for the bearing ring |
| All links, covers, Link 6, Pointer 90 | PLA, 3 to 4 walls, 5 to 15% gyroid | Cheap, stiff enough (see stress results), easy to iterate |

The base can also be printed in PLA at higher infill.

---

## Engineering analysis

### Mass budget

| Part | Material | Mass (g) |
|---|---|---|
| Base | SLS PA12 | 346.9 |
| Base cover | SLS PA12 | 57.3 |
| Main body ring | SLS PA12 | 16.5 |
| Link 1 | PLA | 36.1 |
| Link 2 body + 2 disks | PLA | 41.4 |
| Link 3 halves + covers | PLA | 64.1 |
| Link 4 halves + covers | PLA | 50.4 |
| Link 5 | PLA | 22.7 |
| Link 6 (with inserts) | PLA | 6.2 |
| Pointer 90 | PLA | 3.0 |
| 5 × 28BYJ-48 | — | 175.0 |
| Screws, nuts, 24 magnets | steel / NdFeB | 14.7 |
| **Total** | | **≈ 835** |

PLA masses assume 1.24 g/cm³, 2 walls and 0.8 mm skins with 5% gyroid. Wires and driver boards are not counted.

### Safe operating envelope (ROS joint limits)

I swept shoulder, elbow and wrist pitch together in 1 to 2° steps and kept only poses where the gravity load on every motor stays within its rated torque with a 2× margin.

A useful finding fell out of this: at the CAD home pose the wrist group hangs 25.6 mm sideways from the pitch axis, loading all three pitch motors before the arm moves. **Rotating the wrist to +90° stands it upright and frees almost all the margin.**

| Joint | Limit, 2× margin, any combination |
|---|---|
| Base yaw | unlimited (no gravity load) |
| Shoulder | −2° to +2° |
| Elbow | −3° to +3° |
| Wrist pitch | +80° to +100° (home at +90°) |
| Wrist roll | unlimited |

These limits give a small reachable ring near the top of the arm, about 4 to 6 cm out from the base axis and 30 to 40 cm up. That is enough to bring up ROS control and an RL loop on real hardware.

### Stress analysis (Fusion 360 static stress)

Each printed part was tested in its own Fusion file with a linear static study. Loads come from the mass budget above: dead load beyond the part, the motor's 34 mN·m reacting on its mount, and a contact force at the tool. Safety factor = yield strength ÷ peak von Mises stress. Assumptions: parts modelled as solid with isotropic PLA properties; linear static loading.

Materials: PLA with E = 3.0 GPa, ν = 0.36, yield 35 MPa (custom material). Base in Fusion's PA 12 (PA 2200) with E = 1.49 GPa, yield 27.5 MPa.

| Part | Load case | Min safety factor | Peak von Mises | Max displacement |
|---|---|---|---|---|
| Link 1 | 7.4 N down + 0.37 N·m tipping | 5.5 | 6.33 MPa | 0.234 mm |
| Link 3 | 3.8 N at the top + 34 mN·m elbow torque | 9.4 | 3.70 MPa | 0.185 mm |
| Link 4 | 2.1 N + 34 mN·m wrist torque | 7.8 | 4.47 MPa | 0.140 mm |
| Link 6 | 5 N tool load + 0.23 N·m | 12.8 | 2.73 MPa | 0.008 mm |
| Pointer 90 | 2 N at the ball tip | **1.5** | 23.9 MPa | **1.86 mm** |
| Base (SLS) | 7.4 N + 0.37 N·m tipping + motor reaction | 386 | 0.14 MPa | 0.001 mm |

<table>
  <tr>
    <td width="50%"><img src="docs/images/stress/link1_safety_factor.jpg" alt="Link 1 safety factor"><br><sub><b>Link 1</b>, safety factor (min 5.5)</sub></td>
    <td width="50%"><img src="docs/images/stress/link3_von_mises.jpg" alt="Link 3 von Mises stress"><br><sub><b>Link 3</b>, von Mises stress (peak 3.70 MPa)</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/stress/link4_displacement.jpg" alt="Link 4 displacement"><br><sub><b>Link 4</b>, total displacement (max 0.140 mm)</sub></td>
    <td width="50%"><img src="docs/images/stress/pointer90_displacement.jpg" alt="Pointer 90 displacement"><br><sub><b>Pointer 90</b>, total displacement (max 1.86 mm, the weakest part)</sub></td>
  </tr>
</table>

**What it shows**

- **The structure is not the limit, the motors are.** Every PLA link has a safety factor above 5 with under 0.25 mm of deflection.
- **The printed probe is the weakest part.** A 2 N push bends the 3 mm PLA stylus 1.9 mm, which is a direct position error at the tool. A 3 mm steel rod with a 6 mm ball would be roughly 65× stiffer. With the printed stylus, tip forces should stay under about 1 N.
- **The base is heavily overbuilt** at a safety factor of about 386. It could be shelled or ribbed to cut most of its nylon and cost.

<p align="center"><img src="docs/images/stress/stress_collage.jpg" width="100%" alt="Stress results collage: safety factor, von Mises stress and displacement for six parts"></p>
<p align="center"><sub>All six solved studies: safety factor, von Mises stress and total displacement.</sub></p>

All 18 high-resolution result images (2912 × 1500; safety factor, von Mises stress and displacement for each solved part) and a combined overview sheet are in [`docs/images/stress`](docs/images/stress). The full engineering report is [`docs/TX001-design-report.pdf`](docs/TX001-design-report.pdf).

## Simulation

The arm runs in **MuJoCo** (native on macOS, Linux and Windows) and in **ROS 2 / RViz** from one URDF. Both are generated straight from the Fusion 360 assembly, so the sim is the CAD, not a hand-built approximation.

<p align="center">
  <img src="docs/images/sim-mujoco-tour.gif" width="48%" alt="TX001 in MuJoCo moving through a tour of poses with stepper-style motion profiles">
  <img src="docs/images/sim-mujoco-collision.png" width="48%" alt="TX001 collision geometry in MuJoCo: one convex hull per printed part and motor">
</p>
<p align="center"><sub>Left: the MuJoCo model following trapezoidal stepper motion profiles. Right: collision geometry, one convex hull per printed part and motor.</sub></p>

**From CAD to sim.** [`fusion_export.py`](simulation/tools/fusion_export.py) runs inside Fusion 360 and writes every part's mesh in assembly coordinates, its exact mass properties, and the origin, axis and limits of each revolute joint. [`build_models.py`](simulation/tools/build_models.py) then groups the 64 parts into six rigid links and writes the URDF, the MuJoCo model and decimated visual and collision meshes.

| | |
|---|---|
| **Kinematics** | Link frames sit on the CAD joint axes and are parallel to the CAD frame at zero, so a joint angle in sim is the same number as in Fusion. URDF and MuJoCo forward kinematics agree to machine precision. |
| **Mass and inertia** | Masses from the mass budget (total 834.8 g); inertia tensors from Fusion's exact solid geometry, scaled part by part to that mass. |
| **Actuators** | Each joint is a stiff position servo capped at the 28BYJ-48's 34 mN·m, with 64:1 gear-train friction and reflected rotor inertia, so the simulated arm can hold the same poses the real motors can, and no more. |
| **Collision** | One convex hull per printed part and motor; self-collision between non-adjacent links is on. |
| **Tool frame** | `probe_tip` at the centre of the Pointer 90 ball, 45 mm off the roll axis and 9.5 mm above the flange. |

| Joint | Axis | Range | Notes |
|---|---|---|---|
| `base_yaw` | Z | continuous | |
| `shoulder_pitch` | X | −115° to +101° | CAD limits |
| `elbow_pitch` | X | −147° to +147° | CAD limits |
| `wrist_pitch` | X | −30° to +200° | from the CAD interference sweep; +95° stands the wrist upright (`home` keyframe) |
| `wrist_roll` | tool axis | continuous | |

### Run it

**MuJoCo** (no ROS needed):

```bash
pip install -r simulation/mujoco/requirements.txt   # Python 3.10+
cd simulation/mujoco
python -m mujoco.viewer --mjcf=scene.xml   # interactive viewer with joint sliders
mjpython demo.py                            # tour of poses (use python on Linux/Windows)
mjpython demo.py --full-range               # every joint across its range, with stronger motors
mjpython click_reach.py                     # double-click anywhere on the pad and the probe tip goes there
mjpython demo.py --reach                    # reach random targets
```

**ROS 2** (Humble or newer):

```bash
cp -r simulation/tx001_description ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select tx001_description && source install/setup.bash
ros2 launch tx001_description display.launch.py
```

### Reinforcement learning

[`tx001_env.py`](simulation/mujoco/tx001_env.py) registers a Gymnasium environment, `TX001Reach-v0`: move the probe tip onto a target point.

- **Actions** are joint velocity commands that pass through the same trapezoidal speed and acceleration limits a stepper driver applies, so a trained policy sends commands the real motors can follow.
- **Targets** are sampled from poses the motors can hold with a 2× torque margin, computed from the model's own gravity torques, so every episode is solvable on the real arm.
- **Stalls** (a joint lagging its command by more than 3°, the sim's version of a stepper skipping steps) end the episode with a penalty, which teaches the policy to keep the arm balanced.
- Runs at over 1,000 control steps per second on one CPU core.

```python
import gymnasium as gym
import tx001_env  # registers TX001Reach-v0

env = gym.make("TX001Reach-v0")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

To regenerate everything after a CAD change, run `fusion_export.py` in Fusion, then `python simulation/tools/build_models.py --stl-dir <export>/stl` and `MUJOCO_GL=egl python simulation/tools/render_previews.py`.

---

## Printing

All 16 PLA bodies fit a 250 × 220 mm bed (sliced for a Prusa Core One) with no CAD changes. Orientations were chosen by testing about 190 directions per part and estimating support volume from every overhang steeper than 45°, then picking a low-support pose with a stable flat face and visible surfaces kept off supports.

<p align="center"><img src="docs/images/plates_preview.png" width="85%" alt="Six print plates"></p>

| Plate | Parts | Supports | Height |
|---|---|---|---|
| 1 | Link 1 | None | 12.8 mm |
| 2 | Link 2 body + 2 disks | Body, under the inner arms | 65.6 mm |
| 3 | Link 3 halves + 2 covers | Halves, about 25 to 30 cm³ each | 36 mm |
| 4 | Link 4 halves + 2 covers | Halves, about 20 cm³ each | 31 mm |
| 5 | Link 5 left + right halves | About 10 to 15 cm³ each | 65 mm |
| 6 | Link 6 + Pointer 90 | Pointer only, under stylus and ball | 15 mm |

**Slicer settings (PrusaSlicer, PLA):** 0.20 mm layers, 3 to 4 perimeters, 5 to 15% gyroid with a higher-infill modifier around screw bosses, shaft holes and magnet pockets, organic supports everywhere (not "build plate only"), 0.2 mm top contact Z distance, 5 mm brim on the Link 3/4/5 halves and Pointer 90, seam at rear.

**After printing:** drill Link 1's M3 holes to 3.2 mm, press 4 M3 heat-set inserts into Link 6, and test-fit one cover before printing the rest.

### Files

```
print/
├── plates/   6 × 3MF, parts pre-oriented and laid out, ready to slice
├── parts/    16 × STL, one per printed body, already oriented
└── sls/      Base, base cover, main body ring for an SLS service
simulation/
├── tx001_description/   ROS 2 package: URDF, visual and collision meshes, RViz launch
├── mujoco/              MuJoCo model and scene, demo, Gymnasium reach environment
└── tools/               Fusion 360 export script and the model generator
docs/
├── TX001-design-report.pdf
└── images/   renders, simulation previews, 18 stress result images, stress collage
```

---

## License

Released under the [MIT License](LICENSE).
