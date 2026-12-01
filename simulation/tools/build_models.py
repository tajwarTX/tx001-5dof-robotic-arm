#!/usr/bin/env python3
"""Build the TX001 URDF, MuJoCo model and meshes from a Fusion 360 export.

    python3 build_models.py --stl-dir <sim_export>/stl

Input:  fusion_export.json (next to this script) and the per-occurrence STLs
        written by fusion_export.py.
Output: ../tx001_description/urdf/tx001.urdf
        ../tx001_description/meshes/{visual,collision}/*.stl
        ../mujoco/tx001.xml

Every link frame sits on its joint axis and is parallel to the CAD world frame
at the CAD zero pose, so a joint angle in the sim is the same number as the
joint angle in Fusion. Masses come from the measured mass budget (printed PLA
at its real infill, SLS PA12, 35 g per 28BYJ-48); inertias come from Fusion's
exact solid geometry, scaled per part to that mass.

Requires: numpy, trimesh, fast-simplification
"""
import argparse
import json
import math
import os
from collections import OrderedDict

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
DESC = os.path.join(SIM, "tx001_description")
MJ = os.path.join(SIM, "mujoco")

# --------------------------------------------------------------------------
# Kinematic tree: which Fusion occurrences make up each rigid link
# --------------------------------------------------------------------------
MOTOR_PREFIXES = ("28BYJ_48", "Link_5_top_stepper", "Link_5_lower_stepper")

LINKS = OrderedDict([
    ("base_link", ["Base_1", "Base_cover_1", "Main_body_ring_1",
                   "28BYJ_48_Stepper_Motor_1_1_1", "M3x6_screw_1", "M3x6_screw_3",
                   "M3_nut_6", "M3_nut_7"]),
    ("turret_link", ["Link_1_1", "Link_2_body_1", "Link_2_left_disk_1",
                     "Link_2_right_disk_1", "28BYJ_48_Stepper_Motor_1_2_1",
                     "M3x10_screw_1", "M3x5_screw_1", "M3_nut_8"]
                    + ["Magnet_3x2_%d" % i for i in range(18, 26)]),
    ("upper_arm_link", ["Link_3_left_half_1", "Link_3_right_half_1",
                        "Link_3_left_cover_1", "Link_3_right_cover_1",
                        "M3x16_screw_1", "M3_nut_1"]
                       + ["Magnet_3x2_%d" % i for i in range(2, 10)]),
    ("forearm_link", ["Link_4_left_half_1", "Link_4_right_half_1",
                      "Link_4_left_cover_1", "Link_4_right_cover_1",
                      "28BYJ_48_Stepper_Motor_bent_ears_1", "M3x16_screw_3", "M3_nut_5"]
                     + ["Magnet_3x2_%d" % i for i in range(10, 18)]),
    ("wrist_link", ["Link_5_final_1", "Link_5_top_stepper_4", "Link_5_lower_stepper_4",
                    "M3x10_screw_2_2_head_1", "M3x10_screw_2_2_head_2"]),
    ("flange_link", ["Link_6_1", "Pointer_90_1"]
                    + ["M3x6_screw_%d" % i for i in range(4, 8)]),
])

# name, Fusion joint, parent, child, type, limits (deg) or None, damping
JOINTS = [
    ("base_yaw", "Revolute: Link 1 on Base stepper shaft",
     "base_link", "turret_link", "continuous", None),
    ("shoulder_pitch", "Revolute: Link 3 on Link 2 stepper shaft (-115 to 101 deg)",
     "turret_link", "upper_arm_link", "revolute", None),       # limits from CAD
    ("elbow_pitch", "Revolute: Link 4 on Link 3 top hole (-147 to 147 deg)",
     "upper_arm_link", "forearm_link", "revolute", None),      # limits from CAD
    # CAD interference sweep: Link 5 hits Link 4 between -34 and -154 deg,
    # so the free range runs -34 -> 0 -> +206; keep 4-6 deg of clearance.
    ("wrist_pitch", "Revolute: Link 5 on Link 4 stepper rod",
     "forearm_link", "wrist_link", "revolute", (-30.0, 200.0)),
    ("wrist_roll", "Revolute: Link 6 on Link 5 top stepper shaft",
     "wrist_link", "flange_link", "continuous", None),
]

# Mass budget (kg). Groups are split across their parts by solid volume.
MASS_GROUPS = [
    (["Base_1"], 0.3469),
    (["Base_cover_1"], 0.0573),
    (["Main_body_ring_1"], 0.0165),
    (["Link_1_1"], 0.0361),
    (["Link_2_body_1", "Link_2_left_disk_1", "Link_2_right_disk_1"], 0.0414),
    (["Link_3_left_half_1", "Link_3_right_half_1", "Link_3_left_cover_1",
      "Link_3_right_cover_1"], 0.0641),
    (["Link_4_left_half_1", "Link_4_right_half_1", "Link_4_left_cover_1",
      "Link_4_right_cover_1"], 0.0504),
    (["Link_5_final_1"], 0.0227),
    (["Link_6_1"], 0.0062),
    (["Pointer_90_1"], 0.0030),
]
MOTOR_MASS = 0.035  # 28BYJ-48 incl. gearbox and lead stub
# Screws, nuts and magnets keep Fusion's steel mass (very close to real).

# Pointer 90 ball centre in the Pointer component frame (mm)
PROBE_TIP_LOCAL_MM = (45.0, 0.0, 9.5)

# 28BYJ-48 output (64:1 gearbox, 5 V, ULN2003 half-step)
MOTOR_TORQUE = 0.034    # N*m, rated pull-in torque at the output shaft
MOTOR_SPEED = 1.5       # rad/s, about 15 rpm
MOTOR_KP = 30.0         # N*m/rad, position stiffness of the driven stepper
MOTOR_KV = 0.05         # N*m*s/rad
GEAR_FRICTION = 0.01    # N*m, dry friction of the 64:1 gear train
JOINT_DAMPING = 0.002   # N*m*s/rad
ROTOR_ARMATURE = 0.0002 # kg*m^2, rotor inertia reflected through 64:1

COLORS = {
    "pla": (0.92, 0.92, 0.90, 1.0),
    "nylon": (0.22, 0.22, 0.24, 1.0),
    "motor": (0.62, 0.66, 0.72, 1.0),
    "hardware": (0.15, 0.15, 0.16, 1.0),
}
NYLON_PARTS = {"Base_1", "Base_cover_1", "Main_body_ring_1"}

VISUAL_FACES = {"print": 20000, "hw": 6000}


def is_motor(occ):
    return occ.startswith(MOTOR_PREFIXES)


def is_printed(occ):
    return occ.startswith(("Base", "Main_body", "Link_", "Pointer")) and not is_motor(occ)


def tf_matrix(flat):
    """Fusion row-major 4x4 (translation in cm) -> 4x4 in metres."""
    m = np.array(flat, dtype=float).reshape(4, 4)
    m[:3, 3] *= 0.01
    return m


def decimate(mesh, target):
    if len(mesh.faces) <= target:
        return mesh
    import fast_simplification
    v, f = fast_simplification.simplify(
        mesh.vertices, mesh.faces, target_reduction=1.0 - target / len(mesh.faces))
    out = trimesh.Trimesh(v, f, process=True)
    return out


def fmt(x, n=6):
    s = ("%." + str(n) + "f") % x
    s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def vec(v, n=6):
    return " ".join(fmt(x, n) for x in v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stl-dir", required=True, help="stl/ folder from fusion_export.py")
    args = ap.parse_args()

    data = json.load(open(os.path.join(HERE, "fusion_export.json")))
    occs = data["occurrences"]
    fj = data["joints"]

    assigned = [o for parts in LINKS.values() for o in parts]
    missing = sorted(set(occs) - set(assigned))
    assert not missing, "unassigned occurrences: %s" % missing
    assert len(assigned) == len(set(assigned))

    # ---------------- per-part mass ----------------
    mass = {o: occs[o]["mass"] for o in occs}
    for parts, total in MASS_GROUPS:
        vol = sum(occs[p]["volume"] for p in parts)
        for p in parts:
            mass[p] = total * occs[p]["volume"] / vol
    for o in occs:
        if is_motor(o):
            mass[o] = MOTOR_MASS

    # ---------------- link frames (world, metres) ----------------
    link_origin = {"base_link": np.zeros(3)}
    joint_info = []
    for name, fname, parent, child, jtype, lim in JOINTS:
        j = fj[fname]
        origin = np.array(j["origin"]) * 0.01
        axis = np.array(j["axis"], dtype=float)
        axis /= np.linalg.norm(axis)
        axis[np.abs(axis) < 1e-9] = 0.0
        if lim is None and jtype == "revolute":
            lim = (j["min_deg"], j["max_deg"])
        link_origin[child] = origin
        joint_info.append(dict(name=name, parent=parent, child=child, type=jtype,
                               xyz=origin - link_origin[parent], axis=axis, lim=lim))

    # ---------------- inertials ----------------
    inertial = {}
    for link, parts in LINKS.items():
        M = 0.0
        mc = np.zeros(3)
        I0 = np.zeros((3, 3))
        for p in parts:
            o = occs[p]
            s = mass[p] / o["mass"]
            xx, yy, zz, xy, yz, xz = o["inertia_origin"]
            I = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) * 1e-4 * s
            c = np.array(o["com"]) * 0.01
            M += mass[p]
            mc += mass[p] * c
            I0 += I
        c = mc / M
        Icom = I0 - M * (np.dot(c, c) * np.eye(3) - np.outer(c, c))
        inertial[link] = dict(mass=M, com=c - link_origin[link], I=Icom)

    total = sum(v["mass"] for v in inertial.values())
    print("total mass %.1f g" % (total * 1000))
    for k, v in inertial.items():
        print("  %-15s %6.1f g" % (k, v["mass"] * 1000))

    # ---------------- meshes ----------------
    vis_dir = os.path.join(DESC, "meshes", "visual")
    col_dir = os.path.join(DESC, "meshes", "collision")
    for d in (vis_dir, col_dir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))

    def part_mesh(p, link):
        m = trimesh.load(os.path.join(args.stl_dir, p + ".stl"), force="mesh")
        m.apply_scale(0.001)  # exported in assembly world coordinates, mm
        m.apply_translation(-link_origin[link])
        return m

    visuals = {}     # link -> [(file, color)]
    collisions = {}  # link -> [file]
    for link, parts in LINKS.items():
        groups = {"print": [], "motor": [], "hardware": []}
        collisions[link] = []
        for p in parts:
            m = part_mesh(p, link)
            if is_motor(p):
                groups["motor"].append(m)
            elif is_printed(p):
                groups["print"].append(m)
            else:
                groups["hardware"].append(m)
            if is_motor(p) or is_printed(p):
                hull = m.convex_hull
                hull = decimate(hull, 200)
                fn = "%s_%s.stl" % (link, p.lower())
                hull.export(os.path.join(col_dir, fn))
                collisions[link].append(fn)
        visuals[link] = []
        for g, meshes in groups.items():
            if not meshes:
                continue
            if g == "print" and link == "base_link":
                color = "nylon"
            elif g == "print":
                color = "pla"
            else:
                color = g
            m = trimesh.util.concatenate(meshes)
            m = decimate(m, VISUAL_FACES["print" if g == "print" else "hw"])
            fn = "%s_%s.stl" % (link, g)
            m.export(os.path.join(vis_dir, fn))
            visuals[link].append((fn, color))

    # probe tip (ball centre) in flange_link frame
    Tp = tf_matrix(occs["Pointer_90_1"]["transform"])
    tip_world = Tp @ np.array([v * 0.001 for v in PROBE_TIP_LOCAL_MM] + [1.0])
    tip = tip_world[:3] - link_origin["flange_link"]
    print("probe tip at CAD zero pose (world, mm):", np.round(tip_world[:3] * 1000, 2))

    write_urdf(inertial, joint_info, visuals, collisions, tip)
    write_mjcf(inertial, joint_info, visuals, collisions, tip)


# --------------------------------------------------------------------------
def write_urdf(inertial, joints, visuals, collisions, tip):
    L = []
    a = L.append
    a('<?xml version="1.0"?>')
    a("<!-- TX001 5-DOF robotic arm. Generated by simulation/tools/build_models.py")
    a("     from the Fusion 360 assembly. Do not edit by hand. -->")
    a('<robot name="tx001">')
    for name, rgba in COLORS.items():
        a('  <material name="%s"><color rgba="%s"/></material>' % (name, vec(rgba, 3)))
    for link in LINKS:
        ine = inertial[link]
        I = ine["I"]
        a('  <link name="%s">' % link)
        a("    <inertial>")
        a('      <origin xyz="%s" rpy="0 0 0"/>' % vec(ine["com"]))
        a('      <mass value="%s"/>' % fmt(ine["mass"], 5))
        a('      <inertia ixx="%s" ixy="%s" ixz="%s" iyy="%s" iyz="%s" izz="%s"/>' % tuple(
            fmt(x, 9) for x in (I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2])))
        a("    </inertial>")
        for fn, color in visuals[link]:
            a("    <visual>")
            a('      <geometry><mesh filename="package://tx001_description/meshes/visual/%s"/></geometry>' % fn)
            a('      <material name="%s"/>' % color)
            a("    </visual>")
        for fn in collisions[link]:
            a("    <collision>")
            a('      <geometry><mesh filename="package://tx001_description/meshes/collision/%s"/></geometry>' % fn)
            a("    </collision>")
        a("  </link>")
    a('  <link name="probe_tip"/>')
    for j in joints:
        a('  <joint name="%s" type="%s">' % (j["name"], j["type"]))
        a('    <parent link="%s"/>' % j["parent"])
        a('    <child link="%s"/>' % j["child"])
        a('    <origin xyz="%s" rpy="0 0 0"/>' % vec(j["xyz"]))
        a('    <axis xyz="%s"/>' % vec(j["axis"]))
        if j["type"] == "revolute":
            lo, hi = j["lim"]
            a('    <limit lower="%s" upper="%s" effort="%s" velocity="%s"/>' % (
                fmt(math.radians(lo), 4), fmt(math.radians(hi), 4), fmt(MOTOR_TORQUE), fmt(MOTOR_SPEED)))
        else:
            a('    <limit effort="%s" velocity="%s"/>' % (fmt(MOTOR_TORQUE), fmt(MOTOR_SPEED)))
        a('    <dynamics damping="%s" friction="%s"/>' % (fmt(JOINT_DAMPING), fmt(GEAR_FRICTION)))
        a("  </joint>")
    a('  <joint name="probe_tip_joint" type="fixed">')
    a('    <parent link="flange_link"/>')
    a('    <child link="probe_tip"/>')
    a('    <origin xyz="%s" rpy="0 0 0"/>' % vec(tip))
    a("  </joint>")
    a("</robot>")
    path = os.path.join(DESC, "urdf", "tx001.urdf")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L) + "\n")
    print("wrote", os.path.relpath(path, SIM))


# --------------------------------------------------------------------------
def write_mjcf(inertial, joints, visuals, collisions, tip):
    children = {}
    for j in joints:
        children.setdefault(j["parent"], []).append(j)

    L = []
    a = L.append
    a("<!-- TX001 5-DOF robotic arm for MuJoCo. Generated by simulation/tools/build_models.py")
    a("     from the Fusion 360 assembly. Do not edit by hand; include it from scene.xml. -->")
    a('<mujoco model="tx001">')
    a('  <compiler angle="radian" meshdir="../tx001_description/meshes" autolimits="true"/>')
    a('  <option timestep="0.002" integrator="implicitfast"/>')
    a("  <default>")
    a('    <default class="tx001">')
    a('      <joint damping="%s" frictionloss="%s" armature="%s"/>' % (
        fmt(JOINT_DAMPING), fmt(GEAR_FRICTION), fmt(ROTOR_ARMATURE)))
    a("      <!-- 28BYJ-48: stiff position servo capped at the motor's rated torque -->")
    a('      <position kp="%s" kv="%s" forcerange="-%s %s"/>' % (
        fmt(MOTOR_KP), fmt(MOTOR_KV), fmt(MOTOR_TORQUE), fmt(MOTOR_TORQUE)))
    a('      <default class="visual">')
    a('        <geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/>')
    a("      </default>")
    a('      <default class="collision">')
    a('        <geom type="mesh" group="3" density="0" rgba="0.8 0.3 0.3 0.4" condim="3" friction="0.6"/>')
    a("      </default>")
    a("    </default>")
    a("  </default>")
    a("  <asset>")
    for name, rgba in COLORS.items():
        a('    <material name="%s" rgba="%s" specular="0.3" shininess="0.4"/>' % (name, vec(rgba, 3)))
    for link in LINKS:
        for fn, _ in visuals[link]:
            a('    <mesh name="%s" file="visual/%s"/>' % (fn[:-4], fn))
        for fn in collisions[link]:
            a('    <mesh name="%s" file="collision/%s"/>' % (fn[:-4], fn))
    a("  </asset>")
    a("  <worldbody>")

    def body(link, ind, joint=None):
        p = " " * ind
        pos = joint["xyz"] if joint else np.zeros(3)
        a('%s<body name="%s" pos="%s" childclass="tx001">' % (p, link, vec(pos)))
        ine = inertial[link]
        I = ine["I"]
        a('%s  <inertial pos="%s" mass="%s" fullinertia="%s"/>' % (
            p, vec(ine["com"]), fmt(ine["mass"], 5),
            " ".join(fmt(x, 9) for x in (I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]))))
        if joint:
            rng = ""
            if joint["type"] == "revolute":
                lo, hi = joint["lim"]
                rng = ' range="%s %s"' % (fmt(math.radians(lo), 4), fmt(math.radians(hi), 4))
            a('%s  <joint name="%s" axis="%s"%s/>' % (p, joint["name"], vec(joint["axis"]), rng))
        for fn, color in visuals[link]:
            a('%s  <geom class="visual" mesh="%s" material="%s"/>' % (p, fn[:-4], color))
        for fn in collisions[link]:
            a('%s  <geom class="collision" mesh="%s"/>' % (p, fn[:-4]))
        if link == "flange_link":
            a('%s  <site name="probe_tip" pos="%s" size="0.003" rgba="1 0.4 0 1"/>' % (p, vec(tip)))
        for j in children.get(link, []):
            body(j["child"], ind + 2, j)
        a("%s</body>" % p)

    body("base_link", 4)
    a("  </worldbody>")
    a("  <contact>")
    a("    <!-- the base is welded to the world, so MuJoCo does not filter this")
    a("         parent-child pair by itself; Link 1 turns inside the base ring -->")
    a('    <exclude body1="base_link" body2="turret_link"/>')
    a("  </contact>")
    a("  <actuator>")
    for j in joints:
        a('    <position class="tx001" name="%s" joint="%s"%s/>' % (
            j["name"], j["name"],
            "" if j["type"] == "revolute" else ' ctrlrange="-6.2832 6.2832"'))
    a("  </actuator>")
    a("  <sensor>")
    a('    <framepos name="probe_tip_pos" objtype="site" objname="probe_tip"/>')
    for j in joints:
        a('    <jointpos name="%s_pos" joint="%s"/>' % (j["name"], j["name"]))
    a("  </sensor>")
    a("</mujoco>")
    path = os.path.join(MJ, "tx001.xml")
    os.makedirs(MJ, exist_ok=True)
    open(path, "w").write("\n".join(L) + "\n")
    print("wrote", os.path.relpath(path, SIM))


if __name__ == "__main__":
    main()
