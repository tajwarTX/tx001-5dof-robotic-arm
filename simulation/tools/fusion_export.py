"""Fusion 360 script: export the TX001 assembly for simulation.

Run from Fusion's Scripts and Add-Ins dialog (or any Fusion API runner) with the
"ROS Robotic Arm Assembly" document open. It only reads the design: nothing is
modified or saved.

Writes to OUT_DIR:
  stl/<occurrence>.stl     one binary STL per top-level occurrence (all visible
                           bodies, nested ones included) in assembly world
                           coordinates, millimetres
  fusion_export.json       per-occurrence world transform and mass properties,
                           plus origin, axis and limits of every revolute joint

build_models.py turns this export into the URDF, the MuJoCo model and meshes.
"""
import json
import math
import os
import re
import struct

import adsk.core
import adsk.fusion

OUT_DIR = os.path.expanduser("~/Robotic Arm Print Files/sim_export")
DOC_PREFIX = "ROS Robotic Arm Assembly"


def _slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _bodies(occ):
    """Visible bodies of an occurrence and its children, as assembly proxies."""
    for b in occ.bRepBodies:
        if b.isVisible:
            yield b
    for child in occ.childOccurrences:
        if child.isLightBulbOn:
            yield from _bodies(child)


def _write_world_stl(occ, path):
    tris = []
    for body in _bodies(occ):
        calc = body.meshManager.createMeshCalculator()
        calc.setQuality(adsk.fusion.TriangleMeshQualityOptions.NormalQualityTriangleMesh)
        mesh = calc.calculate()
        xyz = mesh.nodeCoordinatesAsDouble
        idx = mesh.nodeIndices
        for t in range(0, len(idx), 3):
            tris.append([tuple(xyz[3 * i + k] * 10.0 for k in range(3)) for i in idx[t:t + 3]])
    with open(path, "wb") as f:
        f.write(b"TX001 world-frame mesh (mm)".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for tri in tris:
            f.write(struct.pack("<3f", 0.0, 0.0, 0.0))
            for p in tri:
                f.write(struct.pack("<3f", *p))
            f.write(b"\0\0")


def run(_context: str):
    app = adsk.core.Application.get()
    docs = [d for d in app.documents
            if d.name.startswith(DOC_PREFIX) and "geared" not in d.name]
    if not docs:
        raise RuntimeError("Open the '%s' document first" % DOC_PREFIX)
    design = adsk.fusion.Design.cast(docs[0].products.itemByProductType("DesignProductType"))
    root = design.rootComponent
    os.makedirs(os.path.join(OUT_DIR, "stl"), exist_ok=True)

    data = {"document": docs[0].name, "units": "cm, kg, kg*cm^2 (Fusion API)",
            "occurrences": {}, "joints": {}}
    for occ in root.occurrences:
        name = _slug(occ.name)
        _write_world_stl(occ, os.path.join(OUT_DIR, "stl", name + ".stl"))
        props = occ.getPhysicalProperties(adsk.fusion.CalculationAccuracy.HighCalculationAccuracy)
        _, ixx, iyy, izz, ixy, iyz, ixz = props.getXYZMomentsOfInertia()
        data["occurrences"][name] = {
            "component": occ.component.name,
            "transform": list(occ.transform2.asArray()),
            "mass": props.mass,
            "volume": props.volume,
            "com": list(props.centerOfMass.asArray()),
            # inertia tensor about the world origin (off-diagonals are tensor entries)
            "inertia_origin": [ixx, iyy, izz, ixy, iyz, ixz],
        }

    for j in root.asBuiltJoints:
        motion = j.jointMotion
        if motion.jointType != adsk.fusion.JointTypes.RevoluteJointType:
            continue
        lim = motion.rotationLimits
        data["joints"][j.name] = {
            "parent": j.occurrenceTwo.name,
            "child": j.occurrenceOne.name,
            "origin": list(j.geometry.origin.asArray()),
            "axis": list(motion.rotationAxisVector.asArray()),
            "value_deg": math.degrees(motion.rotationValue),
            "min_deg": math.degrees(lim.minimumValue) if lim.isMinimumValueEnabled else None,
            "max_deg": math.degrees(lim.maximumValue) if lim.isMaximumValueEnabled else None,
        }

    with open(os.path.join(OUT_DIR, "fusion_export.json"), "w") as f:
        json.dump(data, f, indent=1)
    print("Exported %d occurrences and %d revolute joints to %s"
          % (len(data["occurrences"]), len(data["joints"]), OUT_DIR))
