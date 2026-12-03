#!/usr/bin/env python3
"""Render README images of the MuJoCo model (needs an offscreen GL, e.g. MUJOCO_GL=egl).

    MUJOCO_GL=egl python3 render_previews.py
"""
import os
import sys

import mujoco
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mujoco"))
from tx001_env import SCENE, MotionProfile  # noqa: E402
from demo import TOUR  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "docs", "images")


def camera(azimuth, elevation, distance, lookat):
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    cam.lookat[:] = lookat
    return cam


def main():
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    home = model.key("home").qpos.copy()
    model.body("target").pos[:] = (0, 0, -1)  # hide the reach target
    data.mocap_pos[0] = (0, 0, -1)

    # still renders
    r = mujoco.Renderer(model, 1080, 1440)
    cam = camera(140, -18, 0.62, (0.0, 0.03, 0.2))
    for name, pose, opt in [
        ("sim-mujoco-collision.png", (90, 0, 0, -30, 180), "collision"),
    ]:
        data.qpos[:] = home + np.radians(pose)
        mujoco.mj_forward(model, data)
        vopt = mujoco.MjvOption()
        if opt == "collision":
            vopt.geomgroup[:] = 0
            vopt.geomgroup[0] = vopt.geomgroup[3] = 1
        r.update_scene(data, cam, vopt)
        Image.fromarray(r.render()).save(os.path.join(OUT, name))
        print("wrote", name)
    r.close()

    # animated tour
    r = mujoco.Renderer(model, 360, 480)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.mocap_pos[0] = (0, 0, -1)
    profile = MotionProfile(model.nu, vmax=1.0, amax=1.0)
    profile.reset(data.qpos)
    frames, fps, dt = [], 10, model.opt.timestep
    steps_per_frame = int(round(1.0 / fps / dt))
    k = 0
    for pose in TOUR[1:] + TOUR[:1]:
        goal = home + np.radians(pose)
        for _ in range(int(3.5 / dt)):
            data.ctrl[:] = profile.step_position(goal, dt)
            mujoco.mj_step(model, data)
            if k % steps_per_frame == 0:
                r.update_scene(data, camera(140, -18, 0.62, (0.0, 0.03, 0.2)))
                frames.append(Image.fromarray(r.render()).quantize(colors=96, method=Image.Quantize.MEDIANCUT))
            k += 1
    frames[0].save(os.path.join(OUT, "sim-mujoco-tour.gif"), save_all=True,
                   append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print("wrote sim-mujoco-tour.gif (%d frames)" % len(frames))


if __name__ == "__main__":
    main()
