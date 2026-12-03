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
from click_reach import IK  # noqa: E402
from PIL import ImageDraw, ImageFont  # noqa: E402

# point-to-point targets for the reach GIF (x, y, z in mm), spread over the workspace
REACH_POINTS = [
    (120, 60, 120), (-90, 110, 200), (-130, -40, 90), (40, -130, 260),
    (100, -80, 160), (-20, 140, 110), (0, -60, 300), (130, 120, 220),
]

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

    tour_gif(model, data, home)
    reach_gif(model, data)


def quantize(img):
    return img.quantize(colors=96, method=Image.Quantize.MEDIANCUT)


def save_gif(frames, name, fps):
    frames[0].save(os.path.join(OUT, name), save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0, optimize=True)
    print("wrote %s (%d frames, %.1f MB)" % (name, len(frames),
                                              os.path.getsize(os.path.join(OUT, name)) / 1e6))


def settled(profile, goal):
    return np.allclose(profile.pos, goal) and not profile.vel.any()


def tour_gif(model, data, home, fps=10, hold=0.6):
    """Every joint swept across its range, one pose after another."""
    r = mujoco.Renderer(model, 360, 480)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.mocap_pos[0] = (0, 0, -1)
    profile = MotionProfile(model.nu, vmax=1.0, amax=1.0)
    profile.reset(data.qpos)
    frames, dt = [], model.opt.timestep
    steps_per_frame = int(round(1.0 / fps / dt))
    cam = camera(140, -18, 0.75, (0.0, 0.0, 0.2))
    k = 0
    for pose in TOUR[1:]:
        goal = home + np.radians(pose)
        t_settle = None
        while t_settle is None or data.time - t_settle < hold:
            data.ctrl[:] = profile.step_position(goal, dt)
            mujoco.mj_step(model, data)
            if t_settle is None and settled(profile, goal):
                t_settle = data.time
            if k % steps_per_frame == 0:
                r.update_scene(data, cam)
                frames.append(quantize(Image.fromarray(r.render())))
            k += 1
    r.close()
    save_gif(frames, "sim-mujoco-tour.gif", fps)


def add_sphere(scene, pos, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0, 0]), np.asarray(pos, float),
                        np.eye(3).flatten(), np.asarray(rgba, np.float32))
    scene.ngeom += 1


def reach_gif(model, data, fps=12, hold=0.8):
    """Point-to-point moves: IK to each target, drive there, show the measured tip error."""
    r = mujoco.Renderer(model, 450, 600)
    ik = IK(model)
    tip = ik.tip
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    profile = MotionProfile(model.nu, vmax=1.0, amax=2.0)
    profile.reset(data.qpos)
    targets = [np.array(p) / 1000.0 for p in REACH_POINTS]
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    frames, dt = [], model.opt.timestep
    steps_per_frame = int(round(1.0 / fps / dt))
    cam = camera(135, -24, 0.78, (0.0, 0.0, 0.15))
    trail, errors = [], []
    k = 0
    for i, tgt in enumerate(targets):
        data.mocap_pos[0] = tgt
        goal, _, _ = ik.solve(tgt, data.qpos.copy())
        t_settle, t_start = None, data.time
        while t_settle is None or data.time - t_settle < hold:
            data.ctrl[:] = profile.step_position(goal, dt)
            mujoco.mj_step(model, data)
            if t_settle is None and settled(profile, goal) and (
                    np.abs(data.qvel).max() < 1e-3 or data.time - t_start > 12):
                t_settle = data.time
            if k % (steps_per_frame // 2) == 0:
                trail.append(data.site_xpos[tip].copy())
            if k % steps_per_frame == 0:
                err = np.linalg.norm(data.site_xpos[tip] - tgt) * 1000
                r.update_scene(data, cam)
                for j, other in enumerate(targets):
                    if j != i:
                        add_sphere(r.scene, other, 0.006,
                                   (0.1, 0.9, 0.2, 0.9) if j < i else (1.0, 1.0, 1.0, 0.35))
                for p in trail[-400:]:
                    add_sphere(r.scene, p, 0.0026, (1.0, 0.45, 0.0, 1.0))
                img = Image.fromarray(r.render())
                draw = ImageDraw.Draw(img)
                draw.rectangle((10, 10, 330, 78), fill=(20, 22, 26))
                draw.text((20, 16), "Target %d of %d   (%d, %d, %d) mm" % (
                    i + 1, len(targets), *np.round(tgt * 1000)), fill=(235, 235, 235), font=font)
                reached = t_settle is not None
                draw.text((20, 44), "Tip error  %6.2f mm   %s" % (err, "REACHED" if reached else "moving"),
                          fill=(90, 230, 110) if reached else (255, 190, 90), font=font)
                if errors:
                    draw.rectangle((10, img.height - 36, 400, img.height - 10), fill=(20, 22, 26))
                    draw.text((20, img.height - 31), "Mean settled error over %d targets: %.2f mm"
                              % (len(errors), np.mean(errors)), fill=(200, 200, 200), font=small)
                frames.append(quantize(img))
            k += 1
        errors.append(np.linalg.norm(data.site_xpos[tip] - tgt) * 1000)
        print("target %d  error %.3f mm" % (i + 1, errors[-1]))
    r.close()
    save_gif(frames, "sim-mujoco-reach.gif", fps)
    print("mean settled error %.3f mm, max %.3f mm" % (np.mean(errors), np.max(errors)))

if __name__ == "__main__":
    main()
