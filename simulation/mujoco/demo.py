"""Interactive TX001 demo in the MuJoCo viewer.

The arm tours a set of poses through stepper-style motion profiles, then
repeats. On macOS run it with ``mjpython demo.py`` (ships with the mujoco
package); on Linux and Windows ``python demo.py`` works.

    python demo.py            # tour of poses the 28BYJ-48s can hold
    python demo.py --reach    # reach random targets (the RL task, solved by
                              # driving to a known joint solution)
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from tx001_env import SCENE, MotionProfile, TX001ReachEnv

# joint offsets from home, degrees: yaw, shoulder, elbow, wrist pitch, roll
TOUR = [
    (0, 0, 0, 0, 0),
    (90, 0, 0, -30, 180),
    (90, 2, 2, 0, 180),
    (-90, -2, -2, 15, 0),
    (-90, 0, 0, 30, -180),
    (0, 0, 3, -15, 0),
]


def tour(model, data, viewer):
    home = model.key("home").qpos.copy()
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    profile = MotionProfile(model.nu, vmax=1.0, amax=1.0)
    profile.reset(data.qpos)
    dt = model.opt.timestep
    while viewer.is_running():
        for pose in TOUR:
            goal = home + np.radians(pose)
            t_end = data.time + 6.0
            while viewer.is_running() and data.time < t_end:
                start = time.time()
                data.ctrl[:] = profile.step_position(goal, dt)
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(max(0.0, dt - (time.time() - start)))


def reach(viewer_env):
    env = viewer_env
    while True:
        env.reset()
        for _ in range(env.max_steps):
            a = np.clip(2.0 * (env.goal_qpos - env.data.qpos) / env.vmax, -1, 1)
            _, _, term, trunc, info = env.step(a)
            time.sleep(env.dt)
            if term or trunc:
                break
        print("distance %.1f mm  success=%s" % (info["distance"] * 1000, info["success"]))
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reach", action="store_true")
    args = ap.parse_args()
    if args.reach:
        reach(TX001ReachEnv(render_mode="human"))
        return
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        tour(model, data, viewer)


if __name__ == "__main__":
    main()
