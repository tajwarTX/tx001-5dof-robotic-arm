"""Interactive TX001 demo in the MuJoCo viewer.

The arm tours a set of poses through stepper-style motion profiles, then
repeats. On macOS run it with ``mjpython demo.py`` (ships with the mujoco
package); on Linux and Windows ``python demo.py`` works.

    python demo.py            # every joint across its range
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
    (-144, 62, 90, 92, -180),
    (98, -65, -42, -89, -143),
    (-140, 0, 79, 73, -46),
    (79, 25, -103, -88, -150),
    (-141, -16, 119, 72, -180),
    (34, 29, -88, -91, -138),
    (-167, 70, 95, 96, 0),
    (0, 0, 0, 0, 0),
]


def tour(model, data, viewer, poses, hold=1.0):
    """Drive through poses in real time, syncing the viewer at about 60 fps."""
    home = model.key("home").qpos.copy()
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    profile = MotionProfile(model.nu, vmax=1.0, amax=1.0)
    profile.reset(data.qpos)
    dt = model.opt.timestep
    while viewer.is_running():
        for pose in poses:
            goal = home + np.radians(pose)
            settled_at = None
            while viewer.is_running():
                frame_start = time.time()
                sim_end = data.time + 1.0 / 60.0
                while data.time < sim_end:
                    data.ctrl[:] = profile.step_position(goal, dt)
                    mujoco.mj_step(model, data)
                viewer.sync()
                if settled_at is None and np.allclose(profile.pos, goal) and not profile.vel.any():
                    settled_at = data.time
                if settled_at is not None and data.time - settled_at > hold:
                    break
                time.sleep(max(0.0, 1.0 / 60.0 - (time.time() - frame_start)))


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
        tour(model, data, viewer, TOUR)


if __name__ == "__main__":
    main()
