"""Point-and-click reaching: double-click inside the square pad and the arm goes there.

    mjpython click_reach.py           # macOS (python on Linux/Windows)
    mjpython click_reach.py --stock   # real 28BYJ-48 torque (tiny reachable area)

Controls in the viewer:
    double-click on the pad   set a new target (green ball); the probe tip goes there
    Up / Down arrow           raise / lower the pad by 2 cm
    H                         return to home

The arm solves inverse kinematics for the probe tip (damped least squares with
random restarts, rejecting self-colliding solutions), then moves there through
the same stepper motion profile as the rest of the sim. By default the motors
get 2 N*m so every point on the pad can be held.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from tx001_env import SCENE, MotionProfile

PAD_HALF = 0.20          # m, half-width of the clickable square
PAD_Z0, PAD_STEP = 0.15, 0.02
PAD_ZMIN, PAD_ZMAX = 0.03, 0.39
KEY_UP, KEY_DOWN, KEY_H = 265, 264, 72


def build_model(stock):
    spec = mujoco.MjSpec.from_file(SCENE)
    world = spec.worldbody
    pad = world.add_body(name="pad", mocap=True, pos=[0, 0, PAD_Z0])
    pad.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PAD_HALF, PAD_HALF, 0.0005],
                 rgba=[0.2, 0.6, 1.0, 0.18], contype=0, conaffinity=0)
    for sx, sy, hx, hy in [(0, 1, PAD_HALF, 0.0015), (0, -1, PAD_HALF, 0.0015),
                           (1, 0, 0.0015, PAD_HALF), (-1, 0, 0.0015, PAD_HALF)]:
        pad.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, 0.001],
                     pos=[sx * PAD_HALF, sy * PAD_HALF, 0], rgba=[0.2, 0.6, 1.0, 0.9],
                     contype=0, conaffinity=0)
    model = spec.compile()
    if not stock:
        model.actuator_forcerange[:] = [-2.0, 2.0]
        model.actuator_gainprm[:, 0] = 150.0    # stiffer servo for millimetre accuracy
        model.actuator_biasprm[:, 1] = -150.0
        model.actuator_biasprm[:, 2] = -0.5
    return model


class IK:
    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.tip = model.site("probe_tip").id
        self.lo = np.where(model.jnt_limited, model.jnt_range[:, 0], -np.pi)
        self.hi = np.where(model.jnt_limited, model.jnt_range[:, 1], np.pi)
        self.home = model.key("home").qpos.copy()
        self.rng = np.random.default_rng(0)

    def _solve_from(self, q, target, iters=150):
        m, d = self.m, self.d
        J = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err = target - d.site_xpos[self.tip]
            if np.linalg.norm(err) < 2e-4:
                break
            mujoco.mj_jacSite(m, d, J, None, self.tip)
            JJt = J @ J.T + 1e-4 * np.eye(3)
            dq = J.T @ np.linalg.solve(JJt, err)
            # use the spare degrees of freedom to stay close to home
            N = np.eye(m.nv) - J.T @ np.linalg.solve(JJt, J)
            dq += 0.05 * N @ (self.home - q)
            q = np.clip(q + dq, self.lo, self.hi)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        return q, float(np.linalg.norm(target - d.site_xpos[self.tip])), d.ncon

    def solve(self, target, q_now):
        seeds = [q_now, self.home] + [self.rng.uniform(self.lo, self.hi) for _ in range(12)]
        best = None
        for s in seeds:
            q, err, ncon = self._solve_from(s.copy(), target)
            # prefer collision-free, then accurate, then a short move
            score = (ncon > 0, round(err, 3), np.abs(q - q_now).sum())
            if best is None or score < best[0]:
                best = (score, q, err, ncon)
        return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", action="store_true", help="use the real 28BYJ-48 torque")
    args = ap.parse_args()

    model = build_model(args.stock)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    pad_body = model.body("pad").id
    pad_mocap = model.body("pad").mocapid[0]
    target_mocap = model.body("target").mocapid[0]
    ik = IK(model)
    profile = MotionProfile(model.nu, vmax=1.0, amax=2.0)
    profile.reset(data.qpos)
    goal = data.qpos.copy()
    mujoco.mj_forward(model, data)
    data.mocap_pos[target_mocap] = data.site_xpos[ik.tip]

    keys = []
    viewer = mujoco.viewer.launch_passive(model, data, key_callback=keys.append)
    print("Double-click on the blue pad to send the arm there. Up/Down moves the pad, H goes home.")
    dt = model.opt.timestep
    with viewer:
        while viewer.is_running():
            frame_start = time.time()
            with viewer.lock():
                # keyboard
                while keys:
                    k = keys.pop(0)
                    z = data.mocap_pos[pad_mocap][2]
                    if k == KEY_UP:
                        data.mocap_pos[pad_mocap][2] = min(PAD_ZMAX, z + PAD_STEP)
                    elif k == KEY_DOWN:
                        data.mocap_pos[pad_mocap][2] = max(PAD_ZMIN, z - PAD_STEP)
                    elif k == KEY_H:
                        goal = ik.home.copy()
                        data.mocap_pos[target_mocap] = (0, 0, -1)
                # mouse: a double-click on the pad selects it; turn that into a target
                if viewer.perturb.select == pad_body:
                    hit = data.xpos[pad_body] + data.xmat[pad_body].reshape(3, 3) @ viewer.perturb.localpos
                    hit[2] = data.mocap_pos[pad_mocap][2]
                    viewer.perturb.select = 0
                    viewer.perturb.active = 0
                    data.mocap_pos[target_mocap] = hit
                    goal, err, ncon = ik.solve(hit, data.qpos.copy())
                    print("target (%.0f, %.0f, %.0f) mm -> %s" % (
                        *(hit * 1000),
                        "reachable" if err < 0.002 and not ncon else
                        "closest reachable point, %.0f mm away" % (err * 1000)))
                sim_end = data.time + 1.0 / 60.0
                while data.time < sim_end:
                    data.ctrl[:] = profile.step_position(goal, dt)
                    mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, 1.0 / 60.0 - (time.time() - frame_start)))


if __name__ == "__main__":
    main()
