"""Move the probe tip anywhere in 3D: drag the green ball, and the arm follows it.

    mjpython click_reach.py           # macOS (python on Linux/Windows)
    mjpython click_reach.py --stock   # real 28BYJ-48 torque (tiny reachable area)

Controls in the viewer:
    Left double-click on the floor  send the tip above that spot, at the current height
                                   (a green line and dot show where the target sits)
    W / S                          raise / lower the target 1 cm
    Mouse, drag the green ball:
        double-click the ball to grab it, then
        Ctrl + right-drag          move it up/down and sideways (in the screen plane)
        Ctrl + Shift + right-drag  move it across the table (horizontal plane)
    Arrow keys                     move the ball 1 cm in X / Y
    H                              return to home

The blue wire box is the 3D workspace (30 x 30 cm, 8 to 32 cm high); every point
inside it is reachable without self-collision. The arm
solves inverse kinematics for the probe tip (damped least squares, preferring
collision-free solutions) whenever the ball moves, then drives there through the
same stepper motion profile as the rest of the sim. By default the motors get
2 N*m so every point in the box can be held.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from tx001_env import SCENE, MotionProfile

PAD_HALF = 0.15          # m, half-width of the workspace box
ZMIN, ZMAX = 0.08, 0.32
STEP = 0.01
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_W, KEY_S, KEY_H = 87, 83, 72
BOX_LO = np.array([-PAD_HALF, -PAD_HALF, ZMIN])
BOX_HI = np.array([PAD_HALF, PAD_HALF, ZMAX])


def build_model(stock):
    spec = mujoco.MjSpec.from_file(SCENE)
    world = spec.worldbody
    # wireframe of the 3D workspace
    box = world.add_body(name="workspace")
    c = (BOX_LO + BOX_HI) / 2
    h = (BOX_HI - BOX_LO) / 2
    w = 0.0012
    for axis in range(3):
        for a in (-1, 1):
            for b in (-1, 1):
                pos = c.copy()
                others = [i for i in range(3) if i != axis]
                pos[others[0]] += a * h[others[0]]
                pos[others[1]] += b * h[others[1]]
                size = [w, w, w]
                size[axis] = h[axis]
                box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos,
                             rgba=[0.2, 0.6, 1.0, 0.5], contype=0, conaffinity=0)
    # an invisible, clickable sheet just above the floor: a double-click on it
    # tells us where the cursor ray meets the ground
    click = world.add_body(name="click_floor", pos=[0, 0, 0.0005])
    click.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.5, 1.5, 0.0005],
                   rgba=[1, 1, 1, 0.004], contype=0, conaffinity=0)
    # floor dot and vertical line under the target, so its height is easy to read
    marker = world.add_body(name="marker", mocap=True)
    marker.add_geom(name="marker_dot", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.008, 0.0006, 0],
                    pos=[0, 0, 0.0006], rgba=[0.1, 0.9, 0.2, 0.9], contype=0, conaffinity=0)
    marker.add_geom(name="marker_line", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0012, 0.1, 0],
                    pos=[0, 0, 0.1], rgba=[0.1, 0.9, 0.2, 0.6], contype=0, conaffinity=0)
    # a bigger target ball that is easy to grab with the mouse
    for g in spec.geoms:
        if g.parent.name == "target":
            g.size = [0.012, 0, 0]
            g.rgba = [0.1, 0.9, 0.2, 0.8]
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
        # continuous joints (base yaw, wrist roll) may turn one full revolution each way
        self.lo = np.where(model.jnt_limited, model.jnt_range[:, 0], -2 * np.pi)
        self.hi = np.where(model.jnt_limited, model.jnt_range[:, 1], 2 * np.pi)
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

    def solve(self, target, q_now, restarts=12):
        seeds = [q_now, self.home] + [self.rng.uniform(np.maximum(self.lo, -np.pi), np.minimum(self.hi, np.pi))
                                      for _ in range(restarts)]
        best = None
        for s in seeds:
            q, err, ncon = self._solve_from(s.copy(), target)
            # prefer collision-free, then accurate, then a short move
            score = (ncon > 0, int(err / 0.003), np.abs(q - q_now).sum())  # 3 mm bins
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
    target_mocap = model.body("target").mocapid[0]
    click_body = model.body("click_floor").id
    target_body = model.body("target").id
    marker_mocap = model.body("marker").mocapid[0]
    line_geom = model.geom("marker_line").id
    ik = IK(model)
    profile = MotionProfile(model.nu, vmax=1.0, amax=2.0)
    profile.reset(data.qpos)
    goal = data.qpos.copy()
    mujoco.mj_forward(model, data)
    data.mocap_pos[target_mocap] = np.clip(data.site_xpos[ik.tip], BOX_LO, BOX_HI)
    solved_for = None
    last_report = 0.0

    keys = []
    viewer = mujoco.viewer.launch_passive(model, data, key_callback=keys.append)
    print("Left double-click on the floor inside the blue box to send the tip above that")
    print("spot. W / S raise / lower the target, arrows nudge it 1 cm, H goes home.")
    dt = model.opt.timestep
    with viewer:
        while viewer.is_running():
            frame_start = time.time()
            with viewer.lock():
                tgt = data.mocap_pos[target_mocap]
                # keyboard
                while keys:
                    k = keys.pop(0)
                    step = {KEY_RIGHT: (STEP, 0, 0), KEY_LEFT: (-STEP, 0, 0),
                            KEY_UP: (0, STEP, 0), KEY_DOWN: (0, -STEP, 0),
                            KEY_W: (0, 0, STEP), KEY_S: (0, 0, -STEP)}.get(k)
                    if step is not None:
                        tgt += step
                    elif k == KEY_H:
                        ik.d.qpos[:] = ik.home
                        mujoco.mj_kinematics(model, ik.d)
                        tgt[:] = ik.d.site_xpos[ik.tip]
                # mouse: left double-click selects whatever is under the cursor
                sel = viewer.perturb.select
                if sel > 0 and sel != target_body:
                    hit = data.xpos[sel] + data.xmat[sel].reshape(3, 3) @ viewer.perturb.localpos
                    viewer.perturb.select = 0
                    viewer.perturb.active = 0
                    if sel == click_body:
                        # floor spot under the cursor, keeping the current height
                        tgt[0], tgt[1] = hit[0], hit[1]
                # (dragging the ball moves the mocap target directly)
                np.clip(tgt, BOX_LO, BOX_HI, out=tgt)
                data.mocap_pos[marker_mocap] = (tgt[0], tgt[1], 0.0)
                model.geom_size[line_geom][1] = tgt[2] / 2
                model.geom_pos[line_geom][2] = tgt[2] / 2

                # re-solve whenever the target has moved
                if solved_for is None or np.linalg.norm(tgt - solved_for) > 5e-4:
                    q, err, ncon = ik.solve(tgt.copy(), goal.copy(), restarts=0)
                    if err > 0.003 or ncon:
                        q, err, ncon = ik.solve(tgt.copy(), data.qpos.copy())
                    goal = q
                    solved_for = tgt.copy()
                    if time.time() - last_report > 0.5:
                        last_report = time.time()
                        print("target (%4.0f, %4.0f, %4.0f) mm  %s" % (
                            *(tgt * 1000),
                            "reachable" if err < 0.002 and not ncon else
                            "out of reach, going to the closest point (%.0f mm short)" % (err * 1000)))

                sim_end = data.time + 1.0 / 60.0
                while data.time < sim_end:
                    data.ctrl[:] = profile.step_position(goal, dt)
                    mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, 1.0 / 60.0 - (time.time() - frame_start)))


if __name__ == "__main__":
    main()
