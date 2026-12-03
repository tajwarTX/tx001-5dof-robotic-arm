"""Gymnasium reach task for the TX001 arm in MuJoCo.

The policy moves the Pointer 90 ball tip onto a target point. Each action is a
joint velocity command (scaled to [-1, 1]) that goes through the same
trapezoidal speed and acceleration limits a stepper driver such as AccelStepper
applies, so a policy trained here sends the kind of commands the real motors
can follow.

Targets are sampled across every joint's full range, keeping only poses that
are free of self-collision and keep the tip above the table, so every episode
is solvable. If any joint lags its command by more than ``stall_deg`` (the
sim's version of a stepper skipping steps) the episode ends with a penalty.

    import gymnasium as gym, tx001_env
    env = gym.make("TX001Reach-v0", render_mode="human")
"""
import os

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

SCENE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene.xml")


class MotionProfile:
    """Velocity- and acceleration-limited joint targets, like a stepper driver."""

    def __init__(self, n, vmax, amax):
        self.vmax = np.broadcast_to(np.asarray(vmax, float), (n,)).copy()
        self.amax = np.broadcast_to(np.asarray(amax, float), (n,)).copy()
        self.pos = np.zeros(n)
        self.vel = np.zeros(n)

    def reset(self, q):
        self.pos[:] = q
        self.vel[:] = 0.0

    def step_velocity(self, vcmd, dt):
        vcmd = np.clip(vcmd, -self.vmax, self.vmax)
        self.vel += np.clip(vcmd - self.vel, -self.amax * dt, self.amax * dt)
        self.pos += self.vel * dt
        return self.pos

    def step_position(self, goal, dt):
        err = goal - self.pos
        # fastest speed that can still stop at the goal
        vstop = np.sqrt(2.0 * self.amax * np.abs(err))
        # within a hair of the goal and slow enough to stop: snap onto it
        done = (np.abs(err) < 1e-4) & (np.abs(self.vel) <= self.amax * dt * 2)
        self.step_velocity(np.sign(err) * np.minimum(self.vmax, vstop), dt)
        self.pos[done] = np.asarray(goal, float)[done] if np.ndim(goal) else goal
        self.vel[done] = 0.0
        return self.pos


class TX001ReachEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(self, render_mode=None, control_dt=0.04, episode_seconds=10.0,
                 success_radius=0.005, max_joint_speed=1.0, max_joint_accel=1.0,
                 stall_deg=3.0, min_tip_height=0.03, seed=None):
        self.model = mujoco.MjModel.from_xml_path(SCENE)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.n_sub = max(1, int(round(control_dt / self.model.opt.timestep)))
        self.dt = self.n_sub * self.model.opt.timestep
        self.max_steps = int(episode_seconds / self.dt)
        self.success_radius = success_radius
        self.stall = np.radians(stall_deg)
        self.min_tip_height = min_tip_height

        self.home = self.model.key("home").qpos.copy()
        self.lo = np.where(self.model.jnt_limited, self.model.jnt_range[:, 0], -np.pi)
        self.hi = np.where(self.model.jnt_limited, self.model.jnt_range[:, 1], np.pi)
        self.profile = MotionProfile(self.model.nu, max_joint_speed, max_joint_accel)
        self.vmax = self.profile.vmax.copy()

        self.tip = self.model.site("probe_tip").id
        self.target_body = self.model.body("target").mocapid[0]
        self._scratch = mujoco.MjData(self.model)

        self.action_space = spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)
        obs_dim = 2 * self.model.nq + 9
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float64)
        self._viewer = None
        self._renderer = None
        self._seed = seed

    # ------------------------------------------------------------------
    def valid_pose(self, q):
        """True if pose q is free of self-collision and keeps the tip above the table."""
        s = self._scratch
        s.qpos[:] = q
        s.qvel[:] = 0.0
        mujoco.mj_forward(self.model, s)
        if s.ncon:  # self-collision or collision with the base / table
            return False
        return bool(s.site_xpos[self.tip][2] >= self.min_tip_height)

    def sample_pose(self, rng):
        for _ in range(10000):
            q = rng.uniform(self.lo, self.hi)
            if self.valid_pose(q):
                return q
        raise RuntimeError("no valid pose found")

    def tip_of(self, q):
        s = self._scratch
        s.qpos[:] = q
        mujoco.mj_kinematics(self.model, s)
        return s.site_xpos[self.tip].copy()

    # ------------------------------------------------------------------
    def _obs(self):
        tip = self.data.site_xpos[self.tip]
        return np.concatenate([self.data.qpos, self.data.qvel, tip, self.target,
                               self.target - tip])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._seed)
        self._seed = None
        rng = self.np_random
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        # one joint configuration that reaches the target (for curricula and tests)
        self.goal_qpos = self.sample_pose(rng)
        self.target = self.tip_of(self.goal_qpos)
        self.data.mocap_pos[self.target_body] = self.target
        self.profile.reset(self.data.qpos)
        self.data.ctrl[:] = self.data.qpos
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1.0, 1.0)
        stalled = False
        for _ in range(self.n_sub):
            tgt = self.profile.step_velocity(action * self.vmax, self.model.opt.timestep)
            np.clip(tgt, self.lo, self.hi, out=tgt)
            self.data.ctrl[:] = tgt
            mujoco.mj_step(self.model, self.data)
            if np.any(np.abs(self.data.qpos - tgt) > self.stall):
                stalled = True
                break
        self.steps += 1
        dist = float(np.linalg.norm(self.data.site_xpos[self.tip] - self.target))
        success = dist < self.success_radius
        reward = -dist * 10.0 - 0.01 * float(action @ action)
        if success:
            reward += 10.0
        if stalled:
            reward -= 50.0
        terminated = success or stalled
        truncated = self.steps >= self.max_steps
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, {
            "distance": dist, "success": success, "stalled": stalled}

    def render(self):
        if self.render_mode is None:
            return None
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data)
        return self._renderer.render()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


gym.register(id="TX001Reach-v0", entry_point=TX001ReachEnv, max_episode_steps=250)
