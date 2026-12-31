"""The reach task: move the gripper to the cube.

This is the "game" the arm learns to play. It answers three questions:
  What does the arm see?      see()
  What can the arm do?        step(), using action
  What earns points?          score()

Other scripts use this file. You don't run it by itself.
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from ik import ARM_JOINTS, ArmIK, smooth_lean

SCENE = Path(__file__).resolve().parent.parent / "mujoco" / "reach.xml"

MAX_NUDGE = 0.015        # farthest the gripper can move in one decision (m)
PHYSICS_STEPS = 25       # physics steps per decision, so 20 decisions a second
DECISIONS_PER_TRY = 60   # each try lasts 3 seconds
CLOSE_ENOUGH = 0.010     # within 10 mm counts as reaching the cube

# The area the gripper works in: a slice of a ring in front of the base
MIN_DISTANCE, MAX_DISTANCE = 0.170, 0.310
MAX_SIDE_ANGLE = np.radians(75)
MIN_HEIGHT, MAX_HEIGHT = 0.0125, 0.100


class ReachEnv(gym.Env):
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.ik = ArmIK(self.model)
        self.motors = [self.model.actuator(name).id for name in ARM_JOINTS]
        self.joints = [self.model.joint(name).qposadr[0] for name in ARM_JOINTS]
        self.after_physics_step = None  # watch_reach.py uses this to draw

        # 3 numbers out: how far to nudge the gripper in x, y, z (-1 to 1)
        self.action_space = gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32)
        # 9 numbers in: gripper x, y, z, cube x, y, z, and the gap between them
        self.observation_space = gym.spaces.Box(-10, 10, shape=(9,), dtype=np.float32)

    # ---------- what the arm sees ----------

    def see(self):
        gripper = self.data.site("grasp").xpos
        return (np.concatenate([gripper, self.cube, self.cube - gripper]) * 10).astype(np.float32)

    def distance(self):
        """How far the gripper is from the cube (m)."""
        return np.linalg.norm(self.cube - self.data.site("grasp").xpos)

    # ---------- what earns points ----------

    def score(self):
        reward = -10 * self.distance()       # closer is better: 100 mm away scores -1
        if self.distance() < CLOSE_ENOUGH:
            reward += 1                      # bonus for being there
        return reward

    # ---------- one try ----------

    def reset(self, seed=None, options=None):
        """Start a new try: put the arm and the cube in random spots."""
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.decisions = 0

        self.cube = self.random_spot(MIN_HEIGHT, MIN_HEIGHT)
        self.data.mocap_pos[0] = self.cube
        self.target = self.random_spot(0.05, MAX_HEIGHT)
        self.angles = self.ik.solve(self.target, smooth_lean(self.target))
        self.data.qpos[self.joints] = self.angles
        self.data.ctrl[self.motors] = self.angles
        mujoco.mj_forward(self.model, self.data)
        return self.see(), {}

    def step(self, action):
        """Do one decision: nudge the gripper, run the physics, and score it."""
        self.target = keep_in_area(self.target + np.clip(action, -1, 1) * MAX_NUDGE)
        angles = self.ik.solve(self.target, smooth_lean(self.target), guess=self.angles)
        if angles is not None:
            self.angles = angles
            self.data.ctrl[self.motors] = angles

        for _ in range(PHYSICS_STEPS):
            mujoco.mj_step(self.model, self.data)
            if self.after_physics_step:
                self.after_physics_step()

        self.decisions += 1
        out_of_time = self.decisions >= DECISIONS_PER_TRY
        info = {"distance_mm": self.distance() * 1000, "reached": self.distance() < CLOSE_ENOUGH}
        return self.see(), self.score(), False, out_of_time, info

    def random_spot(self, low, high):
        distance = self.np_random.uniform(MIN_DISTANCE, MAX_DISTANCE)
        side = self.np_random.uniform(-MAX_SIDE_ANGLE, MAX_SIDE_ANGLE)
        height = self.np_random.uniform(low, high)
        return np.array([distance * np.cos(side), distance * np.sin(side), height])


def keep_in_area(point):
    """Move a point back inside the work area if it went outside."""
    distance = np.clip(np.hypot(point[0], point[1]), MIN_DISTANCE, MAX_DISTANCE)
    side = np.clip(np.arctan2(point[1], point[0]), -MAX_SIDE_ANGLE, MAX_SIDE_ANGLE)
    height = np.clip(point[2], MIN_HEIGHT, MAX_HEIGHT)
    return np.array([distance * np.cos(side), distance * np.sin(side), height])
