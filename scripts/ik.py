"""Inverse kinematics (IK): work out the joint angles that put the gripper at a point.

Other scripts use this file. You don't run it by itself.
"""
import mujoco
import numpy as np

ARM_JOINTS = ["base_yaw", "shoulder", "elbow", "wrist_bend"]
START_GUESS = np.radians([0, 25, 65, 90])


class ArmIK:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)  # a private copy, so solving never moves the real arm
        self.qpos = [model.joint(name).qposadr[0] for name in ARM_JOINTS]
        self.dofs = [model.joint(name).dofadr[0] for name in ARM_JOINTS]
        self.limits = np.array([model.joint(name).range for name in ARM_JOINTS])
        self.site = model.site("grasp").id

    def solve(self, target, lean=0.0, guess=START_GUESS):
        """Joint angles (radians) that put the gripper at target.

        target: [x, y, z] in metres
        lean:   0 points straight down, + leans the fingers away from the base (radians)
        guess:  joint angles to start searching from
        Returns 4 angles in ARM_JOINTS order, or None if the arm can't get there.
        """
        angles = np.array(guess, dtype=float)
        for _ in range(50):
            # 1. Where would the gripper be with these angles?
            self.data.qpos[self.qpos] = angles
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

            # 2. How far off is it? Three position errors, and one for direction.
            position_error = target - self.data.site_xpos[self.site]
            lean_error = (np.pi - lean) - angles[1:].sum()  # shoulder + elbow + wrist = 180 - lean
            error = np.append(position_error, lean_error)
            if np.abs(error).max() < 1e-5:
                in_range = (angles >= self.limits[:, 0]) & (angles <= self.limits[:, 1])
                return angles if in_range.all() else None

            # 3. How does each joint move the gripper? (the Jacobian)
            jacobian = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacobian, None, self.site)
            J = np.vstack([jacobian[:, self.dofs], [0, 1, 1, 1]])

            # 4. Change the angles to shrink the error, then try again.
            step = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(4), error)
            angles += np.clip(step, -0.3, 0.3)
        return None

    def best_lean(self, points):
        """The smallest lean (radians) that lets the gripper reach every point, or None."""
        for degrees in [0, 10, -10, 20, -20, 30, -30, 40, 50, 60]:
            lean = np.radians(degrees)
            if all(self.solve(point, lean) is not None for point in points):
                return lean
        return None


def smooth_lean(point):
    """A lean (radians) that suits any point in the work area and changes smoothly.

    best_lean picks from fixed steps, which would make the arm jump while moving freely.
    """
    distance = np.hypot(point[0], point[1])
    lean = np.interp(distance, [0.165, 0.195, 0.225, 0.255, 0.285, 0.315], [-7, 2, 15, 30, 45, 62])
    return np.radians(lean + 170 * (point[2] - 0.0125))
