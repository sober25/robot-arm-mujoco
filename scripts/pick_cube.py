"""Pick a cube up off the table.

The arm moves above the cube, goes down, closes the gripper, and lifts.
Change the numbers in SETTINGS, save, and run again with Ctrl+F5.
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from ik import ARM_JOINTS, ArmIK

# ---------------- SETTINGS ----------------
CUBE_X_MM = 190     # how far in front of the base
CUBE_Y_MM = 0       # how far to the side (+ is the arm's left)
CUBE_SIZE_MM = 25   # width of the cube (20 to 40)
CUBE_MASS_G = 20
CUBE_TURN_DEG = 0   # turn the cube away from facing the arm
# ------------------------------------------

HOVER = 0.05        # how far above the cube to stop first (m)
LIFT = 0.05         # how high to lift it (m)
OPEN = np.radians(50)
GRIP_TORQUE = 0.08  # how hard the gripper motor squeezes (Nm). Its max is 0.177
CLOSE_SPEED = np.radians(35)
DRAW_EVERY = 8      # redraw the window about 60 times a second

SCENE = Path(__file__).resolve().parent.parent / "mujoco" / "pick_cube.xml"


class PickDemo:
    def __init__(self, show=True):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.ik = ArmIK(self.model)
        self.set_up_cube()
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data) if show else None
        self.clock = time.time()
        self.steps = 0
        self.gripping = False

    def set_up_cube(self):
        """Apply the cube settings and work out the gripper's path."""
        half = CUBE_SIZE_MM / 2000  # MuJoCo uses half the width, in metres
        mass = CUBE_MASS_G / 1000
        self.model.geom("cube").size[:] = half
        self.model.geom("cube").rbound[:] = half * 3**0.5
        self.model.body("cube").mass[:] = mass
        self.model.body("cube").inertia[:] = mass * (2 * half) ** 2 / 6
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)

        self.cube = np.array([CUBE_X_MM / 1000, CUBE_Y_MM / 1000, half])
        self.above = self.cube + [0, 0, HOVER]
        self.lean = self.ik.best_lean([self.cube, self.above])
        if self.lean is None:
            distance = np.hypot(CUBE_X_MM, CUBE_Y_MM)
            sys.exit(f"The arm can't reach that spot ({distance:.0f} mm from the base). Try 165 to 320 mm, in front of the arm.")

        turn = self.ik.solve(self.cube, self.lean)[0] + np.radians(CUBE_TURN_DEG)
        self.data.joint("cube").qpos[:] = [*self.cube, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
        mujoco.mj_forward(self.model, self.data)

    # ---------- small helpers ----------

    def step(self):
        """Move the simulation forward one step and redraw when needed."""
        if self.gripping:
            self.keep_grip()
        mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if self.viewer and self.steps % DRAW_EVERY == 0:
            if not self.viewer.is_running():
                sys.exit("Window closed.")
            self.viewer.sync()
            time.sleep(max(0, self.clock + self.data.time - time.time()))

    def wait(self, seconds):
        end = self.data.time + seconds
        while self.data.time < end:
            self.step()

    def arm_targets(self):
        return np.array([self.data.actuator(name).ctrl[0] for name in ARM_JOINTS])

    def set_arm(self, angles):
        for name, angle in zip(ARM_JOINTS, angles):
            self.data.actuator(name).ctrl[0] = angle

    # ---------- the moves ----------

    def move_joints(self, angles, seconds):
        """Move every joint smoothly to the given angles."""
        begin, t0 = self.arm_targets(), self.data.time
        while self.data.time < t0 + seconds:
            p = smooth((self.data.time - t0) / seconds)
            self.set_arm(begin + p * (angles - begin))
            self.step()
        self.set_arm(angles)

    def move_straight(self, begin, end, seconds):
        """Move the gripper in a straight line from one point to another."""
        t0 = self.data.time
        while self.data.time < t0 + seconds:
            p = smooth((self.data.time - t0) / seconds)
            angles = self.ik.solve(begin + p * (end - begin), self.lean, self.arm_targets())
            if angles is not None:
                self.set_arm(angles)
            self.step()

    def keep_grip(self):
        """Tighten a little whenever the grip feels loose. Runs every step while gripping.

        A turned cube swings straight once it is squeezed or lifted, which loosens the
        grip, so closing once and stopping would drop it.
        """
        gripper = self.data.actuator("gripper")
        if abs(gripper.force[0]) < GRIP_TORQUE:
            gripper.ctrl[0] = max(gripper.ctrl[0] - CLOSE_SPEED * self.model.opt.timestep, 0)

    def close_gripper(self, timeout=4.0):
        """Close until the grip has stayed firm for 0.3 seconds."""
        self.gripping = True
        end = self.data.time + timeout
        last_loose = self.data.time
        while self.data.time < end:
            self.step()
            if abs(self.data.actuator("gripper").force[0]) < 0.8 * GRIP_TORQUE:
                last_loose = self.data.time
            if self.data.time - last_loose > 0.3:
                return True
        return False

    # ---------- the whole pick ----------

    def pick(self):
        print(f"Gripper leaning {np.degrees(self.lean):.0f} degrees")
        print("1. Opening the gripper and moving above the cube")
        self.data.actuator("gripper").ctrl[0] = OPEN
        self.move_joints(self.ik.solve(self.above, self.lean), 2.0)
        self.wait(0.3)

        print("2. Going down")
        self.move_straight(self.above, self.cube, 1.2)
        self.wait(0.3)

        print("3. Closing the gripper")
        felt_it = self.close_gripper()
        print("   Felt the cube" if felt_it else "   Closed without feeling the cube")
        self.wait(0.3)

        print("4. Lifting")
        self.move_straight(self.cube, self.cube + [0, 0, LIFT], 1.2)
        self.wait(2.0)

        raised = (self.data.body("cube").xpos[2] - self.cube[2]) * 1000
        success = raised > 0.7 * LIFT * 1000
        print(f"\n{'PASS' if success else 'FAIL'}: the cube is {raised:.0f} mm off the table")
        return success


def smooth(p):
    """Turn steady progress (0 to 1) into a gentle start and stop."""
    return 3 * p**2 - 2 * p**3


def main():
    demo = PickDemo(show="--no-viewer" not in sys.argv)
    demo.pick()
    if demo.viewer:
        print("Close the viewer window to finish.")
        while demo.viewer.is_running():
            demo.step()


if __name__ == "__main__":
    main()
