"""Gripper test: can the gripper hold a cube?

1. The arm holds still with the open gripper around a cube on a post.
2. The gripper closes.
3. The post drops away, so only the grip is holding the cube.
4. The arm shakes the cube.

Change the numbers in SETTINGS, save, and run again with Ctrl+F5.
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# ---------------- SETTINGS ----------------
CUBE_SIZE_MM = 25      # width of the cube (20 to 40)
CUBE_MASS_G = 20       # weight of the cube
FINGER_FRICTION = 0.4  # 0.4 is a guess for bare PLA, rubber pads are nearer 1.0
SHAKE_DEG = 12         # how far the base swings each way
SHAKES_PER_SEC = 1.5
# ------------------------------------------

# When each part of the test starts (seconds)
CLOSE, DROP_POST, SHAKE, END = 1.0, 3.0, 5.0, 9.0
DRAW_EVERY = 8  # redraw the window about 60 times a second
MAX_SLIP_MM = 5  # more than this counts as a fail

# Joint angles (degrees) that point the gripper straight down
POSE = {"shoulder": 25, "elbow": 65, "wrist_bend": 90}
OPEN = 50
GRIPPER_JOINTS = ["gripper", "gear_b", "bar_a", "bar_b", "finger_a", "finger_b"]

SCENE = Path(__file__).resolve().parent.parent / "mujoco" / "gripper_test.xml"


def setup():
    """Load the scene, apply the settings, and put everything in its start position."""
    if not 20 <= CUBE_SIZE_MM <= 40:
        sys.exit("CUBE_SIZE_MM must be between 20 and 40.")
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)

    half = CUBE_SIZE_MM / 2000  # MuJoCo uses half the width, in metres
    mass = CUBE_MASS_G / 1000
    model.geom("cube").size[:] = half
    model.geom("cube").rbound[:] = half * 3**0.5
    model.body("cube").mass[:] = mass
    model.body("cube").inertia[:] = mass * (2 * half) ** 2 / 6
    for i in range(model.ngeom):
        if model.geom(i).name.startswith("finger"):
            model.geom_friction[i, 0] = FINGER_FRICTION
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetData(model, data)

    for name, angle in POSE.items():
        data.joint(name).qpos[0] = np.radians(angle)
        data.actuator(name).ctrl[0] = np.radians(angle)
    for name in GRIPPER_JOINTS:
        data.joint(name).qpos[0] = np.radians(OPEN)
    data.actuator("gripper").ctrl[0] = np.radians(OPEN)

    # Put the cube between the fingertips, with the post just under it
    mujoco.mj_kinematics(model, data)
    spot = data.site("grasp").xpos + [0, 0, 0.003]
    data.joint("cube").qpos[:] = [*spot, 1, 0, 0, 0]
    post_height = spot[2] - half
    model.geom("post").size[2] = post_height / 2
    model.geom("post").rbound[:] = post_height
    data.mocap_pos[0] = [spot[0], spot[1], post_height / 2]
    mujoco.mj_forward(model, data)
    return model, data


def control(data, dt):
    """Decide what the motors should do at this moment."""
    t = data.time
    if t > CLOSE:  # close over 0.8 seconds
        progress = min((t - CLOSE) / 0.8, 1)
        data.actuator("gripper").ctrl[0] = np.radians(OPEN) * (1 - progress)
    if t > DROP_POST:  # lower the post through the table
        data.mocap_pos[0, 2] = max(data.mocap_pos[0, 2] - 0.2 * dt, -0.1)
    if SHAKE < t < END:
        wave = 2 * np.pi * SHAKES_PER_SEC * (t - SHAKE)
        data.actuator("base_yaw").ctrl[0] = np.radians(SHAKE_DEG) * np.sin(wave)
        data.actuator("shoulder").ctrl[0] = np.radians(POSE["shoulder"] - 3 * (1 - np.cos(wave)))
    elif t >= END:
        data.actuator("base_yaw").ctrl[0] = 0
        data.actuator("shoulder").ctrl[0] = np.radians(POSE["shoulder"])


def cube_in_gripper(data):
    """Where the cube is, measured from the gripper (mm). It changes if the cube slips."""
    gripper = data.body("gripper_body")
    return gripper.xmat.reshape(3, 3).T @ (data.body("cube").xpos - gripper.xpos) * 1000


def main():
    model, data = setup()
    dt = model.opt.timestep
    show = "--no-viewer" not in sys.argv
    viewer = mujoco.viewer.launch_passive(model, data) if show else None

    messages = [
        (0, "Gripper open around the cube"),
        (CLOSE, "Closing"),
        (DROP_POST, "Dropping the post"),
        (SHAKE, "Shaking"),
    ]
    start = None
    worst = 0
    step = 0
    clock = time.time()
    while data.time < END + 0.5:
        if viewer and not viewer.is_running():
            return
        while messages and data.time >= messages[0][0]:
            print(f"{data.time:4.1f} s  {messages.pop(0)[1]}")
        control(data, dt)
        mujoco.mj_step(model, data)
        if data.time >= DROP_POST - 0.05:
            if start is None:
                start = cube_in_gripper(data)
            worst = max(worst, np.linalg.norm(cube_in_gripper(data) - start))
        step += 1
        if viewer and step % DRAW_EVERY == 0:
            viewer.sync()
            time.sleep(max(0, clock + data.time - time.time()))

    result = "PASS" if worst < MAX_SLIP_MM else "FAIL"
    print(f"\n{result}: the cube moved {worst:.1f} mm in the grip (limit {MAX_SLIP_MM} mm)")
    print(f"Gripper motor: {abs(data.actuator('gripper').force[0]):.3f} of 0.177 Nm")

    if viewer:
        print("Close the viewer window to finish.")
        while viewer.is_running():
            mujoco.mj_step(model, data, DRAW_EVERY)
            viewer.sync()
            time.sleep(dt * DRAW_EVERY)


if __name__ == "__main__":
    main()
