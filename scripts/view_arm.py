"""Open the robot arm in the MuJoCo viewer.

Drag the sliders in the Control panel (right side) to move each joint.
"""
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE = Path(__file__).resolve().parent.parent / "mujoco" / "scene.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)  # start straight up, gripper closed

print("Joints you can control:")
for i in range(model.nu):
    low, high = model.actuator_ctrlrange[i]
    print(f"  {model.actuator(i).name:<11} {low:+.2f} to {high:+.2f} rad")

mujoco.viewer.launch(model, data)
