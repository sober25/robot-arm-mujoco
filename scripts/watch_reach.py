"""Watch the arm try to reach cubes.

Set BRAIN to "random" to see an untrained arm, or "trained" to see what it learned.
Run train_reach.py first to make the trained brain.
"""
import sys
import time
from pathlib import Path

import mujoco.viewer

from reach_env import ReachEnv

# ---------------- SETTINGS ----------------
BRAIN = "trained"   # "trained" or "random"
TRIES = 10          # how many cubes to try
# ------------------------------------------

BRAIN_FILE = Path(__file__).resolve().parent.parent / "models" / "reach.zip"
DRAW_EVERY = 8      # redraw the window about 60 times a second


def main():
    env = ReachEnv()
    brain = None
    if BRAIN == "trained":
        if not BRAIN_FILE.exists():
            sys.exit("No trained brain yet. Run train_reach.py first.")
        from stable_baselines3 import SAC
        brain = SAC.load(BRAIN_FILE)

    viewer = None
    if "--no-viewer" not in sys.argv:
        env.reset(seed=0)
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
        count = 0

        def draw():
            nonlocal count
            count += 1
            if count % DRAW_EVERY == 0:
                if not viewer.is_running():
                    sys.exit("Window closed.")
                viewer.sync()
                time.sleep(DRAW_EVERY * env.model.opt.timestep)

        env.after_physics_step = draw

    reached = 0
    for i in range(TRIES):
        view, _ = env.reset(seed=i)
        done = False
        while not done:
            if brain:
                action, _ = brain.predict(view, deterministic=True)
            else:
                action = env.action_space.sample()  # a random move
            view, _, _, done, info = env.step(action)
        reached += int(info["reached"])
        result = "reached it" if info["reached"] else "missed"
        print(f"Cube {i + 1:2}: {result}, ended {info['distance_mm']:.0f} mm away")
    print(f"\nReached {reached} of {TRIES}")
    if viewer:
        viewer.close()
        time.sleep(1)  # give the window time to shut down


if __name__ == "__main__":
    main()
