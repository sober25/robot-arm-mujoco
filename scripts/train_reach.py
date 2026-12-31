"""Train the arm to reach the cube, using SAC.

Run it with Ctrl+F5 and watch the score table. The trained brain is saved to
models/reach.zip. Press Ctrl+C in the terminal to stop early and keep what it has learned.
"""
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from reach_env import ReachEnv

# ---------------- SETTINGS ----------------
DECISIONS = 10_000     # how long to train
TEST_EVERY = 1_000     # how often to test it
# ------------------------------------------

BRAIN = Path(__file__).resolve().parent.parent / "models" / "reach"


def test(brain, tries=50):
    """Let the brain try cubes it hasn't trained on. Returns (how many it reached, average miss in mm)."""
    env = ReachEnv()
    reached, misses = 0, []
    for i in range(tries):
        view, _ = env.reset(seed=100_000 + i)  # the same test cubes every time
        done = False
        while not done:
            action, _ = brain.predict(view, deterministic=True)
            view, _, _, done, info = env.step(action)
        reached += int(info["reached"])
        misses.append(info["distance_mm"])
    return reached, np.mean(misses)


class ScoreTable(BaseCallback):
    """Tests the brain every so often and prints a row."""

    def _on_training_start(self):
        self.start = time.time()
        print(" decisions   cubes reached   average miss    time")
        self.print_row()

    def _on_step(self):
        if self.num_timesteps % TEST_EVERY == 0:
            self.print_row()
        return True

    def print_row(self):
        reached, miss = test(self.model)
        minutes = (time.time() - self.start) / 60
        print(f"{self.num_timesteps:10,}   {reached:5} of 50   {miss:9.0f} mm   {minutes:4.1f} min", flush=True)


def main():
    brain = SAC("MlpPolicy", ReachEnv(), learning_starts=1000, gamma=0.95, seed=0)
    try:
        brain.learn(DECISIONS, callback=ScoreTable())
    except KeyboardInterrupt:
        print("Stopped early.")
    BRAIN.parent.mkdir(exist_ok=True)
    brain.save(BRAIN)
    print("Saved the trained brain to models/reach.zip")


if __name__ == "__main__":
    main()
