"""Simulate the stored humanoid plan, data/G1_robust.npz: python run_G1.py [ours|CE|nonrobust] [rollouts], see --help

Measurements come from the model; PyBullet renders the first rollout to video_frames (opens a window)."""

import sys

from vision_sls.experiments import main

if __name__ == "__main__":
    sys.exit(main(scenario="humanoid", simulate_only=True, experiment_file="humanoid.yaml", video=True))
