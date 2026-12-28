"""Simulate the stored plan through the PyBullet camera and the DINO network: python run_quad_dino.py [ours|CE|nonrobust] [rollouts], see --help"""

import sys

from vision_sls.experiments import main

if __name__ == "__main__":
    sys.exit(main(scenario="quadrotor", simulate_only=True))
