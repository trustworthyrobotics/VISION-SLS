"""Plan, takes hours: python main_G1_of.py, see --help"""

import sys

from vision_sls.experiments import main

if __name__ == "__main__":
    sys.exit(main(scenario="humanoid", experiment_file="humanoid.yaml"))
