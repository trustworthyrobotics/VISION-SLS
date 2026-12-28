"""Plan the hardware experiment (variant CE by default): python turtlebot_plan.py [ours|CE|nonrobust], see --help

Writes data/turtlebot_CE_0.npz, the plan that the robot follows, see the ROS 2 repository."""

import sys

from vision_sls.experiments import main

if __name__ == "__main__":
    sys.exit(main(scenario="turtlebot", experiment_file="turtlebot.yaml"))
