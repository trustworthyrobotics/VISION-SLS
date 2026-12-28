"""Plan: python main_quad10d_perception.py [ours|CE|nonrobust], see --help"""

import sys

from vision_sls.experiments import main

if __name__ == "__main__":
    sys.exit(main(scenario="quadrotor"))
