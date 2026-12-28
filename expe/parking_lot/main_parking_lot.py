"""Plan: python main_parking_lot.py [ours|CE|nonrobust], see --help"""

import sys

from vision_sls.experiments import main

if __name__ == "__main__":
    sys.exit(main(scenario="parking-lot"))
