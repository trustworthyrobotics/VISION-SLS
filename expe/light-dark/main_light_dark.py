"""Plan and simulate: python main_light_dark.py [ours|CE|nonrobust] [rollouts], see --help"""

import sys

from vision_sls.experiments import main

if __name__ == "__main__":
    sys.exit(main(scenario="light-dark"))
