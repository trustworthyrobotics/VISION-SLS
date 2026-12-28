"""Light-dark with the tube as one SDP (MOSEK), then 10 rollouts: python run_benchmark_SDP.py, see --help

Needs a MOSEK licence. Writes data/light-dark_SDP.npz and data/rollout_SDP.npz."""

import sys

from vision_sls.experiments import main

if __name__ == "__main__":
    sys.exit(main(scenario="light-dark", experiment_file="light-dark-sdp.yaml",
                  names=("light-dark_SDP", "rollout_SDP")))
