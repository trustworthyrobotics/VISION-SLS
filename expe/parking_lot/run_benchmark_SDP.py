"""The parking lot benchmark with the tube as one SDP (MOSEK): python run_benchmark_SDP.py, see --help

Needs a MOSEK licence. An earlier set-up of the parking lot, see scenarios.parking_lot_sdp.
Writes data/unicycle_of_perception_SDP.npz."""

import sys

from vision_sls.experiments import main

if __name__ == "__main__":
    sys.exit(main(scenario="parking-lot-sdp", experiment_file="parking-lot-sdp.yaml"))
