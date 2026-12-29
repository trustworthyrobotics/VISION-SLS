"""Compare the plans of two runs of light-dark, such as that of the SDP with ours:

    python expe/light-dark/compare_result.py results/light-dark-sdp results/light-dark
"""

import argparse
from pathlib import Path

import numpy as np

KEYS = ("nominal_traj", "nominal_input", "backoff")
ATOL = 2e-3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs=2, help="the --output of two runs")
    first, second = (np.load(folder / "data/light-dark.npz") for folder in parser.parse_args().results)
    close = {key: first[key].shape == second[key].shape and np.allclose(first[key], second[key], atol=ATOL) for key in KEYS}
    for key, result in close.items():
        print(f"{key}: {'close' if result else 'not close'}")
    print(f"all_close: {all(close.values())}")


if __name__ == "__main__":
    main()
