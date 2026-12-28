"""Solve time and tube cost for longer horizons, of our solver and of MOSEK: the data of Fig. 3 (a, b).

    python measure_scaling.py                        # half an hour or more, needs a MOSEK licence
    python measure_scaling.py --horizons 20 --tubes riccati

Writes data/scaling.json after every solve and keeps what is there for other horizons. plot.py --measured draws it. Times depend
on the computer: do nothing else on it meanwhile.
"""

import argparse
import json
import platform
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.scenarios import light_dark

OUTPUT = Path("data/scaling.json")


def measure(horizon: int, tube: str, settings: dict[str, Any]) -> dict[str, float | int | str]:
    """Plan light-dark from its first start, as in main_light_dark.py and run_benchmark_SDP.py."""
    options = {**settings, **({"tube": "mosek", "parallel": False} if tube == "mosek" else {})}
    scenario = replace(light_dark(), N=horizon)
    solver = scenario.make_solver(ExperimentConfig("light-dark", solver=options))
    start = time.perf_counter()
    solution = solver.solve(scenario.x0, scenario.xG, scenario.obstacles)
    return {"seconds": time.perf_counter() - start, "tube_cost": float(solution.cost_tube),
            "iterations": int(solution.iterations) + 1, "status": solution.status.value}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 30, 40, 50, 60])
    parser.add_argument("--tubes", choices=("riccati", "mosek"), nargs="+", default=["riccati", "mosek"])
    parser.add_argument("--config", type=Path, help="experiment file with other solver settings, such as those of the paper")
    args = parser.parse_args()
    settings = ExperimentConfig.load(args.config).solver if args.config else {}
    results = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    results["computer"] = platform.platform()
    OUTPUT.parent.mkdir(exist_ok=True)
    if "riccati" in args.tubes:
        measure(20, "riccati", settings)  # compiles the recursions, which would count in the first time
    for horizon in args.horizons:
        for tube in args.tubes:
            result = measure(horizon, tube, settings)
            results.setdefault(tube, {})[str(horizon)] = result
            OUTPUT.write_text(json.dumps(results, indent=2) + "\n")
            print(f"N = {horizon}, {tube}: {result['seconds']:.2f} s, tube cost {result['tube_cost']:.3f}, {result['status']}", flush=True)


if __name__ == "__main__":
    main()
