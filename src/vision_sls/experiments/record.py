"""Record of a run, stored next to its result: configuration, task, outcome, code, package versions and hardware."""

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path
from typing import Any

import casadi as ca
import numpy as np

from vision_sls.control import measured_step
from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.scenarios import DISTURBANCES, Scenario, make_scenario
from vision_sls.solver.config import SolverConfig
from vision_sls.solver.qp import SOLVER_OPTIONS


def write_record(path: Path, config: ExperimentConfig, **outcome: Any) -> None:
    record = {
        "config": config.to_dict(),
        **outcome,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code": code_version(),
        "packages": package_versions(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "hardware": hardware(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:  # in pieces: the weights of DINOv2 have several GB
        while piece := file.read(1 << 22):
            digest.update(piece)
    return digest.hexdigest()


def describe_array(value: Any) -> Any:
    """Its entries, only the diagonal if there is nothing else, or a hash if there are many."""
    array = np.array(value, dtype=float)
    if array.ndim == 2 and len(array) > 1 and np.array_equal(array, np.diag(np.diag(array))):
        return {"diagonal": describe_array(np.diag(array))}
    if array.size > 100:
        return {"shape": list(array.shape), "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
    return array.tolist()


def coefficients(model: Any) -> dict[str, Any]:
    """All numbers and arrays of a model: its limits, its noise, also a learned noise bound, and its physical constants."""
    names = {name: value for part in reversed(type(model).__mro__) for name, value in vars(part).items()} | vars(model)
    found = {}
    for name, value in sorted(names.items()):
        if name.startswith("_") or isinstance(value, bool):
            continue
        if isinstance(value, (int, float, np.ndarray, ca.DM)):
            found[name] = describe_array(value)
        elif type(value).__module__.startswith("vision_sls.") and hasattr(value, "__dict__"):
            found[name] = coefficients(value)
    return found


def describe_problem(scenario: Scenario, config: ExperimentConfig) -> dict[str, Any]:
    """What the scenario fixes in the code for the plan, and the configuration does not show. Of a new scenario, as the
    solver may change its model."""
    m = scenario.model
    start = scenario.solver_config(config).initialization_file
    files = {"noise_bound_sha256": config.noise_bound, "first_trajectory_sha256": start}  # the files may change
    return {
        "dt": m.dt, "horizon": scenario.N, "integrator": m.discretization_method,
        "observation_delay": 1 - measured_step(1),  # steps from the state to its measurement
        "start": np.ravel(scenario.x0).tolist(), "goal": None if scenario.xG is None else describe_array(scenario.xG),
        "obstacles": [{"center": np.ravel(center).tolist(), "radius": float(radius)} for center, radius in scenario.obstacles],
        "weights": {"Q": describe_array(scenario.Q), "R": describe_array(scenario.R), "Qf": describe_array(scenario.Qf),
                    "regularization": list(scenario.regularization)},
        "model": {"name": type(m).__name__, **coefficients(m)},
        **{name: file_hash(Path(path)) for name, path in files.items() if path},
    }


def describe_task(scenario: Scenario, config: ExperimentConfig) -> dict[str, Any]:
    """The problem, and the disturbances of the rollouts."""
    sampler = DISTURBANCES[config.disturbance] if config.disturbance else scenario.sample
    registered = {sample: name for name, sample in DISTURBANCES.items()}
    return {**describe_problem(scenario, config),
            "disturbance": None if sampler is None else registered.get(sampler, sampler.__name__)}


def plan_settings(solver: Mapping[str, Any], problem: Mapping[str, Any]) -> dict[str, Any]:
    """All that a plan depends on, except for the code: two configurations with the same settings have the same plan. From the
    entries solver and task of a record, or from describe_solver and describe_problem."""
    not_of_the_plan = ("verbose", "save_it_data", "initialization_file")  # the task has the hash of this file
    settings = {"solver": {name: value for name, value in solver.items() if name not in not_of_the_plan},
                "task": {name: value for name, value in problem.items() if name != "disturbance"}}
    return json.loads(json.dumps(settings))  # as read from a record


def describe_solver(config: SolverConfig) -> dict[str, Any]:
    """Every option, not only those that the configuration changes."""
    return {**asdict(config), "qp_options": SOLVER_OPTIONS[config.qp_solver]}


def settings_of(config: ExperimentConfig) -> dict[str, Any]:
    scenario = make_scenario(config)
    return plan_settings(describe_solver(scenario.solver_config(config)), describe_problem(scenario, config))


def hardware() -> dict[str, Any]:
    """The computer, without its name."""
    cpu = ""
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        elif sys.platform == "linux":
            found = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), flags=re.MULTILINE)
            cpu = found.group(1) if found else ""
    except OSError:
        pass
    torch = sys.modules.get("torch")  # not worth importing for this
    gpu = torch.cuda.get_device_name() if torch is not None and torch.cuda.is_available() else None
    return {"cpu": cpu or platform.processor(), "cores": os.cpu_count(), "gpu": gpu}


def code_version() -> Mapping[str, Any] | None:
    """Commit of the repository that the package runs from, None for an installed package."""

    def git(*command: str) -> str:
        folder = Path(__file__).parent
        return subprocess.run(["git", *command], cwd=folder, capture_output=True, text=True, check=True).stdout.strip()

    try:
        git("ls-files", "--error-unmatch", Path(__file__).name)  # a virtual environment may be inside another repository
        changed = git("diff", "--name-only", "HEAD").splitlines()
        return {"commit": git("rev-parse", "HEAD"), "modified": bool(changed), "modified_files": changed}
    except (OSError, subprocess.CalledProcessError):
        return None


def package_versions() -> dict[str, str]:
    """Of this package and all that it names as a dependency, also the optional ones."""
    versions = {}
    try:
        needed = [match.group() for text in requires("vision-sls") or () if (match := re.match(r"[\w.-]+", text))]
    except PackageNotFoundError:  # run from the sources, without installing them
        needed = ["casadi", "numpy", "scipy", "numba", "torch"]
    for name in dict.fromkeys(["vision-sls", *needed]):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions
