"""What to run: everything needed to repeat an experiment.

An experiment file, in YAML, groups what the plan and what the rollouts depend on; leave out what keeps its default:

    scenario: parking-lot
    plan:
      variant: ours            # ours, CE, nonrobust or nonrobust-CE
      index: 0                 # start and goal
      solver: {tolerance: 1.0e-4}
      noise_bound: bound.npz   # another noise bound for the planner's model, where the scenario takes one
    rollouts:
      count: 50
      seed: 42
      controller: sls          # names in vision_sls.experiments.components
      simulator: pybullet
      perception: dino
      disturbance: light-dark  # name in vision_sls.experiments.scenarios.DISTURBANCES
      true_model: {"E*": 2}    # the simulated robot, where it differs from the planner's model

The flat form of the run records (data/*.json) is read too.
"""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from vision_sls.settings import number, read_yaml

VARIANTS: dict[str, dict[str, Any]] = {
    "ours": {},
    "CE": {"certainty_equivalent": True},
    "nonrobust": {"non_robust": True},
    "nonrobust-CE": {"non_robust": True, "certainty_equivalent": True},  # and gathers no information
}


@dataclass(frozen=True)
class ExperimentConfig:
    scenario: str
    variant: str = "ours"
    index: int = 0  # which start and goal
    seed: int = 42  # disturbances of the rollouts
    rollouts: int = 50
    solver: dict[str, Any] = field(default_factory=dict)  # fields of SolverConfig that replace those of the scenario
    noise_bound: str | None = None  # file of the planner's noise bound, None for the one of the paper: see expe/rendering
    # the rollouts: names in vision_sls.experiments.components, None for the default of the scenario
    controller: str = "sls"
    simulator: str | None = None
    perception: str | None = None
    disturbance: str | None = None  # name in scenarios.DISTURBANCES
    # coefficients of the simulated robot that differ from the planner's model: "name": value or "name*": factor
    true_model: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}, choose from {', '.join(VARIANTS)}")
        for name in ("index", "rollouts", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an integer, zero or more, got {value!r}")
        for name in ("noise_bound", "controller", "simulator", "perception", "disturbance"):
            value = getattr(self, name)
            if not isinstance(value, str) and (value is not None or name == "controller"):
                raise ValueError(f"{name} must be a text, got {value!r}")
        for option in sorted({option for options in VARIANTS.values() for option in options} & set(self.solver)):
            if self.solver[option] != VARIANTS[self.variant].get(option, False):
                raise ValueError(f"{option}={self.solver[option]} contradicts the variant {self.variant}: choose another variant")

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        """Read an experiment file (.yaml, .yml), or the configuration in the record of an earlier run (.json)."""
        data = read_yaml(path) if Path(path).suffix in (".yaml", ".yml") else json.loads(Path(path).read_text())
        if not isinstance(data, Mapping):
            raise ValueError(f"{path}: expected a mapping of settings")
        return cls.from_mapping(data.get("config", data))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        """From the sections plan and rollouts, as in an experiment file, or from the flat fields."""
        flat = {key: value for key, value in data.items() if key not in SECTIONS or not isinstance(value, Mapping)}
        for section, names in SECTIONS.items():
            entries = data.get(section)
            if not isinstance(entries, Mapping):
                continue
            for key, value in entries.items():
                if key not in names:
                    raise ValueError(f"{section} has no setting {key!r}: choose from {', '.join(names)}")
                if names[key] in flat:
                    raise ValueError(f"{names[key]} is given twice, in {section} and outside")
                flat[names[key]] = value
        known = {f.name for f in fields(cls)}
        unknown = set(flat) - known
        if unknown:
            raise ValueError(f"unknown settings {sorted(unknown)}: choose from scenario, {', '.join(SECTIONS)}")
        for name in ("solver", "true_model"):  # YAML reads 1e-4 as a string, the command line as a number
            flat[name] = {key: number(value) for key, value in (flat.get(name) or {}).items()}
        return cls(**flat)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        """As an experiment file, with every setting."""
        flat = self.to_dict()
        sections = {section: {key: flat[name] for key, name in names.items()} for section, names in SECTIONS.items()}
        return yaml.safe_dump({"scenario": self.scenario, **sections}, sort_keys=False)


# section of an experiment file: its setting -> field of ExperimentConfig
SECTIONS: dict[str, dict[str, str]] = {
    "plan": {"variant": "variant", "index": "index", "solver": "solver", "noise_bound": "noise_bound"},
    "rollouts": {"count": "rollouts", "seed": "seed", "controller": "controller", "simulator": "simulator",
                 "perception": "perception", "disturbance": "disturbance", "true_model": "true_model"},
}
