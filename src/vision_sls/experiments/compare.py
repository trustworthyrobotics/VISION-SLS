"""Why do two runs differ? Compares two records of rollouts, and the results next to them.

    python -m vision_sls.experiments.compare mine/data/rollout_0.json theirs/data/rollout_0.json

First what went in: settings, task, definition of the metrics, plan, code, packages and computer. Then what came out: the
rates with their confidence intervals and, if both runs had the same noise, one rollout against the other. So it also
compares two controllers on the same rollouts: runs with the same seed, start and disturbance have the same noise.
"""

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

SAME = 1e-9  # noise and starts closer than this are the same: other computers round differently
MOVED = 1e-3  # states further apart than this are different
INPUTS = {  # entries of the record that may explain a difference, in the order in which to look at them
    "settings": ("config", "solver"), "task": ("task",), "definition of the metrics": ("metrics",),
    "components": ("components", "policy", "perception"), "plan": ("plan_sha256",), "code": ("code",),
    "packages": ("packages", "python"), "computer": ("platform", "hardware"),
}
MISSING = "not given"


def flatten(value: Any, name: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping) and value:
        return {key: leaf for part, entry in value.items() for key, leaf in flatten(entry, f"{name}.{part}" if name else part).items()}
    return {name: value}


def differences(one: Mapping[str, Any], other: Mapping[str, Any], names: Sequence[str]) -> list[tuple[str, Any, Any]]:
    first, second = (flatten({name: record[name] for name in names if name in record}) for record in (one, other))
    pairs = [(key, first.get(key, MISSING), second.get(key, MISSING)) for key in dict.fromkeys([*first, *second])]
    return [pair for pair in pairs if pair[1] != pair[2]]


def interval(rate: float, count: int) -> tuple[float, float]:
    """95% confidence interval of a rate measured on this number of rollouts (Wilson)."""
    found = binomtest(round(rate * count), count).proportion_ci(method="wilson")
    return float(found.low), float(found.high)


def same_noise(one: Mapping[str, np.ndarray], other: Mapping[str, np.ndarray], count: int) -> str | None:
    """Of the first rollouts, None if it is the same, else what differs."""
    for name, what in (("process_noise", "process noise"), ("sensor_noise", "sensor noise"), ("rollout_states", "start")):
        if name not in one or name not in other:
            return f"the {what} is not stored, as in runs from before it was"
        a, b = one[name][:count], other[name][:count]
        if name == "rollout_states":
            a, b = a[:, :, 0], b[:, :, 0]
        if a.shape != b.shape:
            return f"the {what} has shape {a.shape} and {b.shape}"
        if (gap := float(np.abs(a - b).max(initial=0.0))) > SAME:
            return f"the {what} differs by up to {gap:.2g}"
    return None


def paired(one: np.ndarray, other: np.ndarray) -> str:
    """How often only one of them did it, and the chance of that if both were equally likely to (exact McNemar test)."""
    first, second = int(np.sum(one & ~other)), int(np.sum(other & ~one))
    chance = binomtest(first, first + second).pvalue if first + second else 1.0
    return f"both {np.sum(one & other)}, only the first {first}, only the second {second}, neither {np.sum(~one & ~other)}; p = {chance:.2g}"


def compare(one: Path, other: Path) -> bool:
    """Print the comparison. Return whether both runs have the same results: states, success and violation of each rollout."""
    records = [json.loads(path.read_text()) for path in (one, other)]
    for path, record in zip((one, other), records, strict=True):
        if "success_rate" not in record:
            raise ValueError(f"{path} is not the record of rollouts")
    print("What went in")
    for title, names in INPUTS.items():
        found = differences(records[0], records[1], names)
        print(f"  {title}: {'different' if found else 'the same' if any(name in records[0] for name in names) else MISSING}")
        for name, *values in found:
            print(f"    {name}: " + "  |  ".join(MISSING if value is MISSING else json.dumps(value) for value in values))

    counts = [record["config"]["rollouts"] for record in records]
    print("What came out")
    for name in ("success_rate", "violation_rate"):
        shown = []
        for record, count in zip(records, counts, strict=True):
            low, high = interval(record[name], count)
            shown.append(f"{record[name]:.1%} of {count} (95% interval {low:.1%} to {high:.1%})")
        print(f"  {name}: " + "  |  ".join(shown))

    results = []
    for path in (one, other):
        with np.load(path.with_suffix(".npz")) as stored:
            results.append(dict(stored))
    count = min(counts)
    reason = same_noise(results[0], results[1], count)
    if reason is not None:
        print(f"  Not comparable one by one: {reason}.")
        return False
    print(f"  The noise and the starts of the first {count} rollouts are the same.")
    agree = True
    for name in ("success", "violation"):
        first, second = (result[name][:count] for result in results)
        agree = agree and np.array_equal(first, second)
        print(f"  {name}: {paired(first, second)}")
    a, b = (result["rollout_states"][:count] for result in results)
    if a.shape != b.shape:
        print(f"  The states have shape {a.shape} and {b.shape}.")
        return False
    gap = np.abs(a - b).max(axis=1)  # rollout, time step
    gap[np.isnan(gap)] = math.inf
    gap[(np.isnan(a) & np.isnan(b)).any(axis=1)] = 0.0  # both failed
    print(f"  The states differ by up to {gap.max():.2g}.")
    if gap.max() > MOVED:
        apart = gap > MOVED
        step = int(np.argmax(apart.any(axis=0)))
        print(f"  {np.sum(apart.any(axis=1))} rollouts differ by more than {MOVED}, first number {np.argmax(apart[:, step])} at step {step}.")
    elif not agree:
        print("  But they do not all end the same: see success and violation. Such a rollout is at the edge of the goal, a limit "
              "or an obstacle, or the runs define success differently.")
    return bool(gap.max() <= MOVED and agree and counts[0] == counts[1])


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, nargs=2, metavar="RECORD", help="data/<name>.json of rollouts")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        return 0 if compare(*args.records) else 1
    except (OSError, ValueError) as error:  # also a file that is not JSON
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
