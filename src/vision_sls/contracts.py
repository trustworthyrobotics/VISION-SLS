"""What passes between two components, written so that it can be checked: the shape and dtype of an array, the name, unit and
frame of each entry of a state, and the methods of a component.

A mismatch is then an error where the two meet, and names both sides. docs/code.md compares this with other ways to do it.
"""

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

UNITS = ("m", "rad", "m/s", "rad/s", "m/s^2", "rad/s^2", "N m", "1")  # one spelling each; "1": no unit


def one_of(what: str, value: str, known: Sequence[str]) -> None:
    if value not in known:
        raise ValueError(f"unknown {what} {value!r}, choose from {', '.join(known)}")


@dataclass(frozen=True)
class Array:
    """The shape and dtype of an array.

    shape: a number, a name whose size the caller of check gives, or None for any size.
    dtype: "real" takes integers too, "float" any precision; another one, such as "uint8", has to be exactly that.
    """

    shape: tuple[int | str | None, ...]
    dtype: str = "real"

    def check(self, what: str, value: Any, **sizes: int) -> None:
        """Raise ValueError unless value fits. Looks at its shape and dtype only, not at its entries."""
        array = np.asarray(value)
        expected = tuple(sizes[size] if isinstance(size, str) else size for size in self.shape)
        if array.ndim != len(expected) or any(want not in (None, has) for want, has in zip(expected, array.shape, strict=True)):
            text = ", ".join("any" if size is None else str(size) for size in expected)
            raise ValueError(f"{what} of shape {array.shape}, expected ({text})")
        kinds = {"real": "biuf", "float": "f"}
        if array.dtype.kind not in kinds[self.dtype] if self.dtype in kinds else array.dtype != self.dtype:
            raise ValueError(f"{what} of dtype {array.dtype}, expected {self.dtype}")


class Entry(NamedTuple):
    name: str
    unit: str
    frame: str | None


@dataclass(frozen=True)
class Coordinates:
    """The entries of a state or an input, in order. Make them with coordinates()."""

    entries: tuple[Entry, ...] = ()

    def __post_init__(self) -> None:
        for entry in self.entries:
            one_of(f"unit of {entry.name}", entry.unit, UNITS)
        names = [entry.name for entry in self.entries]
        if twice := sorted({name for name in names if names.count(name) > 1}):
            raise ValueError(f"{', '.join(twice)} is given twice")

    def __add__(self, other: "Coordinates") -> "Coordinates":
        return Coordinates(self.entries + other.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __str__(self) -> str:
        shown = [f"{entry.name} [{entry.unit}]" + (f" in {entry.frame}" if entry.frame else "") for entry in self.entries[:6]]
        return ", ".join(shown + ["..."] * (len(self) > 6)) or "nothing"


def coordinates(frame: str | None, /, **units: str) -> Coordinates:
    """Entries in one frame, as coordinates("world", x="m", y="m"). Add them up where a vector mixes frames.

    :param frame: "body" is the robot's own. None, only in what a component needs: one and the same frame, whichever it is
    """
    return Coordinates(tuple(Entry(name, unit, frame) for name, unit in units.items()))


@dataclass(frozen=True)
class RobotNeeds:
    """What a component asks of the robot, because its code reads or writes entries by their place.

    states: the first entries of the state; the robot may have more after them.
    inputs: all entries of the input, or none if the component does not care.
    """

    states: Coordinates = Coordinates()
    inputs: Coordinates = Coordinates()

    def check(self, who: str, model: Any) -> None:
        """Raise ValueError unless the robot has them, with the same names, units and frames."""
        robot, frames = type(model).__name__, set()
        for kind, needed, given in (("state", self.states, model.states), ("input", self.inputs, model.inputs)):
            fits = len(given) == len(needed) if kind == "input" and len(needed) else len(given) >= len(needed)
            for want, has in zip(needed.entries, given.entries, strict=False):
                fits = fits and want[:2] == has[:2] and want.frame in (None, has.frame)
                if want.frame is None:
                    frames.add(str(has.frame))
            if not fits:
                raise ValueError(f"{who} needs the {kind} {needed}, but that of {robot} is {given}")
        if len(frames) > 1:
            raise ValueError(f"{who} needs {self.states} and {self.inputs} in one frame, but {robot} has them in "
                             f"{' and '.join(sorted(frames))}")


ANY_ROBOT = RobotNeeds()


def implements(what: str, component: Any, protocol: type) -> None:
    """Raise ValueError unless the component has the members of the protocol, and its methods take the same arguments.

    isinstance with a Protocol looks at the names only.
    """
    methods = [name for name, value in vars(protocol).items() if inspect.isfunction(value) and not name.startswith("_")]
    if missing := [name for name in [*protocol.__annotations__, *methods] if not hasattr(component, name)]:
        raise ValueError(f"{what} has no {', '.join(missing)}: see {protocol.__name__} in {protocol.__module__}")
    for name in methods:
        arguments = list(inspect.signature(getattr(protocol, name)).parameters)[1:]  # without self
        try:
            inspect.signature(getattr(component, name)).bind(*arguments)
        except TypeError as error:
            raise ValueError(f"{what}: {name} must take ({', '.join(arguments)}), as in {protocol.__name__}: {error}") from None
