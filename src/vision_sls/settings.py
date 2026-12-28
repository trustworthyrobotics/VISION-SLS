"""Settings files in YAML, in which every setting is known and given once."""

from collections.abc import Mapping
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


class UniqueKeys(yaml.SafeLoader):
    """YAML, but a setting that is given twice is an error, and not the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys = [self.construct_object(key, deep=True) for key, _ in node.value]
        if twice := {str(key) for key in keys if keys.count(key) > 1}:
            raise ValueError(f"line {node.start_mark.line + 1}: {', '.join(sorted(twice))} is given twice")
        return super().construct_mapping(node, deep)


def number(value: Any) -> Any:
    """A string that reads as a number becomes one, since YAML reads 1e-4 as a string; anything else stays as it is."""
    if isinstance(value, str):
        try:
            return float(value) if any(c in value for c in ".eE") else int(value)
        except ValueError:
            return value
    return value


def read_yaml(file: str | Path) -> Any:
    return yaml.load(Path(file).read_text(), Loader=UniqueKeys)


def section(cls: type[T], name: str, entries: Any) -> T:
    """The dataclass with these entries. An unknown or a missing one is an error that names the section."""
    if not isinstance(entries, Mapping):
        raise ValueError(f"{name}: expected a mapping of settings, got {entries!r}")
    known = {field.name: field for field in fields(cls)}  # type: ignore[arg-type]
    if unknown := set(entries) - set(known):
        raise ValueError(f"{name} has no setting {', '.join(sorted(map(str, unknown)))}: choose from {', '.join(known)}")
    required = {key for key, field in known.items() if field.default is MISSING and field.default_factory is MISSING}
    if missing := required - set(entries):
        raise ValueError(f"{name} needs {', '.join(sorted(missing))}")
    return cls(**{key: number(value) for key, value in entries.items()})
