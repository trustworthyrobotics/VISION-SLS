"""The commands of the README and docs still exist: their arguments are read, but nothing is solved."""

import re
import shlex
import sys
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement

from vision_sls.experiments import compare, components, profiling, sweep
from vision_sls.experiments.runner import PlanningError, parse
from vision_sls.perception.bounds import DATA

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
VALUES = {"$CONFIGS/$experiment": ["expe/configs/paper/light-dark", "expe/configs/revised/parking-lot",
                                   "expe/configs/revised/quadrotor"],
          "$STARTS": [",".join(map(str, range(15)))]}


def commands():
    """Those of the module, with a value for each variable of the shell. The humanoid needs its compiled dynamics."""
    for page in PAGES:
        text = page.read_text().replace("\\\n", " ")
        for line in re.findall(r"python -m (vision_sls\.experiments[^\n`]*)", text):
            words = shlex.split(line, comments=True)
            if any("humanoid" in word or word.startswith("<") for word in words):
                continue
            for value in VALUES["$CONFIGS/$experiment"] if "$experiment" in line else [""]:
                yield [word.replace("$CONFIGS/$experiment", value).replace("$CONFIGS", "expe/configs/paper")
                       .replace("$STARTS", VALUES["$STARTS"][0]) for word in words]


@pytest.mark.parametrize("command", commands(), ids=" ".join)
def test_command_is_accepted(command, tmp_path, monkeypatch):
    def no_plan(*args, **kwargs):
        raise PlanningError("not solved in this test")

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sweep, "plan", no_plan)
    monkeypatch.setattr(components, "OWN_PLAN", {})  # else the sweep simulates the controllers that need no plan
    module, *arguments = command
    if "--noise-bound" in arguments:  # the file that train_head.py makes, here with the bound of the paper
        place = arguments.index("--noise-bound") + 1
        assert Path(arguments[place]).parent == Path("expe/rendering/checkpoints")
        arguments[place] = str(DATA / "theta_lp_large_new2_val.npz")
    if module.endswith(".sweep"):
        assert sweep.main([*arguments, "--output", str(tmp_path)]) == 1  # every run is listed, none is planned
        assert len((tmp_path / "sweep.csv").read_text().splitlines()) > 1
    elif module.endswith(".compare"):
        assert len(compare.make_parser().parse_args(arguments).records) == 2
    elif module.endswith(".profiling"):
        parse(arguments, parser=profiling.make_parser())
    else:
        assert module == "vision_sls.experiments"
        parse(arguments)


def test_commands_run_from_the_root():
    """No command needs another folder, and the scripts and files that it names exist."""
    text = "".join(page.read_text() for page in PAGES)
    usage = "".join(path.read_text() for pattern in ("*.py", "*.yaml") for path in (ROOT / "expe").rglob(pattern))
    assert "cd expe" not in text + usage
    scripts = set(re.findall(r"python ([\w/-]+\.py)", text + usage)) - {"generate_ddyn.py"}  # in an environment of its own
    files = set(re.findall(r"--config (expe/[\w/-]+\.yaml)", text + usage))
    assert len(scripts) > 10 and len(files) > 10
    assert not [name for name in scripts | files if not (ROOT / name).is_file()]


def test_experiments_have_one_entry_point():
    """No script in expe wraps the command that runs the experiments, python -m vision_sls.experiments."""
    for script in (ROOT / "expe").rglob("*.py"):
        assert not re.search(r"from vision_sls\.experiments(\.runner)? import .*\bmain\b", script.read_text()), script


def locked(platform):
    """Version of each package in requirements.lock, on Python 3.10."""
    lines = re.findall(r"^[\w.-]+==.*$", (ROOT / "requirements.lock").read_text(), flags=re.MULTILINE)
    system = {"python_version": "3.10", "python_full_version": "3.10.0", "sys_platform": platform,
              "platform_machine": "arm64" if platform == "darwin" else "x86_64", "extra": ""}
    chosen = [r for r in map(Requirement, lines) if r.marker is None or r.marker.evaluate(system)]
    assert len({r.name for r in chosen}) == len(chosen)  # one version each
    return {r.name: str(r.specifier).removeprefix("==") for r in chosen}


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_lock_file_has_all_dependencies(platform):
    if sys.version_info < (3, 11):
        tomllib = pytest.importorskip("tomli")
    else:
        import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    versions = locked(platform)
    for text in sum(project["optional-dependencies"].values(), project["dependencies"]):
        requirement = Requirement(text)
        assert requirement.specifier.contains(versions[requirement.name.lower()]), text


def test_macos_environment_has_the_versions_of_the_lock_file():
    versions, (*conda, pip) = locked("darwin"), yaml.safe_load((ROOT / "environment-macos.yml").read_text())["dependencies"]
    pinned = dict(re.split("==?", text) for text in [*conda, *pip["pip"]] if re.fullmatch(r"[\w-]+==?[\w.]+", text))
    assert len(pinned) > 15
    pinned.pop("python")
    assert pinned.pop("pybullet") == "3.25" and versions["pybullet"] == "3.2.5"  # conda-forge writes 3.2.5 like this
    assert pinned == {name: versions.get(name) for name in pinned}
