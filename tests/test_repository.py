"""No large file gets into git by accident: it would stay in the history, and in each clone, even if deleted later."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
LIMIT = 5_000_000  # bytes
KNOWN = {
    "expe/parking_lot/data/unicycle_10000_512small_03width_background4_075w_3pi4_op097_dino_1536_states_large_val.pt",
    "expe/quad_perception/data/quad10d_checkpoint_observability_ft_2000000_snowdensev4.pt",
    "expe/quad_perception/wall/brick1.png",
    "expe/quad_perception/wall/brick2.png",
    "expe/quad_perception/wall/brick3.jpg",
    "expe/quad_perception/wall/brick3.png",
    "src/vision_sls/dyn/G1/G1_ddyn.so",
    "src/vision_sls/dyn/G1/meshes/torso_link_23dof_rev_1_0.STL",
}


def test_no_new_large_file():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git repository")
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
    large = {file for file in files if file and (ROOT / file).is_file() and (ROOT / file).stat().st_size > LIMIT}
    assert large <= KNOWN, f"larger than {LIMIT / 1e6:.0f} MB, put them in a release: {sorted(large - KNOWN)}"


def test_third_party_files_are_named():
    """What THIRD_PARTY.md names exists, and so do the licences it links to."""
    text = (ROOT / "THIRD_PARTY.md").read_text()
    for path in re.findall(r"`((?:src|expe)/[^`*]+)`", text) + re.findall(r"\]\((licenses[^)]*)\)", text):
        assert (ROOT / path).exists(), path
