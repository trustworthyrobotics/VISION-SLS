import os
import sys

import pytest
from hypothesis import settings

if sys.platform == "darwin":  # with pip, Numba and PyTorch bring an OpenMP library each, and cannot both use theirs
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

# the same examples at each run of CI, new ones elsewhere; no time limit, as the first example compiles the recursions
settings.register_profile("tests", max_examples=50, deadline=None, derandomize="CI" in os.environ)
settings.load_profile("tests")


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true", help="overwrite the stored plans with new ones")
    parser.addoption("--slow", action="store_true", help="also run the tests that take minutes")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--slow"):
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="slow, runs with --slow"))


@pytest.fixture
def update_golden(request):
    return request.config.getoption("--update-golden")
