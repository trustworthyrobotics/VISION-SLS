"""The translation of symbolic expressions of Drake to PyTorch. Needs pip install drake sympy."""

import numpy as np
import pytest

for package in ("torch", "sympy", "pydrake"):
    pytest.importorskip(package)

import pydrake.symbolic as sym  # noqa: E402
import torch  # noqa: E402

from vision_sls.dyn.drake_to_torch import Simplifier, sym_to_pytorch  # noqa: E402

X, U = sym.MakeVectorVariable(3, "x"), sym.MakeVectorVariable(2, "u")
EXPRESSIONS = [sym.sin(X[0]) ** 2 + sym.cos(X[0]) ** 2 * X[1], X[0] / X[1] - 3.5, X[2] ** 3 * U[0], sym.exp(-X[1]) * sym.log(X[0]),
               sym.atan2(X[0], U[1]), sym.max(X[0], U[0]), sym.min(sym.min(X[0], X[1]), U[0]), sym.sqrt(X[1]) + sym.abs(U[0]),
               sym.tanh(X[0]) * sym.floor(3 * X[2])]


@pytest.fixture
def samples():
    torch.manual_seed(0)
    return torch.rand(5, 3, dtype=torch.float64) + 0.1, torch.rand(5, 2, dtype=torch.float64) + 0.1


def in_drake(expression, x, u):
    return [expression.Evaluate(dict(zip([*X, *U], [*a, *b], strict=True))) for a, b in zip(x.numpy(), u.numpy(), strict=True)]


@pytest.mark.parametrize("simplify", Simplifier)
def test_functions_have_the_values_of_drake(simplify, samples):
    function, _ = sym_to_pytorch(EXPRESSIONS, X, U, simplify=simplify)
    values = function(*samples)
    assert values.shape == (5, len(EXPRESSIONS), 1)
    for i, expression in enumerate(EXPRESSIONS):
        np.testing.assert_allclose(values[:, i, 0].numpy(), in_drake(expression, *samples), rtol=1e-12)


def test_shapes_follow_the_expressions(samples):
    one, _ = sym_to_pytorch(X[0] + U[1], X, U)
    assert one(*samples).shape == (5,)
    matrix, code = sym_to_pytorch(np.array([[X[0] * U[0], X[0] * U[0] + 1], [X[1], X[2]]]), X, U)
    assert matrix(*samples).shape == (5, 2, 2)
    assert code.count("torch_args[0][..., 0]") == 1  # what appears twice is computed once


def test_a_missing_variable_is_an_error():
    with pytest.raises(ValueError, match="not among the arguments"):
        sym_to_pytorch(X[0] + U[0], X)
    with pytest.raises(TypeError):
        sym_to_pytorch("x", X)
