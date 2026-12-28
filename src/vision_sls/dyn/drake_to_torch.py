"""Drake expressions as PyTorch functions, through SymPy, for dynamics that are derived in Drake.

    x = pydrake.symbolic.MakeVectorVariable(2, "x")
    function, code = sym_to_pytorch([x[0] * x[1], sin(x[0])], x)
    function(torch.rand(10, 2))  # [10, 2, 1]

The other parts of this repository do not need it. Needs `pip install drake sympy`.
"""

import types
from collections.abc import Callable
from enum import Enum
from typing import Any, cast

import numpy as np
import pydrake.symbolic as sym
import sympy
import torch

ARGUMENTS = "torch_args"  # names in the code that is generated
INTERMEDIATE = "var"
SYMBOL = "s"

Variables = dict[int, sympy.Symbol]  # of SymPy, for the identifier of each variable of Drake


class Simplifier(Enum):
    ALL = "all"
    TRIGONLY = "trigonometry"
    QUICKTRIG = "trigonometry, quickly"
    NONE = "none"

    def __call__(self, expression: Any) -> Any:
        if self is Simplifier.ALL:
            return sympy.simplify(expression)
        if self is Simplifier.NONE:
            return expression
        return sympy.trigsimp(expression, quick=self is Simplifier.QUICKTRIG)


def sym_to_pytorch(expressions: Any, *arguments: np.ndarray,
                   simplify: Simplifier = Simplifier.ALL) -> tuple[Callable[..., torch.Tensor], str]:
    """A function of tensors, and its code.

    :param expressions: one symbolic expression, or a list or array of them
    :param arguments: arrays of the variables in the expressions. The function takes one tensor for each, of the same shape
        after the dimensions of the batch
    :return: the function gives [*batch] for one expression, [*batch, *shape] for an array, and [*batch, n, 1] for a list
    """
    variables: Variables = {}
    names: dict[Any, str] = {}
    lines: list[str] = []

    def translate(expression: Any) -> str:
        converted = simplify(sym_to_sympy(expression, variables))
        return sympy_to_pytorch(converted, names, lines, {symbol: key for key, symbol in variables.items()}, arguments)

    if isinstance(expressions, sym.Expression | sym.Variable):
        result = [f"return {translate(expressions)}"]
    elif isinstance(expressions, list | np.ndarray):
        shape = expressions.shape if isinstance(expressions, np.ndarray) else (len(expressions), 1)
        outputs = ", ".join([translate(expression) for expression in np.reshape(np.asarray(expressions), -1)])
        result = [f"ret = torch.stack(({outputs},), dim=-1)", f"return torch.reshape(ret, batch_dims + {tuple(shape)})"]
    else:
        raise TypeError(f"expected an expression of Drake, or a list or array of them, got {type(expressions).__name__}")
    batch = f"batch_dims = {ARGUMENTS}[0].shape[:-{arguments[0].ndim}]"
    code = "\n  ".join([f"def my_func(*{ARGUMENTS}):", batch, *lines, *result]) + "\n"
    scope: dict[str, Any] = {"torch": torch}
    exec(compile(code, "<sym_to_pytorch>", "exec"), scope)  # the code comes from the translation above
    return cast(types.FunctionType, scope["my_func"]), code


# From Drake to SymPy

def _power(base: Any, exponent: Any) -> Any:
    return base * base if exponent == 2 else base**exponent


KIND = sym.ExpressionKind
SYMPY_FUNCTIONS: dict[Any, Callable[..., Any]] = {
    KIND.Add: sympy.Add, KIND.Mul: sympy.Mul, KIND.Div: lambda x, y: x / y, KIND.Pow: _power, KIND.Sqrt: sympy.sqrt,
    KIND.Log: sympy.log, KIND.Exp: sympy.exp, KIND.Abs: sympy.Abs,
    KIND.Sin: sympy.sin, KIND.Cos: sympy.cos, KIND.Tan: sympy.tan,
    KIND.Asin: sympy.asin, KIND.Acos: sympy.acos, KIND.Atan: sympy.atan, KIND.Atan2: sympy.atan2,
    KIND.Sinh: sympy.sinh, KIND.Cosh: sympy.cosh, KIND.Tanh: sympy.tanh,
    KIND.Min: sympy.Min, KIND.Max: sympy.Max, KIND.Ceil: sympy.ceiling, KIND.Floor: sympy.floor,
}


def _constant(value: Any) -> Any:
    number = float(value)
    return sympy.Integer(int(number)) if number in (1.0, -1.0, 2.0) else sympy.sympify(str(value))


def sym_to_sympy(expression: Any, variables: Variables) -> Any:
    """:param variables: those met so far, new ones are added"""
    if isinstance(expression, float):
        return _constant(expression)
    if isinstance(expression, sym.Variable):
        expression = sym.Expression(expression)
    kind = expression.get_kind()
    _, arguments = expression.Unapply()
    if kind == KIND.Constant:
        return _constant(arguments[0])
    if kind == KIND.Var:
        return variables.setdefault(arguments[0].get_id(), sympy.Symbol(f"{SYMBOL}_{len(variables)}"))
    if kind not in SYMPY_FUNCTIONS:
        raise ValueError(f"expressions of the kind {kind} cannot be translated")
    return SYMPY_FUNCTIONS[kind](*[sym_to_sympy(argument, variables) for argument in arguments])


# From SymPy to PyTorch

def _torch(name: str) -> Callable[[list[str]], str]:
    return lambda arguments: f"torch.{name}({', '.join(arguments)})"


def _torch_pairwise(name: str) -> Callable[[list[str]], str]:
    """For a function of two tensors, applied to any number of them."""
    def nested(arguments: list[str]) -> str:
        first, *others = arguments
        for other in others:
            first = f"torch.{name}({first}, {other})"
        return first
    return nested


TORCH_FUNCTIONS: dict[Any, Callable[[list[str]], str]] = {
    sympy.Add: " + ".join, sympy.Mul: " * ".join, sympy.Pow: " ** ".join,
    sympy.log: _torch("log"), sympy.exp: _torch("exp"), sympy.Abs: _torch("abs"),
    sympy.sin: _torch("sin"), sympy.cos: _torch("cos"), sympy.tan: _torch("tan"),
    sympy.asin: _torch("asin"), sympy.acos: _torch("acos"), sympy.atan: _torch("atan"), sympy.atan2: _torch("atan2"),
    sympy.sinh: _torch("sinh"), sympy.cosh: _torch("cosh"), sympy.tanh: _torch("tanh"),
    sympy.Min: _torch_pairwise("minimum"), sympy.Max: _torch_pairwise("maximum"),
    sympy.ceiling: _torch("ceil"), sympy.floor: _torch("floor"),
}


def sympy_to_pytorch(expression: Any, names: dict[Any, str], lines: list[str], variables: dict[sympy.Symbol, int],
                     arguments: tuple[np.ndarray, ...]) -> str:
    """Append the lines that compute the expression; one that was met before is not computed again.

    :param names: of the expressions met so far
    :param variables: identifier in Drake of each symbol
    :return: the name of the result
    """
    if expression in names:
        return names[expression]
    if expression.is_number and not expression.args:
        value = f"{float(expression)} * torch.ones(batch_dims, dtype={ARGUMENTS}[0].dtype, device={ARGUMENTS}[0].device)"
    elif isinstance(expression, sympy.Symbol):
        value = _entry(variables[expression], arguments)
    elif expression.func in TORCH_FUNCTIONS:
        parts = [sympy_to_pytorch(part, names, lines, variables, arguments) for part in expression.args]
        value = TORCH_FUNCTIONS[expression.func](parts)
        if isinstance(expression, sympy.Pow) and expression.args[1] in (2, -1):  # faster than a power
            value = f"{parts[0]} * {parts[0]}" if expression.args[1] == 2 else f"1.0 / {parts[0]}"
    else:
        raise ValueError(f"{expression.func.__name__} cannot be translated to PyTorch")
    names[expression] = name = f"{INTERMEDIATE}_{len(names)}"
    lines.append(f"{name} = {value}")
    return name


def _entry(variable: int, arguments: tuple[np.ndarray, ...]) -> str:
    for number, argument in enumerate(arguments):
        for index, candidate in np.ndenumerate(argument):
            if candidate.get_id() == variable:
                return f"{ARGUMENTS}[{number}][..., {', '.join(map(str, index))}]"
    raise ValueError("an expression has a variable that is not among the arguments")
