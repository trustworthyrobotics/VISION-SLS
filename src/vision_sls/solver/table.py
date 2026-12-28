"""Iteration log of the solvers."""


class IterationTable:
    """Print a header, then one aligned row per iteration."""

    def __init__(self, *columns: str):
        self.width = max(10, *map(len, columns))
        print(" | ".join(f"{column:>{self.width}}" for column in columns))

    def row(self, iteration: int, *values: float) -> None:
        print(" | ".join([f"{iteration:>{self.width}}"] + [f"{float(value):>{self.width}.2e}" for value in values]))
