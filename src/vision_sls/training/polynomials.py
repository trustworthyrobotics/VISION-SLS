"""Polynomials with learned coefficients."""

from collections.abc import Sequence
from itertools import product

import torch
from torch import nn

Exponents = Sequence[tuple[int, ...]]  # of each term, the power of each variable

COEFFICIENT_LIMIT = 10.0  # larger coefficients are clamped


def monomial_exponents(variables: int, degree: int) -> list[tuple[int, ...]]:
    """The powers of each monomial from degree 1 to degree, by degree, then by the powers from the last variable to the first.

    Learned coefficients are stored in this order: x0, x1, x0^2, x0 x1, x1^2, ...
    """
    powers = [p for p in product(range(degree + 1), repeat=variables) if 0 < sum(p) <= degree]
    return sorted(powers, key=lambda p: (sum(p), p[::-1]))


def evaluate_monomials(x: torch.Tensor, exponents: Exponents) -> torch.Tensor:
    """Monomials [terms, batch] of the columns of x [batch, variables]."""
    return torch.stack([torch.stack([x[:, i] ** power for i, power in enumerate(powers) if power]).prod(dim=0)
                        for powers in exponents])


class PolynomialNetwork(nn.Module):
    """From x [..., inputs] to coefficients @ monomials(x), [..., outputs], both limited in size.

    Without monomials (degree 0), the output is constant.
    """

    fixed: torch.Tensor | None

    def __init__(self, exponents: Exponents, outputs: int, limit: float = 1000.0, fixed: torch.Tensor | None = None):
        """
        :param limit: of the size of the outputs
        :param fixed: coefficients [rows, terms] of the first outputs, if they are known; the learned ones are then not used
        """
        super().__init__()
        self.exponents, self.limit = list(exponents), limit
        self.coeffs = nn.Parameter(torch.randn(outputs, max(len(self.exponents), 1)))
        if fixed is not None and fixed.shape[1] != self.coeffs.shape[1]:
            raise ValueError(f"the fixed coefficients have {fixed.shape[1]} terms, expected {self.coeffs.shape[1]}")
        self.register_buffer("fixed", fixed, persistent=False)

    def coefficients(self) -> torch.Tensor:
        learned = self.coeffs.clamp(min=-COEFFICIENT_LIMIT, max=COEFFICIENT_LIMIT)
        return learned if self.fixed is None else torch.vstack([self.fixed, learned[len(self.fixed):]])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.reshape(-1, x.shape[-1])
        terms = evaluate_monomials(batch, self.exponents) if self.exponents else batch.new_ones(1, len(batch))
        outputs = (self.coefficients() @ terms).T.clamp(min=-self.limit, max=self.limit)
        return outputs.reshape(*x.shape[:-1], -1)
