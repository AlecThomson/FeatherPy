"""Feather weighting"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import special, stats

# Approximation of the standard normal distribution at 1 sigma
# to use in sigmoid function (sigma -> k)
ONE_STD = -1 * np.log((1 - stats.norm.cdf(1)) * 2)


def sigmoid(x: NDArray[Any], x0: float = 0, k: float = 1) -> NDArray[Any]:
    """Sigmoid function

    Args:
        x (NDArray): x values
        x0 (float, optional): x offset. Defaults to 0.
        k (float, optional): growth rate. Defaults to 1.

    Returns:
        NDArray: sigmoid values
    """
    # expit is the logistic function, without overflow for large |k (x - x0)|
    values: NDArray[Any] = special.expit(k * (np.asarray(x) - x0))
    return values
