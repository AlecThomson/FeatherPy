"""Feather weighting"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import special, stats


def sigmoid_slope(sigma: float) -> float:
    """Growth rate of a sigmoid whose transition has the given width.

    The slope is chosen so that the sigmoid rises from 0.5 to the value of the
    standard normal CDF at 1 standard deviation over a distance ``sigma``.

    Args:
        sigma (float): Width of the transition (standard deviations)

    Returns:
        float: Growth rate ``k`` for :func:`sigmoid`
    """
    return float(-np.log((1 - stats.norm.cdf(1)) * 2) / sigma)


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
