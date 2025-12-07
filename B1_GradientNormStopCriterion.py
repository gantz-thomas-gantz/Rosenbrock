"""Gradient norm stopping criterion."""

import numpy as np
from numpy.typing import NDArray

from B_StopCriterion import StopCriterionAbstractClass


class GradientNormStopCriterionClass(StopCriterionAbstractClass):
    """Stop when gradient norm falls below tolerance."""

    def stop(self, X: NDArray[np.float64], G: NDArray[np.float64]) -> bool:
        return bool(np.linalg.norm(G[-1]) < self.tol)
