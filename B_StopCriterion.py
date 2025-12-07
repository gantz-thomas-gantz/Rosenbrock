"""Abstract base class for stopping criteria."""

from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray


class StopCriterionAbstractClass(ABC):
    """Base class for optimization stopping rules."""

    def __init__(self, tol: float = 1e-6, max_iters: int = 10000) -> None:
        self.tol = tol
        self.max_iters = max_iters

    @abstractmethod
    def stop(self, X: NDArray[np.float64], G: NDArray[np.float64]) -> bool:
        """Return True if optimization should stop."""
        pass
