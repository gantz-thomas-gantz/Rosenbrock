"""Abstract base class for objective functions."""

from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray


class ObjectiveFunctionAbstractClass(ABC):

    x_opt: NDArray[np.float64]
    f_opt: float

    @abstractmethod
    def __init__(self) -> None:
        ...

    @abstractmethod
    def f(self, x: NDArray[np.float64]) -> float:
        """Return the function value f(x)."""
        pass

    @abstractmethod
    def df(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient ∇f(x)."""
        pass



