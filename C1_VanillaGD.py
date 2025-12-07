"""Vanilla gradient descent with fixed step size."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class VanillaGradientDescentClass(GradientDescentAbstractClass):
    """Standard gradient descent: x_{k+1} = x_k - t * grad(x_k)."""

    def __init__(self, criterion: StopCriterionAbstractClass, t: float) -> None:
        self.name = f"Vanilla GD (t={t})"
        self.criterion = criterion
        self.t = t
        
    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:
        grad = G[-1]
        return grad

    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        return self.t
