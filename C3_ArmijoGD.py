"""Gradient descent with Armijo backtracking line search."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class ArmijoGradientDescentClass(GradientDescentAbstractClass):
    """Backtracking line search satisfying the Armijo condition."""

    def __init__(self, criterion: StopCriterionAbstractClass, eta0: float = 1.0, rho: float = 0.5, alpha: float = 1e-4) -> None:
        self.name = f"Armijo GD (eta0={eta0}, rho={rho}, alpha={alpha})"
        self.criterion = criterion
        self.eta0 = eta0   # initial step size
        self.rho = rho     # step shrink factor (0 < rho < 1)
        self.alpha = alpha # Armijo parameter

    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:
        grad = G[-1]
        return grad

    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        
        eta = self.eta0
        grad = G[-1]
        x = X[-1]

        while objective.f(x - eta * grad) > objective.f(x) - self.alpha * eta * (grad @ grad):
            eta *= self.rho  # shrink step size

        return eta

