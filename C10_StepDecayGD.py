"""Gradient descent with exponential step size decay."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class StepDecayGradientDescentClass(GradientDescentAbstractClass):
    """Exponential decay: t_k = t_0 * gamma^k."""

    def __init__(self, criterion: StopCriterionAbstractClass, t: float, gamma: float = 0.999) -> None:
        self.name = f"Step Decay GD (t={t}, gamma={gamma})"
        self.criterion = criterion
        self.t = t
        self.gamma = gamma # Decay factor (< 1)
        
    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:
        grad = G[-1]
        return grad

    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        iteration = len(X) - 1  
        step_size = self.t * (self.gamma ** iteration)  # Exponential decay
        return step_size
