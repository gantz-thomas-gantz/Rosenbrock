"""Momentum gradient descent."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class MomentumGradientDescentClass(GradientDescentAbstractClass):
    """Gradient descent with momentum: v_k = beta * v_{k-1} + (1-beta) * grad."""

    def __init__(self, criterion: StopCriterionAbstractClass, t: float, beta: float = 0.9) -> None:
        self.name = f"Momentum GD (t={t}, beta={beta})"
        self.criterion = criterion
        self.t = t
        self.beta = beta
        self.velocity = None
        
    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:

        grad = G[-1]
        
        if self.velocity is None:
            self.velocity = np.zeros_like(grad)

        self.velocity = self.beta * self.velocity + (1-self.beta) * grad
        return self.velocity

    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        return self.t
