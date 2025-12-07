"""Gradient descent with exact line search."""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import golden

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class OptimalStepGradientDescentClass(GradientDescentAbstractClass):
    """Exact line search using golden section method."""

    def __init__(self, criterion: StopCriterionAbstractClass, interval: tuple[float, float] = (0.0,1.0)) -> None:
        self.name = f"Optimal Step GD (interval={interval})"
        self.criterion = criterion
        self.interval = interval

    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:
        grad = G[-1]
        return grad

    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:

        x, step = X[-1], G[-1]
        phi = lambda a: objective.f(x - a * step)
        step_size = golden(phi, brack=self.interval)

        return step_size

