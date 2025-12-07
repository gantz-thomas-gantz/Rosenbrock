"""RMSProp adaptive learning rate optimizer."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class RMSPropGradientDescentClass(GradientDescentAbstractClass):
    """RMSProp: adaptive learning rate using running average of squared gradients."""

    def __init__(self, criterion: StopCriterionAbstractClass, t: float, rho: float = 0.9) -> None:
        self.name = f"RMSProp GD (t={t}, rho={rho})"
        self.criterion = criterion
        self.rho = rho
        self.t = t
        self.variance = None

    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:   

        grad = G[-1]
        
        # Initialize s on first call
        if self.variance is None:
            self.variance = np.zeros_like(grad)
        
        self.variance = self.rho * self.variance + (1 - self.rho) * grad ** 2 # element-wise (!) running average
        step = self.t / np.sqrt(self.variance + 1e-10) * grad # vector times vector element-wise
        
        return step

    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        return 1.0








    