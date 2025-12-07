"""Gradient descent with gradient clipping."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class GradientClippingGradientDescentClass(GradientDescentAbstractClass):
    """Clip gradient norm to prevent exploding updates."""
    
    def __init__(self, criterion: StopCriterionAbstractClass, t: float, tau: float = 1.0) -> None:
        self.name = f"Gradient Clipping GD (t={t}, tau={tau})"
        self.criterion = criterion
        self.t = t
        self.tau = tau
        
    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:
        grad = G[-1]
        grad_norm = np.linalg.norm(grad, 2)
        
        if grad_norm > self.tau:
            grad = grad * self.tau / grad_norm
        
        return grad
    
    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        return self.t



