"""Polyak step size gradient descent."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class PolyakStepGradientDescentClass(GradientDescentAbstractClass):
    """Polyak step: t_k = (f(x_k) - f*) / ||grad||^2 (requires known optimal value)."""
    
    def __init__(self, criterion: StopCriterionAbstractClass) -> None:
        self.name = "Polyak Step GD"
        self.criterion = criterion
        
    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:
        grad = G[-1]
        return grad
    
    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        
        x_current = X[-1]
        grad = G[-1]
        f_current = objective.f(x_current)
        grad_norm_sq = np.dot(grad, grad)
        
        if grad_norm_sq > 1e-10:  # Avoid division by zero
            step_size = (f_current - objective.f_opt) / grad_norm_sq
            # Ensure non-negative step size
            step_size = max(step_size, 0.0)
        else:
            step_size = 0.0
        
        return step_size



