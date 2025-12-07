"""Nesterov accelerated gradient descent."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class NesterovAcceleratedGradientDescentClass(GradientDescentAbstractClass):
    """Nesterov momentum: evaluate gradient at lookahead position."""

    def __init__(self, criterion: StopCriterionAbstractClass, t: float, beta: float = 0.9) -> None:
        self.name = f"Nesterov Accelerated GD (t={t}, beta={beta})"
        self.criterion = criterion
        self.t = t
        self.beta = beta
        self.velocity = None
        
    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:

        grad = G[-1]
        x_current = X[-1]
        
        # Initialize velocity on first call
        if self.velocity is None:
            self.velocity = np.zeros_like(grad)

        # Nesterov: compute gradient at lookahead position
        look_ahead = x_current - self.t * self.beta * self.velocity
        grad_ahead = objective.df(look_ahead)
        
        # Update velocity with lookahead gradient
        self.velocity = self.beta * self.velocity + (1 - self.beta) * grad_ahead
        
        return self.velocity

    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        return self.t
