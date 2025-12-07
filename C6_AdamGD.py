"""Adam optimizer combining momentum and RMSProp."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


class AdamGradientDescentClass(GradientDescentAbstractClass):
    """Adam: Adaptive Moment Estimation combining first and second moment estimates."""
    
    def __init__(self, criterion: StopCriterionAbstractClass, t: float, beta: float = 0.9, rho: float = 0.999) -> None:
        self.name = f"Adam GD (t={t}, beta={beta}, rho={rho})"
        self.criterion = criterion
        self.t = t
        
        # Momentum (first moment)
        self.beta = beta  
        self.velocity = None 
        
        # RMSProp (second moment)
        self.rho = rho  
        self.variance = None       
    
    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:

        grad = G[-1]
        
        # Initialize moments on first call
        if self.velocity is None: 
            self.velocity = np.zeros_like(grad)

        if self.variance is None: 
            self.variance = np.zeros_like(grad)
    
        # Update first moment estimate (momentum)
        self.velocity = self.beta * self.velocity + (1 - self.beta) * grad
        
        # Update second moment estimate (RMSProp)
        self.variance = self.rho * self.variance + (1 - self.rho) * grad ** 2
        
        # Compute Adam step
        step = self.t / (np.sqrt(self.variance) + 1e-10) * self.velocity
        
        return step
    
    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        return 1.0








    