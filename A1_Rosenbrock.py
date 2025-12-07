"""Rosenbrock function implementation."""

import numpy as np
from numpy.typing import NDArray

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass


class RosenbrockClass(ObjectiveFunctionAbstractClass):
    """Rosenbrock function f(x, y) = (a - x)^2 + b*(y - x^2)^2."""
    
    def __init__(self, a: float = 1.0, b: float = 100.0):
        self.x_opt: NDArray[np.float64] = np.array([1.0, 1.0])
        self.f_opt: float = 0.0
        self.a = a
        self.b = b
    
    def f(self, x: NDArray[np.float64]) -> float:
        return (self.a - x[0])**2 + self.b * (x[1] - x[0]**2)**2
    
    def df(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        dfdx = -2*(self.a - x[0]) - 4*self.b*x[0]*(x[1] - x[0]**2)
        dfdy = 2*self.b*(x[1] - x[0]**2)
        return np.array([dfdx, dfdy])