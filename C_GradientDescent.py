"""Abstract base class for gradient descent optimizers."""

from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray
from typing import List

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from B_StopCriterion import StopCriterionAbstractClass


class GradientDescentAbstractClass(ABC):
    """Base class for gradient descent algorithms."""

    def __init__(self, criterion: StopCriterionAbstractClass) -> None:
        self.name = "Abstract GD"
        self.criterion = criterion

    @abstractmethod
    def step(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> NDArray[np.float64]:
        pass

    @abstractmethod
    def step_size(self, X: NDArray[np.float64], G: NDArray[np.float64], objective: ObjectiveFunctionAbstractClass) -> float:
        pass

    def run(self, objective: ObjectiveFunctionAbstractClass, x0: NDArray[np.float64]):
        
        x_opt = objective.x_opt
        f_opt = objective.f_opt

        x: NDArray[np.float64] = x0.copy()

        X: List[NDArray[np.float64]] = [x]
        G: List[NDArray[np.float64]] = []

        print(f"\n### STARTING OPTIMIZATION ({self.name}, x0 = {x0}) ###\n")

        it = 0
        diverged = False
        for it in range(1, self.criterion.max_iters + 1):
            grad: NDArray[np.float64] = objective.df(x)
            G.append(grad)

            # Check for NaN or Inf (divergence)
            if not np.isfinite(x).all() or not np.isfinite(grad).all():
                print(f"\n### DIVERGENCE DETECTED (NaN/Inf at iter {it}) ###\n")
                diverged = True
                break

            if self.criterion.stop(np.array(X), np.array(G)):
                print(f"\n### CONVERGENCE REACHED ###")
                break

            step = self.step(np.array(X), np.array(G), objective)
            step_size = self.step_size(np.array(X), np.array(G), objective)
            x = x - step_size * step
            X.append(x)

            if it % 5000 == 0:
                x_str = "[" + ", ".join(f"{xi:.6e}" for xi in x) + "]"
                grad_str = "[" + ", ".join(f"{gi:.6e}" for gi in grad) + "]"
                info = (
                    f"[iter {it}] x = {x_str}, "
                    f"|x - x_opt| = {np.linalg.norm(x - x_opt):.6e}, "
                    f"grad = {grad_str}, "
                    f"|f(x) - f_opt| = {abs(objective.f(x) - f_opt):.6e}"
                )
                print(info)

        else:
            print(f"\n### MAX ITERATIONS ({it}) REACHED ###\n")

        return np.array(X), np.array(G), diverged




