"""Benchmarking utilities for optimizer evaluation and visualization."""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
from dataclasses import dataclass
from numpy.typing import NDArray
from typing import Optional

from A_ObjectiveFunction import ObjectiveFunctionAbstractClass
from C_GradientDescent import GradientDescentAbstractClass


@dataclass
class BenchmarkResultClass:
    """Container for optimization run results."""
    X: NDArray[np.float64]  # Trajectory of iterates
    G: NDArray[np.float64]  # Gradient history
    diverged: bool = False  # Whether optimization diverged


class BenchmarkerClass:
    """Run optimizer on objective function and visualize results."""

    BenchmarkResult: BenchmarkResultClass
    
    def __init__(self, objective: ObjectiveFunctionAbstractClass, optimizer: GradientDescentAbstractClass):
        self.objective = objective
        self.optimizer = optimizer

    def run(self, x0: NDArray[np.float64]) -> None:
        X, G, diverged = self.optimizer.run(self.objective, x0)
        self.BenchmarkResult: BenchmarkResultClass = BenchmarkResultClass(X=X, G=G, diverged=diverged)

    def plot_convergence(self, ax: Optional[Axes] = None, title: Optional[str] = None) -> None: 
        values = [self.objective.f(x) for x in self.BenchmarkResult.X]

        created_fig = False
        if ax is None:
            fig, ax = plt.subplots()    # type: ignore[misc]
            created_fig = True

        ax.set_yscale("log")            # type: ignore[misc]
        ax.plot(values)                 # type: ignore[misc]
        ax.set_xlabel("iteration")      # type: ignore[misc]
        ax.set_ylabel(r"$f(x)$")        # type: ignore[misc]
        if title is not None: 
            ax.set_title(title)         # type: ignore[misc]

        if created_fig:
            plt.show()

    def plot_grad_norm(self, ax: Optional[Axes] = None, title: Optional[str] = None) -> None:
        grad_norms = [np.linalg.norm(g) for g in self.BenchmarkResult.G]

        created_fig = False
        if ax is None:
            fig, ax = plt.subplots()             # type: ignore[misc]
            created_fig = True

        ax.set_yscale("log")                     # type: ignore[misc]
        ax.plot(grad_norms)                      # type: ignore[misc]
        ax.set_xlabel("iteration")               # type: ignore[misc]
        ax.set_ylabel(r"$\|\nabla f(x)\|_2$")    # type: ignore[misc]
        if title is not None:
            ax.set_title(title)                  # type: ignore[misc]

        if created_fig:
            plt.show()

    def plot_trajectory_2d(self, ax: Optional[Axes] = None, title: Optional[str] = None) -> None:
        if self.BenchmarkResult.X.shape[1] != 2:
            raise ValueError("trajectory plotting only implemented for 2D problems")

        xs = self.BenchmarkResult.X
        x_vals = xs[:, 0]
        y_vals = xs[:, 1]

        xmin = min(x_vals.min(), -2.0) - 0.5     # type: ignore[misc]
        xmax = max(x_vals.max(), 2.0) + 0.5      # type: ignore[misc]
        ymin = min(y_vals.min(), -1.0) - 0.5     # type: ignore[misc]
        ymax = max(y_vals.max(), 3.0) + 0.5      # type: ignore[misc]

        nx = ny = 300
        xg = np.linspace(xmin, xmax, nx)         # type: ignore[misc]
        yg = np.linspace(ymin, ymax, ny)         # type: ignore[misc]
        X, Y = np.meshgrid(xg, yg)               # type: ignore[misc]

        Z = np.zeros_like(X)
        for i in range(nx):
            for j in range(ny):
                Z[j, i] = self.objective.f(np.array([X[j, i], Y[j, i]]))

        created_fig = False
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 5))          # type: ignore[misc]
            created_fig = True

        levels = np.logspace(-0.5, 3.5, 30)
        ax.contour(X, Y, Z, levels=levels)                  # type: ignore[misc]
        ax.plot(x_vals, y_vals, marker="o", linewidth=1)    # type: ignore[misc]
        ax.set_xlabel(r"$x_1$")                             # type: ignore[misc]
        ax.set_ylabel(r"$x_2$")                             # type: ignore[misc]
        if title is not None:
            ax.set_title(title)                             # type: ignore[misc]

        if created_fig:
            plt.show()

    




