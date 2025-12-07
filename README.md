# Gradient Descent Optimizer Benchmark

A modular framework for benchmarking Gradient Descent flavors on the Rosenbrock function, with MPI-parallel hyperparameter sweeps for large-scale evaluation.

## Project Structure

```
├── A_ObjectiveFunction.py       # Abstract base class for objective functions
├── A1_Rosenbrock.py             # Rosenbrock function: f(x,y) = (1-x)² + 100(y-x²)²
├── B_StopCriterion.py           # Abstract stopping criterion interface
├── B1_GradientNormStopCriterion.py  # Stop when ||∇f|| < ε
├── C_GradientDescent.py         # Abstract optimizer base class
├── C1_VanillaGD.py              # Fixed step size gradient descent
├── C2_MomentumGD.py             # Classical momentum 
├── C3_ArmijoGD.py               # Backtracking line search (Armijo condition)
├── C4_OptimalStepGD.py          # Golden-section line search
├── C5_RMSPropGD.py              # Adaptive learning rates 
├── C6_AdamGD.py                 # Adaptive moment estimation 
├── C7_NesterovAcceleratedGD.py  # Nesterov momentum (lookahead gradient)
├── C8_GradientClippingGD.py     # Norm-clipped gradients
├── C9_PolyakStepGD.py           # Optimal step when f* known
├── C10_StepDecayGD.py           # Exponential learning rate decay
├── D_Benchmarker.py             # Single-run evaluation and plotting
├── E1_HyperparameterSweepMPI.py # MPI-parallel grid search
├── E2_Job.slurm                 # SLURM submission script
├── F_HyperparameterResults.*    # Sweep results (CSV/PKL)
└── G_Plot.py                    # Publication-quality visualizations
```

## Usage

### Single Run
```python
from A1_Rosenbrock import RosenbrockClass
from B1_GradientNormStopCriterion import GradientNormStopCriterionClass
from C1_VanillaGD import VanillaGradientDescentClass
from D_Benchmarker import BenchmarkerClass

x0 = np.array([1.2, 1.2])
rosenbrock = RosenbrockClass(a=1.0, b=100.0)
criterion = GradientNormStopCriterionClass(tol=1e-6, max_iters=1000)
optimizer = VanillaGradientDescentClass(criterion=criterion, t=0.001)
bm = BenchmarkerClass(objective=rosenbrock, optimizer=optimizer)
bm.run(x0=x0)
bench.plot_*()
```

### MPI Hyperparameter Sweep
```bash
mpirun -n <128> python E1_HyperparameterSweepMPI.py --tol <1e-6> --max_iters <25000> --num_starts <100>
```

### Generate Plots
```bash
python G_Plot.py --max_iters <25000>
```

## Results

The sweep evaluates 141 optimizer configurations across 100 random initializations. Optimizers are ranked by:
1. **Convergence rate** (fraction of runs reaching ‖∇f‖ < ε)
2. **Mean iterations** among converged runs

Output visualizations include boxplots, violin plots, and convergence trajectories with divergence markers for failed runs.


