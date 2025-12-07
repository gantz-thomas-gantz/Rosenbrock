"""
MPI-parallel hyperparameter sweep for gradient descent optimizers.

Usage:
    mpirun -n 128 python E1_HyperparameterSweepMPI.py --tol 1e-6 --max_iters 25000 --num_starts 100
"""

import argparse
import csv
import pickle
import numpy as np
from typing import List, Dict, Any, Tuple
from itertools import product
from mpi4py import MPI

from A1_Rosenbrock import RosenbrockClass
from B1_GradientNormStopCriterion import GradientNormStopCriterionClass
from C_GradientDescent import GradientDescentAbstractClass
from C1_VanillaGD import VanillaGradientDescentClass
from C2_MomentumGD import MomentumGradientDescentClass
from C3_ArmijoGD import ArmijoGradientDescentClass
from C4_OptimalStepGD import OptimalStepGradientDescentClass
from C5_RMSPropGD import RMSPropGradientDescentClass
from C6_AdamGD import AdamGradientDescentClass
from C7_NesterovAcceleratedGD import NesterovAcceleratedGradientDescentClass
from C8_GradientClippingGD import GradientClippingGradientDescentClass
from C9_PolyakStepGD import PolyakStepGradientDescentClass
from C10_StepDecayGD import StepDecayGradientDescentClass
from D_Benchmarker import BenchmarkerClass

# Parse command line arguments
parser = argparse.ArgumentParser(description='Hyperparameter sweep for gradient descent optimizers')
parser.add_argument('--tol', type=float, default=1e-6, help='Gradient norm tolerance for stopping')
parser.add_argument('--max_iters', type=int, default=1000, help='Maximum number of iterations')
parser.add_argument('--num_starts', type=int, default=5, help='Number of random starting points')
args = parser.parse_args()

# MPI setup
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Hyperparameter grids for each optimizer
# Target: ~128 total configurations

# Learning rates to explore (capped at 0.01 to avoid divergence)
learning_rates = [0.0001, 0.0005, 0.001, 0.005, 0.01]

# Momentum/beta values
betas = [0.5, 0.9, 0.99]

# RMSProp/Adam rho values  
rhos = [0.9, 0.99, 0.999]

# Generate all optimizer configurations
def generate_optimizer_configs(criterion):
    configs = []
    
    # 1. Vanilla GD: 5 configs (5 learning rates)
    for t in learning_rates:
        configs.append(VanillaGradientDescentClass(criterion=criterion, t=t))
    
    # 2. Momentum GD: 15 configs (5 lr × 3 beta)
    for t, beta in product(learning_rates, betas):
        configs.append(MomentumGradientDescentClass(criterion=criterion, t=t, beta=beta))
    
    # 3. Armijo GD: 12 configs (3 eta0 × 2 rho × 2 alpha) - adaptive, so safe
    for eta0, rho, alpha in product([0.5, 1.0, 2.0], [0.5, 0.8], [1e-4, 1e-3]):
        configs.append(ArmijoGradientDescentClass(criterion=criterion, eta0=eta0, rho=rho, alpha=alpha))
    
    # 4. Optimal Step GD: 3 configs (3 intervals) - adaptive, so safe
    for interval in [(0.0, 0.5), (0.0, 1.0), (0.0, 2.0)]:
        configs.append(OptimalStepGradientDescentClass(criterion=criterion, interval=interval))
    
    # 5. RMSProp GD: 15 configs (5 lr × 3 rho)
    for t, rho in product(learning_rates, rhos):
        configs.append(RMSPropGradientDescentClass(criterion=criterion, t=t, rho=rho))
    
    # 6. Adam GD: 45 configs (5 lr × 3 beta × 3 rho)
    for t, beta, rho in product(learning_rates, betas, rhos):
        configs.append(AdamGradientDescentClass(criterion=criterion, t=t, beta=beta, rho=rho))
    
    # 7. Nesterov GD: 15 configs (5 lr × 3 beta)
    for t, beta in product(learning_rates, betas):
        configs.append(NesterovAcceleratedGradientDescentClass(criterion=criterion, t=t, beta=beta))
    
    # 8. Gradient Clipping GD: 15 configs (5 lr × 3 tau) - clipping helps stability
    for t, tau in product(learning_rates, [0.5, 1.0, 2.0]):
        configs.append(GradientClippingGradientDescentClass(criterion=criterion, t=t, tau=tau))
    
    # 9. Polyak Step GD: 1 config (no hyperparameters) - adaptive, so safe
    configs.append(PolyakStepGradientDescentClass(criterion=criterion))
    
    # 10. Step Decay GD: 15 configs (5 lr × 3 gamma)
    for t, gamma in product(learning_rates, [0.99, 0.999, 0.9999]):
        configs.append(StepDecayGradientDescentClass(criterion=criterion, t=t, gamma=gamma))
    
    return configs

# Setup
num_starts = args.num_starts
np.random.seed(19)  # For reproducibility
x0_list = [np.random.uniform(0.0, 2.0, size=2) for _ in range(num_starts)]

rosenbrock = RosenbrockClass(a=1.0, b=100.0)
criterion = GradientNormStopCriterionClass(tol=args.tol, max_iters=args.max_iters)

# Generate all optimizer configurations
optimizers = generate_optimizer_configs(criterion)
num_optimizers = len(optimizers)

# Create all (optimizer_idx, start_idx) work items
work_items = [(i, j) for i in range(num_optimizers) for j in range(num_starts)]
total_work = len(work_items)

if rank == 0:
    print(f"Total optimizer configurations: {num_optimizers}")
    print(f"MPI processes: {size}")
    print(f"Starting points per config: {num_starts}")
    print(f"Total work items: {total_work}")

# Distribute work items across MPI ranks
local_work = [work_items[i] for i in range(total_work) if i % size == rank]
local_total = len(local_work)

# Fixed-length arrays for reduce operations (trajectory plots)
TRAJ_LEN = args.max_iters
x_opt = rosenbrock.x_opt

# Local accumulators for averages (only converged runs)
local_f_sum = np.zeros(TRAJ_LEN, dtype=np.float64)
local_d_sum = np.zeros(TRAJ_LEN, dtype=np.float64)
local_g_sum = np.zeros(TRAJ_LEN, dtype=np.float64)
local_converged_count = 0

# Track best result locally (lowest mean iterations among converged)
local_best_f = None  # f(x) trajectory for best
local_best_d = None  # distance trajectory for best
local_best_g = None  # grad norm trajectory for best
local_best_it = float('inf')
local_best_name = ""

# Each rank runs its assigned (optimizer, start) pairs
local_results: List[Tuple] = []
for idx, (opt_idx, start_idx) in enumerate(local_work):
    optimizer = optimizers[opt_idx]
    x0 = x0_list[start_idx]
    
    bm = BenchmarkerClass(objective=rosenbrock, optimizer=optimizer)
    bm.run(x0=x0)
    
    X = bm.BenchmarkResult.X
    G = bm.BenchmarkResult.G
    it = len(X) - 1
    diverged = bm.BenchmarkResult.diverged
    converged = (not diverged) and (it < args.max_iters)
    
    # Store only what's needed for boxplot (lightweight tuple)
    local_results.append((
        opt_idx,
        optimizer.name,
        start_idx,
        it,
        diverged,
        converged
    ))
    
    # Compute trajectories for converged runs (for average plots)
    if converged:
        local_converged_count += 1
        
        # Compute f(x), distance, grad_norm at each iteration
        f_vals = np.array([rosenbrock.f(x) for x in X])
        d_vals = np.array([np.linalg.norm(x - x_opt) for x in X])
        g_vals = np.array([np.linalg.norm(g) for g in G])
        
        # Resample to fixed length (or pad if shorter)
        def resample_to_fixed(arr, target_len):
            """Resample array to fixed length, padding with final value if needed."""
            n = len(arr)
            if n >= target_len:
                # Subsample
                indices = np.linspace(0, n - 1, target_len, dtype=int)
                return arr[indices]
            else:
                # Pad with final value
                result = np.zeros(target_len)
                result[:n] = arr
                result[n:] = arr[-1]
                return result
        
        local_f_sum += resample_to_fixed(f_vals, TRAJ_LEN)
        local_d_sum += resample_to_fixed(d_vals, TRAJ_LEN)
        local_g_sum += resample_to_fixed(g_vals, TRAJ_LEN)
        
        # Track best (lowest iterations among converged)
        if it < local_best_it:
            local_best_it = it
            local_best_name = optimizer.name
            local_best_f = resample_to_fixed(f_vals, TRAJ_LEN)
            local_best_d = resample_to_fixed(d_vals, TRAJ_LEN)
            local_best_g = resample_to_fixed(g_vals, TRAJ_LEN)
    
    # Print progress from rank 0 (representative sample)
    if rank == 0 and (idx + 1) % max(1, local_total // 20) == 0:
        progress = (idx + 1) / local_total * 100
        print(f"[Progress] Rank 0: {idx + 1}/{local_total} ({progress:.1f}%) completed")

# Convert to tuple for more reliable pickling
local_results = tuple(local_results)

# === MPI Communication ===

# 1. Gather boxplot data (lightweight tuples)
all_results = comm.gather(local_results, root=0)

# 2. Reduce trajectory sums for averages
global_f_sum = np.zeros(TRAJ_LEN, dtype=np.float64)
global_d_sum = np.zeros(TRAJ_LEN, dtype=np.float64)
global_g_sum = np.zeros(TRAJ_LEN, dtype=np.float64)
global_converged_count = np.array([0], dtype=np.int64)
local_converged_arr = np.array([local_converged_count], dtype=np.int64)

comm.Reduce(local_f_sum, global_f_sum, op=MPI.SUM, root=0)
comm.Reduce(local_d_sum, global_d_sum, op=MPI.SUM, root=0)
comm.Reduce(local_g_sum, global_g_sum, op=MPI.SUM, root=0)
comm.Reduce(local_converged_arr, global_converged_count, op=MPI.SUM, root=0)

# 3. Find global best (lowest iterations) - gather candidates then pick best on rank 0
best_candidate = (local_best_it, rank, local_best_name, local_best_f, local_best_d, local_best_g)
all_best_candidates = comm.gather(best_candidate, root=0)

# Rank 0 combines and saves results
if rank == 0:
    if all_results is None:
        print("No results gathered on rank 0.")
    else:
        # Flatten gathered results (tuples)
        flat_results = [r for result_tuple in all_results for r in result_tuple]
        
        # Reorganize by optimizer (for boxplot CSV)
        combined: Dict[int, Dict[str, Any]] = {}
        for r in flat_results:
            opt_idx, opt_name, start_idx, it, diverged, converged = r
            if opt_idx not in combined:
                combined[opt_idx] = {
                    'name': opt_name,
                    'runs': {}
                }
            combined[opt_idx]['runs'][start_idx] = {
                'it': it,
                'diverged': diverged,
                'converged': converged
            }
        
        # Compute statistics for each optimizer
        for opt_idx, data in combined.items():
            iterations_list = [run['it'] for run in data['runs'].values()]
            converged_count = sum(1 for run in data['runs'].values() if run['converged'])
            data['it_mean'] = sum(iterations_list) / len(iterations_list)
            data['it_min'] = min(iterations_list)
            data['it_max'] = max(iterations_list)
            data['convergence_rate'] = converged_count / len(iterations_list)
        
        # Sort by convergence rate (desc), then by mean iterations (asc)
        benchmarkers: Dict[int, Dict[str, Any]] = dict(
            sorted(combined.items(), key=lambda x: (-x[1]['convergence_rate'], x[1]['it_mean']))
        )
        
        # Pretty print results
        print("\n" + "=" * 90)
        print(f"{'HYPERPARAMETER SWEEP RESULTS':^90}")
        print(f"{'(' + str(len(benchmarkers)) + ' configurations, ' + str(num_starts) + ' runs each)':^90}")
        print("=" * 90)
        
        max_name_len = max(len(data['name']) for data in benchmarkers.values())
        print(f"\n{'Rank':<6} {'Optimizer':<{max_name_len + 2}} {'Conv%':>8} {'Mean':>10} {'Min':>8} {'Max':>8}")
        print("-" * (max_name_len + 50))
        
        for rank_num, (idx, data) in enumerate(benchmarkers.items(), 1):
            conv_pct = data['convergence_rate'] * 100
            print(f"{rank_num:<6} {data['name']:<{max_name_len + 2}} {conv_pct:>7.1f}% {data['it_mean']:>10.1f} {data['it_min']:>8} {data['it_max']:>8}")
        
        print("-" * (max_name_len + 50))
        print()
        
        # Save summary results to CSV
        csv_path = 'F_HyperparameterResults.csv'
        with open(csv_path, 'w', newline='') as f:
            fieldnames = ['optimizer', 'run_id', 'iterations', 'converged', 'diverged']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for idx, data in benchmarkers.items():
                for run_id, run_data in data['runs'].items():
                    writer.writerow({
                        'optimizer': data['name'],
                        'run_id': run_id,
                        'iterations': run_data['it'],
                        'converged': run_data['converged'],
                        'diverged': run_data['diverged']
                    })
        
        print(f"Summary results saved to {csv_path}")
        
        # Compute average trajectories
        total_converged = global_converged_count[0]
        if total_converged > 0:
            avg_f = global_f_sum / total_converged
            avg_d = global_d_sum / total_converged
            avg_g = global_g_sum / total_converged
        else:
            avg_f = np.zeros(TRAJ_LEN)
            avg_d = np.zeros(TRAJ_LEN)
            avg_g = np.zeros(TRAJ_LEN)
        
        # Find global best from candidates
        best_it = float('inf')
        best_name = ""
        best_f = None
        best_d = None
        best_g = None
        for candidate in all_best_candidates:
            cand_it, cand_rank, cand_name, cand_f, cand_d, cand_g = candidate
            if cand_f is not None and cand_it < best_it:
                best_it = cand_it
                best_name = cand_name
                best_f = cand_f
                best_d = cand_d
                best_g = cand_g
        
        # Save trajectory data for plotting
        trajectory_data = {
            'avg_f': avg_f,
            'avg_d': avg_d,
            'avg_g': avg_g,
            'best_name': best_name,
            'best_it': best_it,
            'best_f': best_f,
            'best_d': best_d,
            'best_g': best_g,
            'total_converged': total_converged,
            'trajectory_len': TRAJ_LEN
        }
        
        # Save full data to pickle (now much smaller - just stats + trajectories)
        pickle_path = 'F_HyperparameterResults.pkl'
        with open(pickle_path, 'wb') as f:
            pickle.dump({
                'benchmarkers': benchmarkers,
                'trajectories': trajectory_data
            }, f)
        
        print(f"Full data saved to {pickle_path}")
        print(f"Total converged runs: {total_converged}")
        if best_name:
            print(f"Best optimizer: {best_name} ({best_it} iterations)")
        
        # Print top 10 configurations
        print("\n" + "=" * 60)
        print("TOP 10 CONFIGURATIONS")
        print("=" * 60)
        for rank_num, (idx, data) in enumerate(list(benchmarkers.items())[:10], 1):
            print(f"{rank_num}. {data['name']}")
            print(f"   Convergence: {data['convergence_rate']*100:.0f}%, Mean iters: {data['it_mean']:.1f}")
