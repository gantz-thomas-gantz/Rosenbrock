"""
Visualization of hyperparameter sweep results.

Usage:
    python G_Plot.py --max_iters 25000
"""

import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from typing import Dict, Any, List

# Set up matplotlib for publication-quality plots
plt.rcParams.update({
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': 14,
    'axes.labelsize': 18,
    'axes.titlesize': 20,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
    'figure.titlesize': 22,
    'text.usetex': False,
    'axes.linewidth': 1.2,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'lines.linewidth': 2,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})


def load_data():
    """Load sweep results from CSV and pickle."""
    df = pd.read_csv('F_HyperparameterResults.csv')
    with open('F_HyperparameterResults.pkl', 'rb') as f:
        data = pickle.load(f)
    if isinstance(data, dict) and 'benchmarkers' in data:
        benchmarkers = data['benchmarkers']
        trajectories = data['trajectories']
    else:
        benchmarkers = data
        trajectories = None
    return df, benchmarkers, trajectories


def plot_iterations_boxplot(df: pd.DataFrame, max_iters: int = 25000, save_path: str = 'plot_boxplot.pdf') -> Dict[int, str]:
    """Boxplot of iteration counts. Returns rank -> optimizer mapping."""
    stats = []
    for opt in df['optimizer'].unique():
        opt_df = df[df['optimizer'] == opt]
        conv_rate = opt_df['converged'].mean() * 100
        div_rate = opt_df['diverged'].mean() * 100
        
        converged_runs = opt_df[(opt_df['converged'] == True)]
        mean_iters = converged_runs['iterations'].mean() if len(converged_runs) > 0 else max_iters
        
        stats.append({
            'optimizer': opt,
            'conv_rate': conv_rate,
            'div_rate': div_rate,
            'mean_iters': mean_iters,
            'has_diverged': div_rate > 0
        })
    
    stats_df = pd.DataFrame(stats)
    
    # Sort: conv_rate desc, mean_iters asc; diverged last
    stats_df['sort_key'] = stats_df.apply(
        lambda r: (0 if r['conv_rate'] > 0 else (1 if not r['has_diverged'] else 2), 
                   -r['conv_rate'], 
                   r['mean_iters']), axis=1)
    stats_df = stats_df.sort_values('sort_key').reset_index(drop=True)
    
    optimizers = stats_df['optimizer'].tolist()
    optimizer_stats = {row['optimizer']: row for _, row in stats_df.iterrows()}
    rank_to_optimizer = {i+1: opt for i, opt in enumerate(optimizers)}
    
    configs_per_row = 36
    n_rows = (len(optimizers) + configs_per_row - 1) // configs_per_row
    
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 4 * n_rows), sharex=False)
    if n_rows == 1:
        axes = [axes]
    
    # Color by optimizer type
    optimizer_types = list(set(opt.split('(')[0].strip() for opt in optimizers))
    optimizer_types.sort()
    type_colors = {t: plt.cm.tab10(i % 10) for i, t in enumerate(optimizer_types)}
    
    for row_idx, ax in enumerate(axes):
        start_idx = row_idx * configs_per_row
        end_idx = min(start_idx + configs_per_row, len(optimizers))
        row_optimizers = optimizers[start_idx:end_idx]
        
        if not row_optimizers:
            ax.set_visible(False)
            continue
        
        data = []
        for opt in row_optimizers:
            opt_df = df[df['optimizer'] == opt]
            converged_iters = opt_df[opt_df['converged'] == True]['iterations'].values
            data.append(converged_iters if len(converged_iters) > 0 else np.array([]))
        
        positions = np.arange(1, len(data) + 1)
        bp = ax.boxplot(data, positions=positions, patch_artist=True, 
                        widths=0.5, manage_ticks=False)
        
        for i, (patch, opt) in enumerate(zip(bp['boxes'], row_optimizers)):
            opt_type = opt.split('(')[0].strip()
            color = type_colors[opt_type]
            opt_stat = optimizer_stats[opt]
            
            if len(data[i]) == 0:
                # No converged runs
                patch.set_facecolor('none')
                patch.set_edgecolor('none')
                bp['whiskers'][i*2].set_visible(False)
                bp['whiskers'][i*2+1].set_visible(False)
                bp['caps'][i*2].set_visible(False)
                bp['caps'][i*2+1].set_visible(False)
                bp['medians'][i].set_visible(False)
                
                if opt_stat['has_diverged']:
                    # Diverged: X marker
                    ax.scatter(positions[i], max_iters * 0.02, marker='x', 
                              c='red', s=100, linewidths=2, zorder=5)
                else:
                    # Hit max_iters
                    ax.hlines(max_iters, positions[i] - 0.2, positions[i] + 0.2, 
                             colors=color, linewidths=2, zorder=5)
            elif opt_stat['has_diverged'] and opt_stat['conv_rate'] < 100:
                # Partial convergence
                patch.set_facecolor(color)
                patch.set_edgecolor('black')
                patch.set_linewidth(0.8)
                patch.set_alpha(0.8)
                patch.set_hatch('///')
            else:
                patch.set_facecolor(color)
                patch.set_edgecolor('black')
                patch.set_linewidth(0.8)
                patch.set_alpha(0.8)
        
        # Style whiskers, caps, medians
        for whisker in bp['whiskers']:
            if whisker.get_visible():
                whisker.set(color='black', linewidth=0.8)
        for cap in bp['caps']:
            if cap.get_visible():
                cap.set(color='black', linewidth=0.8)
        for median in bp['medians']:
            if median.get_visible():
                median.set(color='darkred', linewidth=3.0)
        for flier in bp['fliers']:
            flier.set(marker='.', markerfacecolor='gray', markersize=3, alpha=0.5)
        
        ranks = list(range(start_idx + 1, end_idx + 1))
        ax.set_xticks(positions)
        ax.set_xticklabels([str(r) for r in ranks], fontsize=16)
        ax.set_xlim(0.5, len(positions) + 0.5)
        ax.set_ylabel('Iterations', fontsize=25, labelpad=12)
        ax.tick_params(axis='y', labelsize=18)
        
        ax.set_ylim(0, max_iters)
        
        def thousands_formatter(x, pos):
            if x >= 1000:
                return f'{int(x/1000)}k'
            return f'{int(x)}'
        ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # Legend
    legend_patches = [plt.Rectangle((0, 0), 1, 1, facecolor=type_colors[t], 
                                     edgecolor='black', alpha=0.8) 
                      for t in optimizer_types]
    legend_patches.append(plt.Rectangle((0, 0), 1, 1, facecolor='white', 
                                         edgecolor='black', hatch='///'))
    legend_labels = optimizer_types + ['Partial divergence']
    
    fig.legend(legend_patches, legend_labels, loc='upper center', 
               ncol=min(6, len(legend_labels)), bbox_to_anchor=(0.5, 1.02),
               fontsize=16, framealpha=0.9)
    
    axes[-1].set_xlabel('Optimizer Rank (sorted by convergence rate, then mean iterations)', fontsize=20, labelpad=12)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Box plot saved to {save_path}")
    
    return rank_to_optimizer


def plot_iterations_violin(df: pd.DataFrame, max_iters: int = 25000, save_path: str = 'plot_violin.pdf') -> Dict[int, str]:
    """Violin plot of iteration counts. Returns rank -> optimizer mapping."""
    stats = []
    for opt in df['optimizer'].unique():
        opt_df = df[df['optimizer'] == opt]
        conv_rate = opt_df['converged'].mean() * 100
        div_rate = opt_df['diverged'].mean() * 100
        
        converged_runs = opt_df[(opt_df['converged'] == True)]
        if len(converged_runs) > 0:
            mean_iters = converged_runs['iterations'].mean()
        else:
            mean_iters = max_iters
        
        stats.append({
            'optimizer': opt,
            'conv_rate': conv_rate,
            'div_rate': div_rate,
            'mean_iters': mean_iters,
            'has_diverged': div_rate > 0
        })
    
    stats_df = pd.DataFrame(stats)
    stats_df['sort_key'] = stats_df.apply(
        lambda r: (0 if r['conv_rate'] > 0 else (1 if not r['has_diverged'] else 2), 
                   -r['conv_rate'], 
                   r['mean_iters']), axis=1)
    stats_df = stats_df.sort_values('sort_key').reset_index(drop=True)
    
    optimizers = stats_df['optimizer'].tolist()
    optimizer_stats = {row['optimizer']: row for _, row in stats_df.iterrows()}
    rank_to_optimizer = {i+1: opt for i, opt in enumerate(optimizers)}
    configs_per_row = 36
    n_rows = (len(optimizers) + configs_per_row - 1) // configs_per_row
    
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 4 * n_rows), sharex=False)
    if n_rows == 1:
        axes = [axes]
    
    # Color by optimizer type
    optimizer_types = list(set(opt.split('(')[0].strip() for opt in optimizers))
    optimizer_types.sort()
    type_colors = {t: plt.cm.tab10(i % 10) for i, t in enumerate(optimizer_types)}
    
    for row_idx, ax in enumerate(axes):
        start_idx = row_idx * configs_per_row
        end_idx = min(start_idx + configs_per_row, len(optimizers))
        row_optimizers = optimizers[start_idx:end_idx]
        
        if not row_optimizers:
            ax.set_visible(False)
            continue
        
        data = []
        valid_positions = []
        valid_optimizers = []
        for i, opt in enumerate(row_optimizers):
            opt_df = df[df['optimizer'] == opt]
            converged_iters = opt_df[opt_df['converged'] == True]['iterations'].values
            if len(converged_iters) > 1:  # Need at least 2 points for violin
                data.append(converged_iters)
                valid_positions.append(i + 1)
                valid_optimizers.append(opt)
        
        positions = np.arange(1, len(row_optimizers) + 1)
        
        if len(data) > 0:
            vp = ax.violinplot(data, positions=valid_positions, widths=0.7,
                               showmeans=False, showmedians=True, showextrema=False)
            
            for body, opt in zip(vp['bodies'], valid_optimizers):
                opt_type = opt.split('(')[0].strip()
                body.set_facecolor(type_colors[opt_type])
                body.set_edgecolor('black')
                body.set_linewidth(0.8)
                body.set_alpha(0.8)
            
            vp['cmedians'].set_color('darkred')
            vp['cmedians'].set_linewidth(2.0)
        
        for i, opt in enumerate(row_optimizers):
            if (i + 1) not in valid_positions:
                opt_stat = optimizer_stats[opt]
                opt_type = opt.split('(')[0].strip()
                color = type_colors[opt_type]
                
                if opt_stat['has_diverged']:
                    ax.scatter(i + 1, max_iters * 0.02, marker='x', 
                              c='red', s=100, linewidths=2, zorder=5)
                else:
                    ax.hlines(max_iters, i + 0.8, i + 1.2, 
                             colors=color, linewidths=2, zorder=5)
        
        ranks = list(range(start_idx + 1, end_idx + 1))
        ax.set_xticks(positions)
        ax.set_xticklabels([str(r) for r in ranks], fontsize=16)
        ax.set_xlim(0.5, len(positions) + 0.5)
        ax.set_ylabel('Iterations', fontsize=25, labelpad=12)
        ax.tick_params(axis='y', labelsize=18)
        
        ax.set_ylim(0, max_iters)
        
        def thousands_formatter(x, pos):
            if x >= 1000:
                return f'{int(x/1000)}k'
            return f'{int(x)}'
        ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    legend_patches = [plt.Rectangle((0, 0), 1, 1, facecolor=type_colors[t], 
                                     edgecolor='black', alpha=0.8) 
                      for t in optimizer_types]
    fig.legend(legend_patches, optimizer_types, loc='upper center', 
               ncol=min(5, len(optimizer_types)), bbox_to_anchor=(0.5, 1.02),
               fontsize=16, framealpha=0.9)
    
    axes[-1].set_xlabel('Optimizer Rank (sorted by convergence rate, then mean iterations)', fontsize=20, labelpad=12)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Violin plot saved to {save_path}")
    
    return rank_to_optimizer


def plot_convergence(trajectories: Dict[str, Any],
                     save_path: str = 'plot_convergence.pdf') -> None:
    """Plot f(x) vs iteration: best run and average."""
    if trajectories is None:
        print("No trajectory data available for convergence plot.")
        return
    
    avg_f = trajectories['avg_f']
    best_f = trajectories['best_f']
    best_name = trajectories['best_name']
    best_it = trajectories['best_it']
    traj_len = trajectories['trajectory_len']
    
    if best_f is None:
        print("No best run data available for convergence plot.")
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    n_points = len(best_f)
    best_end_idx = int(n_points * best_it / traj_len) + 1
    best_x = np.linspace(1, best_it, best_end_idx)
    best_y = best_f[:best_end_idx]
    avg_x = np.linspace(1, traj_len, len(avg_f))
    
    ax.semilogy(best_x, best_y, '-', color='#2ecc71', linewidth=2.5, 
                label=rf"{best_name} ({best_it} iters)")
    ax.semilogy(avg_x, avg_f, '-', color='#3498db', linewidth=2.5, 
                label=r'$\mathrm{Average}\;(\mathrm{converged\;runs})$')
    
    ax.set_xscale('log')
    ax.set_xlabel(r'$\mathrm{Iteration}$', fontsize=25, labelpad=12)
    ax.set_ylabel(r'$f(x)$', fontsize=25, labelpad=12)
    ax.tick_params(axis='both', labelsize=22)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.3), ncol=1,
              framealpha=0.9, edgecolor='gray', fontsize=16,
              handlelength=2.2, handletextpad=0.8)
    
    def thousands_formatter(x, pos):
        if x >= 1000:
            return f'{int(x/1000)}k'
        return f'{int(x)}'
    ax.xaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300)
    plt.close()
    print(f"Convergence plot saved to {save_path}")


def plot_grad_norm(trajectories: Dict[str, Any],
                   save_path: str = 'plot_grad_norm.pdf') -> None:
    """Plot ||grad f|| vs iteration: best run and average."""
    if trajectories is None:
        print("No trajectory data available for gradient norm plot.")
        return
    
    avg_g = trajectories['avg_g']
    best_g = trajectories['best_g']
    best_name = trajectories['best_name']
    best_it = trajectories['best_it']
    traj_len = trajectories['trajectory_len']
    
    if best_g is None:
        print("No best run data available for gradient norm plot.")
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    n_points = len(best_g)
    best_end_idx = int(n_points * best_it / traj_len) + 1
    best_x = np.linspace(1, best_it, best_end_idx)
    best_y = best_g[:best_end_idx]
    avg_x = np.linspace(1, traj_len, len(avg_g))
    
    ax.semilogy(best_x, best_y, '-', color='#2ecc71', linewidth=2.5,
                label=rf"{best_name} ({best_it} iters)")
    ax.semilogy(avg_x, avg_g, '-', color='#3498db', linewidth=2.5, 
                label=r'$\mathrm{Average}\;(\mathrm{converged\;runs})$')
    
    ax.set_xscale('log')
    ax.set_xlabel(r'$\mathrm{Iteration}$', fontsize=25, labelpad=12)
    ax.set_ylabel(r'$\|\nabla f(x)\|_2$', fontsize=25, labelpad=12)
    ax.tick_params(axis='both', labelsize=22)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.3), ncol=1,
              framealpha=0.9, edgecolor='gray', fontsize=16,
              handlelength=2.2, handletextpad=0.8)
    
    def thousands_formatter(x, pos):
        if x >= 1000:
            return f'{int(x/1000)}k'
        return f'{int(x)}'
    ax.xaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300)
    plt.close()
    print(f"Gradient norm plot saved to {save_path}")


def plot_distance_to_optimum(trajectories: Dict[str, Any],
                              save_path: str = 'plot_distance.pdf') -> None:
    """Plot ||x - x*|| vs iteration: best run and average."""
    if trajectories is None:
        print("No trajectory data available for distance plot.")
        return
    
    avg_d = trajectories['avg_d']
    best_d = trajectories['best_d']
    best_name = trajectories['best_name']
    best_it = trajectories['best_it']
    traj_len = trajectories['trajectory_len']
    
    if best_d is None:
        print("No best run data available for distance plot.")
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    n_points = len(best_d)
    best_end_idx = int(n_points * best_it / traj_len) + 1
    best_x = np.linspace(1, best_it, best_end_idx)
    best_y = best_d[:best_end_idx]
    avg_x = np.linspace(1, traj_len, len(avg_d))
    
    ax.semilogy(best_x, best_y, '-', color='#2ecc71', linewidth=2.5,
                label=rf"{best_name} ({best_it} iters)")
    ax.semilogy(avg_x, avg_d, '-', color='#3498db', linewidth=2.5, 
                label=r'$\mathrm{Average}\;(\mathrm{converged\;runs})$')
    
    ax.set_xscale('log')
    ax.set_xlabel(r'$\mathrm{Iteration}$', fontsize=25, labelpad=12)
    ax.set_ylabel(r'$\|x - x^*\|_2$', fontsize=25, labelpad=12)
    ax.tick_params(axis='both', labelsize=22)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.3), ncol=1,
              framealpha=0.9, edgecolor='gray', fontsize=16,
              handlelength=2.2, handletextpad=0.8)
    
    def thousands_formatter(x, pos):
        if x >= 1000:
            return f'{int(x/1000)}k'
        return f'{int(x)}'
    ax.xaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300)
    plt.close()
    print(f"Distance to optimum plot saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate plots from hyperparameter sweep results')
    parser.add_argument('--max_iters', type=int, default=25000, 
                        help='Maximum number of iterations (for y-axis limit on boxplot)')
    args = parser.parse_args()
    df, benchmarkers, trajectories = load_data()
    
    print("Generating box plot...")
    rank_to_optimizer = plot_iterations_boxplot(df, max_iters=args.max_iters)
    
    print("\nGenerating violin plot...")
    plot_iterations_violin(df, max_iters=args.max_iters)
    
    print("\n" + "=" * 95)
    print(f"{'OPTIMIZER RANK TABLE (sorted by convergence rate, then mean iterations)':^95}")
    print("=" * 95)
    print(f"{'Rank':<6} {'Optimizer':<50} {'Conv%':>8} {'Mean':>10} {'Status':<15}")
    print("-" * 95)
    for rank, optimizer in rank_to_optimizer.items():
        opt_df = df[df['optimizer'] == optimizer]
        conv_rate = opt_df['converged'].mean() * 100
        div_rate = opt_df['diverged'].mean() * 100
        converged_runs = opt_df[opt_df['converged'] == True]
        if len(converged_runs) > 0:
            mean_iters = converged_runs['iterations'].mean()
        else:
            mean_iters = args.max_iters
        
        if conv_rate == 100:
            status = "✓ Converged"
        elif conv_rate > 0:
            status = f"Partial ({div_rate:.0f}% div)"
        elif div_rate > 0:
            status = "✗ Diverged"
        else:
            status = "— No conv"
        
        print(f"{rank:<6} {optimizer:<50} {conv_rate:>7.1f}% {mean_iters:>10.1f} {status:<15}")
    print("-" * 95)
    
    print("\n" + "=" * 95)
    print("LaTeX BOOKTABS TABLE (copy below into your report)")
    print("=" * 95)
    print(r"""
\begin{table}[htbp]
\centering
\caption{Hyperparameter sweep results for gradient descent optimizers on the Rosenbrock function (100 runs each, max 25,000 iterations).}
\label{tab:optimizer_results}
\small
\begin{tabular}{rlrrr}
\toprule
\textbf{Rank} & \textbf{Optimizer} & \textbf{Conv. \%} & \textbf{Mean Iters} & \textbf{Status} \\
\midrule""")
    
    last_conv_rate = None
    for rank, optimizer in rank_to_optimizer.items():
        opt_df = df[df['optimizer'] == optimizer]
        conv_rate = opt_df['converged'].mean() * 100
        div_rate = opt_df['diverged'].mean() * 100
        converged_runs = opt_df[opt_df['converged'] == True]
        if len(converged_runs) > 0:
            mean_iters = converged_runs['iterations'].mean()
        else:
            mean_iters = args.max_iters
        
        if conv_rate == 100:
            status = r"\checkmark"
        elif conv_rate > 0:
            status = f"Partial"
        elif div_rate > 0:
            status = r"$\times$"
        else:
            status = "---"
        
        opt_latex = optimizer.replace('_', r'\_').replace('beta', r'$\beta$').replace('rho', r'$\rho$').replace('gamma', r'$\gamma$').replace('alpha', r'$\alpha$').replace('tau', r'$\tau$').replace('eta0', r'$\eta_0$')
        
        # Midrule between categories
        if last_conv_rate is not None:
            if last_conv_rate == 100 and conv_rate < 100:
                print(r"\midrule")
            elif last_conv_rate > 0 and conv_rate == 0:
                print(r"\midrule")
        
        print(f"{rank} & {opt_latex} & {conv_rate:.1f}\\% & {mean_iters:.0f} & {status} \\\\")
        last_conv_rate = conv_rate
    
    print(r"""\bottomrule
\end{tabular}
\end{table}
""")
    print("=" * 95)
    
    print("\nGenerating convergence plot...")
    plot_convergence(trajectories)
    
    print("\nGenerating gradient norm plot...")
    plot_grad_norm(trajectories)
    
    print("\nGenerating distance to optimum plot...")
    plot_distance_to_optimum(trajectories)
    
    print("\nAll plots generated successfully!")


if __name__ == '__main__':
    main()
