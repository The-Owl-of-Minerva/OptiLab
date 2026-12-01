"""Run a reproducible optimizer comparison and export traces."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from optilab import quadratic, regression, solve


def run(kind, iterations, seed, output, condition=20, penalty=.1):
    problem = quadratic(condition, seed) if kind == "quadratic" else regression(kind, penalty=penalty, seed=seed)
    methods = ["prox", "fista"] if problem.l1 else ["gd", "momentum", "adam", "newton", "bfgs"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    traces = {m: solve(problem, m, iterations) for m in methods}
    with (output/"trace.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "iteration", "objective", "stationarity", "seconds"])
        writer.writeheader()
        for m, rows in traces.items():
            for row in rows:
                writer.writerow({k:v for k,v in dict(method=m, **row).items() if k != "x"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for m, rows in traces.items():
        axes[0].plot([r["iteration"] for r in rows], [r["objective"] for r in rows], label=m)
        axes[1].semilogy([r["iteration"] for r in rows], np.maximum([r["stationarity"] for r in rows], 1e-15), label=m)
        print(f"{m:10s} objective={rows[-1]['objective']:.8f} residual={rows[-1]['stationarity']:.3g} steps={len(rows)-1}")
    for ax, label in zip(axes, ["Objective value", "Stationarity residual"]):
        ax.set(xlabel="Iteration", ylabel=label)
        ax.legend()
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output/"convergence.png", dpi=160)
    plt.close(fig)
    return traces


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", choices=["quadratic", "ridge", "lasso", "logistic"], default="lasso")
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--condition", type=float, default=20)
    p.add_argument("--penalty", type=float, default=.1)
    p.add_argument("--output", default="results")
    a = p.parse_args()
    run(a.problem, a.iterations, a.seed, a.output, a.condition, a.penalty)
