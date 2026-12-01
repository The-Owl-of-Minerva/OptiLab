"""Run a reproducible optimizer comparison and export traces."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from optilab import quadratic, regression, solve, constrained_quadratic
from optilab.reference import reference_solution


def run(kind, iterations, seed, output, condition=20, penalty=.1):
    if kind in {"box", "simplex"}:
        problem=constrained_quadratic(kind,condition,seed)
        methods=["pgd","admm"]
    elif kind == "quadratic":
        problem=quadratic(condition,seed)
        methods=["gd","momentum","adam","newton","bfgs"]
    else:
        problem=regression(kind,penalty=penalty,seed=seed)
        methods=["prox","fista","admm"] if problem.l1 else ["gd","momentum","adam","newton","bfgs"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    traces = {m: solve(problem, m, iterations) for m in methods}
    ref, ref_name, ref_success=reference_solution(problem)
    ref_value=problem.value(ref)
    ref_residual=problem.stationarity(ref)
    ref_feasibility=problem.feasibility(ref) if kind in {"box","simplex"} else 0.
    ref_valid=bool(np.isfinite(ref_value) and ref_residual<=1e-4 and ref_feasibility<=1e-7)
    print(f"Reference: {ref_name}, status={ref_success}, checked={ref_valid}, objective={ref_value:.10g}, stationarity={ref_residual:.3g}")
    with (output/"trace.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "iteration", "objective", "stationarity", "seconds",
            "feasibility","primal_residual","dual_residual","eps_primal","eps_dual",
            "reference_objective","reference_valid","objective_gap"])
        writer.writeheader()
        for m, rows in traces.items():
            for row in rows:
                writer.writerow({k:v for k,v in dict(method=m, **row, reference_objective=ref_value,
                    reference_valid=ref_valid,objective_gap=row["objective"]-ref_value if ref_valid else None).items() if k != "x"})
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
    if "admm" in traces:
        rows=traces["admm"][1:]
        fig,ax=plt.subplots(figsize=(8,4))
        for key,label in [("primal_residual","Primal residual"),("dual_residual","Dual residual"),
                          ("eps_primal","Primal threshold"),("eps_dual","Dual threshold")]:
            ax.semilogy([r["iteration"] for r in rows], np.maximum([r[key] for r in rows],1e-16),
                        label=label,linestyle="--" if key.startswith("eps") else "-")
        ax.set(xlabel="Iteration",ylabel="Residual norm")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output/"admm_residuals.png",dpi=160)
        plt.close(fig)
    return traces


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", choices=["quadratic", "ridge", "lasso", "logistic","box","simplex"], default="lasso")
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--condition", type=float, default=20)
    p.add_argument("--penalty", type=float, default=.1)
    p.add_argument("--output", default="results")
    a = p.parse_args()
    run(a.problem, a.iterations, a.seed, a.output, a.condition, a.penalty)
