"""OptiLab dashboard: a summary-first UI for the original OptiLab starter API.

Run: python -m streamlit run app_dashboard.py
The numerical engine in optilab.py is unchanged.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
import numpy as np
from optilab import quadratic, regression, solve

NAMES = {
    "gd": "Gradient Descent", "momentum": "Heavy-ball Momentum",
    "adam": "Adam", "newton": "Newton", "bfgs": "BFGS",
    "prox": "Proximal Gradient", "fista": "FISTA",
}
FORMULAS = {
    "quadratic": r"\min_{x\in\mathbb R^2}\;\tfrac12(x-\mathbf1)^\top A(x-\mathbf1)",
    "ridge": r"\min_w\;\tfrac1{2n}\|Xw-y\|_2^2+\tfrac\lambda2\|w\|_2^2",
    "lasso": r"\min_w\;\tfrac1{2n}\|Xw-y\|_2^2+\lambda\|w\|_1",
    "logistic": r"\min_w\;\tfrac1n\sum_i[\log(1+e^{x_i^\top w})-y_i x_i^\top w]+\tfrac\lambda2\|w\|_2^2",
}
DESCRIPTIONS = {
    "quadratic": "Smooth · strictly convex · unconstrained · known exact minimizer",
    "ridge": "Smooth · strongly convex for λ > 0 · L2 regularization",
    "lasso": "Convex · nonsmooth · L1 regularization · sparse coefficients",
    "logistic": "Smooth · strongly convex for λ > 0 · binary classification · L2 regularization",
}


@dataclass(frozen=True)
class Config:
    kind: str
    seed: int
    steps: int
    condition: int
    penalty: float
    tolerance: float
    methods: tuple[str, ...]


def scientific(x):
    return f"{float(x):.3e}" if np.isfinite(x) else "N/A"


def make_problem(cfg):
    if cfg.kind == "quadratic":
        return quadratic(cfg.condition, cfg.seed)
    return regression(cfg.kind, penalty=cfg.penalty, seed=cfg.seed)


def reference(problem, cfg):
    """An exact analytic reference for the starter quadratic and ridge only.

    Logistic and Lasso deliberately have no reported objective gap: a reliable
    independently validated reference would need an additional solve.
    """
    if cfg.kind == "quadratic":
        x = np.ones_like(problem.x0)
    elif cfg.kind == "ridge":
        x = problem.x0 - np.linalg.solve(problem.hessian(problem.x0), problem.grad(problem.x0))
    else:
        return None
    return {"x": x, "objective": problem.value(x)}


def analyze(traces, tolerance, max_steps, ref=None):
    rows = []
    for method, trace in traces.items():
        z = trace[-1]
        f, residual, x = float(z["objective"]), float(z["stationarity"]), np.asarray(z["x"])
        steps = int(z["iteration"])
        finite = bool(np.isfinite(f) and np.isfinite(residual) and np.all(np.isfinite(x)))
        converged = finite and residual <= tolerance
        status = ("Converged" if converged else "Numerical failure" if not finite
                  else "Iteration limit" if steps >= max_steps else "Stopped early")
        rows.append({"method": method, "objective": f, "residual": residual,
                     "iterations": steps, "seconds": float(z["seconds"]),
                     "x": x, "nonzero": int(np.count_nonzero(np.abs(x) > 1e-8)),
                     "gap": f - ref["objective"] if ref is not None and finite else None,
                     "finite": finite, "converged": converged, "status": status})
    valid = [r for r in rows if r["finite"]]
    converged = [r for r in valid if r["converged"]]
    # Deterministic policy: first enforce tolerance, then minimize iteration
    # count, using residual and objective as tie-breakers. Timing is noisy.
    selected = (min(converged, key=lambda r: (r["iterations"], r["residual"], r["objective"], r["method"]))
                if converged else min(valid, key=lambda r: (r["residual"], r["objective"], r["iterations"], r["method"]))
                if valid else None)
    lowest = min(valid, key=lambda r: (r["objective"], r["residual"])) if valid else None
    return rows, selected, lowest


def run_experiment(cfg):
    problem = make_problem(cfg)
    ref = reference(problem, cfg)
    traces, errors = {}, {}
    for method in cfg.methods:
        try:
            trace = solve(problem, method, iterations=cfg.steps, tolerance=cfg.tolerance)
            if not trace:
                raise ValueError("Empty optimization trace")
            traces[method] = trace
        except Exception as exc:
            errors[method] = f"{type(exc).__name__}: {exc}"
    rows, selected, lowest = analyze(traces, cfg.tolerance, cfg.steps, ref)
    return dict(cfg=cfg, problem=problem, reference=ref, traces=traces, rows=rows,
                selected=selected, lowest=lowest, errors=errors)


def csv_text(rows, fields):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def render_results(st, result):
    import matplotlib.pyplot as plt
    import pandas as pd

    cfg, rows = result["cfg"], result["rows"]
    best, lowest, ref = result["selected"], result["lowest"], result["reference"]
    st.caption(f"{cfg.kind.title()} · seed {cfg.seed} · iteration budget {cfg.steps} · tolerance {cfg.tolerance:.0e}")
    for method, error in result["errors"].items():
        st.error(f"{NAMES.get(method, method)}: {error}")
    st.header("01 · Solution summary")
    if best is None:
        st.error("No finite solution was returned. Try other optimizers or parameters.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Selected optimizer" if best["converged"] else "Best residual candidate", NAMES[best["method"]])
        b.metric("Objective value", scientific(best["objective"]))
        c.metric("Iterations", best["iterations"])
        d.metric("Runtime (single run)", f"{best['seconds']*1000:.2f} ms")
        if best["converged"]:
            st.success(f"Converged: stationarity residual {scientific(best['residual'])} ≤ {cfg.tolerance:.0e}.")
        else:
            st.warning(f"No selected optimizer met the tolerance. Showing the finite candidate with the smallest residual ({scientific(best['residual'])}); this is not a certified optimum.")
        st.markdown("**Computed solution vector**")
        x = best["x"]
        if len(x) <= 6:
            st.latex(r"\hat{x}=\left(" + r",\;".join(f"{v:.8g}" for v in x) + r"\right)^\top")
        else:
            st.write(f"{len(x)} coefficients; {best['nonzero']} nonzero (threshold 1e-8).")
            with st.expander("View all coefficients", expanded=False):
                st.dataframe(pd.DataFrame({"Coefficient": [f"w{i+1}" for i in range(len(x))], "Value": x}), hide_index=True, use_container_width=True)
        if ref is not None:
            st.caption(f"Analytic reference objective: {scientific(ref['objective'])} · solution distance: {scientific(np.linalg.norm(x-ref['x']))}. Signed gaps may be slightly negative from roundoff.")
        st.download_button("Download selected solution (CSV)", csv_text([{"index": i+1, "value": v} for i,v in enumerate(x)], ["index", "value"]), "solution.csv", "text/csv")

    st.header("02 · Problem formulation")
    st.latex(FORMULAS[cfg.kind])
    st.caption(DESCRIPTIONS[cfg.kind])
    if cfg.kind == "quadratic":
        st.write(f"Dimension: 2 · condition number: {cfg.condition} · initial point: (−2, −2) · exact minimizer: (1, 1).")
        A = result["problem"].hessian(result["problem"].x0)
        with st.expander("Show Hessian matrix A"):
            st.dataframe(pd.DataFrame(A), use_container_width=True)
    else:
        st.write(f"Synthetic data · n = 250 · p = {len(result['problem'].x0)} · λ = {cfg.penalty:g}.")
        if ref is None:
            st.caption("No independently verified reference optimum is computed for this problem; objective gaps are not reported.")

    st.header("03 · Optimizer comparison")
    if rows:
        display = [{"Optimizer": NAMES[r["method"]], "Status": r["status"],
                    "Objective": scientific(r["objective"]), "Objective gap": scientific(r["gap"]) if r["gap"] is not None else "—",
                    "Stationarity": scientific(r["residual"]), "Iterations": r["iterations"],
                    "Runtime (ms)": round(r["seconds"]*1000, 3), "Nonzero": r["nonzero"]} for r in rows]
        st.dataframe(pd.DataFrame(display), hide_index=True, use_container_width=True)
        st.download_button("Download comparison (CSV)", csv_text(rows, ["method", "status", "objective", "gap", "residual", "iterations", "seconds", "nonzero"]), "comparison.csv", "text/csv")

    st.header("04 · Automated interpretation")
    if best is not None:
        count = sum(r["converged"] for r in rows)
        if best["converged"]:
            st.write(f"**{NAMES[best['method']]}** is recommended by the current rule: among {count} optimizer(s) meeting the stationarity tolerance, it used the fewest iterations (ties resolved by residual, then objective).")
        else:
            st.write(f"**{NAMES[best['method']]}** produced the smallest finite stationarity residual, but none of the selected methods met the requested tolerance. Increase the budget or revisit the problem settings.")
        if lowest is not None and lowest["method"] != best["method"]:
            st.write(f"The lowest observed final objective came from {NAMES[lowest['method']]} ({scientific(lowest['objective'])}); this differs from the selection rule above.")
        if cfg.kind == "quadratic" and best["method"] == "newton" and best["converged"] and best["iterations"] == 1:
            st.write("For a strictly convex quadratic, a full Newton step with an invertible Hessian reaches the exact minimizer in exact arithmetic. This run is consistent with that property.")
        if cfg.kind == "lasso":
            st.write(f"The selected iterate retains {best['nonzero']} of {len(best['x'])} coefficients at the stated nonzero threshold. Sparsity does not by itself establish predictive performance.")
        st.caption("This rule compares iteration counts, not equal computational work. A single timing run cannot establish universal superiority; repeat trials for runtime claims.")
    else:
        st.write("No finite candidate is available for interpretation.")

    if result["traces"]:
        with st.expander("05 · Convergence analysis", expanded=False):
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
            for method, trace in result["traces"].items():
                it = [z["iteration"] for z in trace]
                axes[0].plot(it, [z["objective"] for z in trace], label=method)
                residual = np.array([z["stationarity"] for z in trace], float)
                axes[1].semilogy(it, np.maximum(residual, 1e-16), label=method)
            axes[1].axhline(cfg.tolerance, color="gray", linestyle="--", label="tolerance")
            for ax, label in zip(axes, ["Objective value", "Stationarity residual"]):
                ax.set(xlabel="Iteration", ylabel=label)
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
            st.pyplot(fig)
            plt.close(fig)
            trace_rows = [dict(method=m, **z) for m,t in result["traces"].items() for z in t]
            st.download_button("Download iteration trace (CSV)", csv_text(trace_rows, ["method", "iteration", "objective", "stationarity", "seconds"]), "trace.csv", "text/csv")
        if cfg.kind == "quadratic":
            with st.expander("06 · Optimization trajectories", expanded=False):
                fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
                grid = np.linspace(-3, 4, 100)
                X, Y = np.meshgrid(grid, grid)
                problem = result["problem"]
                Z = np.array([problem.value(np.array([x, y])) for x, y in zip(X.ravel(), Y.ravel())]).reshape(X.shape)
                ax.contour(X, Y, Z, levels=np.geomspace(.02, max(.03, Z.max()), 18), cmap="Greys")
                for method, trace in result["traces"].items():
                    path = np.asarray([z["x"] for z in trace])
                    ax.plot(path[:, 0], path[:, 1], marker=".", ms=2, label=method)
                ax.scatter([1], [1], marker="*", s=120, color="black", label="Exact minimizer")
                ax.set(xlabel="x₁", ylabel="x₂", title="Optimization trajectories")
                ax.legend(fontsize=8)
                st.pyplot(fig)
                plt.close(fig)


def main():
    import streamlit as st

    st.set_page_config(page_title="OptiLab | Optimization Workbench", layout="wide")
    st.title("OptiLab")
    st.caption("Numerical Optimization & Statistical Learning Workbench")
    st.sidebar.header("Problem settings")
    kind = st.sidebar.selectbox("Objective", list(FORMULAS), format_func=str.title)
    available = ("prox", "fista") if kind == "lasso" else ("gd", "momentum", "adam", "newton", "bfgs")
    with st.sidebar.form("experiment_settings"):
        seed = int(st.number_input("Random seed", min_value=0, max_value=9999, value=42))
        steps = st.slider("Maximum iterations", 10, 2000, 300, step=10)
        condition = st.slider("Condition number", 1, 100, 20, disabled=kind != "quadratic")
        penalty = st.slider("Regularization λ", .01, 1.0, .1, step=.01, disabled=kind == "quadratic")
        tolerance = float(st.selectbox("Stationarity tolerance", [1e-4,1e-5,1e-6,1e-7,1e-8], index=3, format_func=lambda v:f"{v:.0e}"))
        selected = st.multiselect("Optimizers", available, default=available, format_func=lambda m: NAMES[m], key=f"methods_{kind}")
        submitted = st.form_submit_button("Run optimization", type="primary", use_container_width=True)
    st.sidebar.caption("Change settings, then click Run optimization. Results remain unchanged until the next run.")
    cfg = Config(kind, seed, steps, condition, penalty, tolerance, tuple(selected))
    if submitted or "optilab_result" not in st.session_state:
        if not selected:
            st.warning("Select at least one optimizer and run again.")
        else:
            try:
                with st.spinner("Running numerical optimization…"):
                    st.session_state["optilab_result"] = run_experiment(cfg)
            except Exception as exc:
                st.error(f"Could not run this experiment: {type(exc).__name__}: {exc}")
    if "optilab_result" in st.session_state:
        result = st.session_state["optilab_result"]
        if result["cfg"] != cfg:
            st.info("Showing the last completed experiment. Click Run optimization to apply the new settings.")
        render_results(st, result)
    else:
        st.info("Configure a problem and click Run optimization.")


if __name__ == "__main__":
    main()
