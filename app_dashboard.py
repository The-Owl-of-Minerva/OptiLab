"""Summary-first interactive numerical optimization workbench."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, asdict
import json
import numpy as np
from optilab import quadratic, regression, solve

from optilab import CATALOG, available_methods, constrained_quadratic
from optilab.reference import reference_solution

NAMES = {key: value["name"] for key, value in CATALOG.items()}
FORMULAS = {
    "box": r"\min_{0\le x\le1}\;\tfrac12x^\top Hx+q^\top x",
    "simplex": r"\min_{x\ge0,\;\mathbf1^\top x=1}\;\tfrac12x^\top Hx+q^\top x",
    "quadratic": r"\min_{x\in\mathbb R^d}\;\tfrac12(x-\mathbf1)^\top A(x-\mathbf1)",
    "ridge": r"\min_w\;\tfrac1{2n}\|Xw-y\|_2^2+\tfrac\lambda2\|w\|_2^2",
    "lasso": r"\min_w\;\tfrac1{2n}\|Xw-y\|_2^2+\lambda\|w\|_1",
    "logistic": r"\min_w\;\tfrac1n\sum_i[\log(1+e^{x_i^\top w})-y_i x_i^\top w]+\tfrac\lambda2\|w\|_2^2",
}
DESCRIPTIONS = {
    "box": "Convex quadratic · box constraints · projection and splitting",
    "simplex": "Convex quadratic · nonnegative weights summing to one",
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
    dimension: int = 0
    samples: int = 250
    rho: float = 1.0
    learning_rate: float | None = None


def scientific(x):
    return f"{float(x):.3e}" if np.isfinite(x) else "N/A"


def make_problem(cfg):
    if cfg.kind == "quadratic":
        return quadratic(cfg.condition, cfg.seed, dimension=cfg.dimension or 2)
    if cfg.kind in ("box", "simplex"):
        return constrained_quadratic(cfg.kind, cfg.condition, cfg.seed, dimension=cfg.dimension or 8)
    return regression(cfg.kind, n=cfg.samples, p=cfg.dimension or 20, penalty=cfg.penalty, seed=cfg.seed)


def reference(problem, cfg):
    """Use an analytic solution or independently checked numerical reference."""
    if cfg.kind == "quadratic":
        x = np.ones_like(problem.x0); label = "Analytic minimizer"
    elif cfg.kind == "ridge":
        x = problem.x0 - np.linalg.solve(problem.hessian(problem.x0), problem.grad(problem.x0)); label = "Analytic linear solve"
    else:
        x, label, _ = reference_solution(problem)
    f = problem.value(x); stat = problem.stationarity(x)
    feasibility = problem.feasibility(x) if hasattr(problem, "feasibility") else 0.
    # Numerical references are approximate, not certified lower bounds.
    if not np.isfinite([f, stat, feasibility]).all() or stat > 1e-4 or feasibility > 1e-7:
        return None
    return {"x": x, "objective": f, "label": label, "residual": stat, "feasibility": feasibility}


def analyze(traces, tolerance, max_steps, ref=None):
    rows = []
    for method, trace in traces.items():
        z = trace[-1]
        f, residual, x = float(z["objective"]), float(z["stationarity"]), np.asarray(z["x"])
        steps = int(z["iteration"])
        finite = bool(np.isfinite(f) and np.isfinite(residual) and np.all(np.isfinite(x)))
        feasibility = z.get("feasibility")
        converged = finite and residual <= tolerance and (feasibility is None or feasibility <= tolerance)
        status = ("Converged" if converged else "Numerical failure" if not finite
                  else "Iteration limit" if steps >= max_steps else "Stopped early")
        rows.append({"method": method, "objective": f, "residual": residual,
                     "iterations": steps, "seconds": float(z["seconds"]),
                     "x": x, "nonzero": int(np.count_nonzero(np.abs(x) > 1e-8)),
                     "gap": f - ref["objective"] if ref is not None and finite else None,
                     "finite": finite, "converged": converged, "status": status,
                     "feasibility": feasibility, "primal_residual": z.get("primal_residual"),
                     "dual_residual": z.get("dual_residual"), "eps_primal": z.get("eps_primal"), "eps_dual": z.get("eps_dual"),
                     "objective_evals": z.get("objective_evals"), "gradient_evals": z.get("gradient_evals"),
                     "hessian_evals": z.get("hessian_evals"), "solver_message": z.get("solver_message", ""),
                     "initial_objective": float(trace[0]["objective"]),
                     "objective_reduction": float(trace[0]["objective"])-f})
    valid = [r for r in rows if r["finite"] and (r["feasibility"] is None or r["feasibility"] <= tolerance)]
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
    try:
        ref = reference(problem, cfg)
    except Exception:
        ref = None
    traces, errors = {}, {}
    for method in cfg.methods:
        try:
            trace = solve(problem, method, iterations=cfg.steps, tolerance=cfg.tolerance,
                          learning_rate=cfg.learning_rate, rho=cfg.rho, relative_tolerance=min(1e-6, cfg.tolerance*.1))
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
    st.download_button("Download experiment settings (JSON)", json.dumps(asdict(cfg),indent=2), "experiment.json", "application/json")
    st.header("01 · Solution summary")
    if best is None:
        st.error("No finite feasible solution was returned. Try other optimizers or parameters.")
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
            st.caption(f"Reference ({ref['label']}; residual {scientific(ref['residual'])}) objective: {scientific(ref['objective'])} · solution distance: {scientific(np.linalg.norm(x-ref['x']))}. Signed gaps may be negative from roundoff or reference approximation.")
        st.download_button("Download selected solution (CSV)", csv_text([{"index": i+1, "value": v} for i,v in enumerate(x)], ["index", "value"]), "solution.csv", "text/csv")

    if rows:
        finite = [r for r in rows if r["finite"]]
        qualified = [r for r in finite if r["converged"]]
        a,b,c,d = st.columns(4)
        a.metric("Methods meeting tolerance", f"{len(qualified)}/{len(cfg.methods)}")
        b.metric("Lowest objective", scientific(lowest["objective"]) if lowest else "N/A")
        c.metric("Smallest residual", scientific(min(r["residual"] for r in finite)) if finite else "N/A")
        fastest = min(qualified, key=lambda r:r["seconds"]) if qualified else None
        d.metric("Fastest converged (single run)", NAMES[fastest["method"]] if fastest else "N/A")
        if best:
            st.write(f"**Objective decrease:** {scientific(best['objective_reduction'])} · **Stationarity:** {scientific(best['residual'])} · **Nonzero coefficients:** {best['nonzero']}/{len(best['x'])}")
            if best['feasibility'] is not None:
                st.write(f"**Feasibility residual:** {scientific(best['feasibility'])}")
    st.header("02 · Problem formulation")
    st.latex(FORMULAS[cfg.kind])
    st.caption(DESCRIPTIONS[cfg.kind])
    if cfg.kind == "quadratic":
        st.write(f"Dimension: {len(result['problem'].x0)} · condition number: {cfg.condition} · initial point: all −2 · exact minimizer: all ones.")
        A = result["problem"].hessian(result["problem"].x0)
        with st.expander("Show Hessian matrix A"):
            st.dataframe(pd.DataFrame(A), use_container_width=True)
    elif cfg.kind in ("box", "simplex"):
        st.write(f"Dimension: {len(result['problem'].x0)} · Hessian condition number: {cfg.condition} · ADMM ρ = {cfg.rho:g}.")
        with st.expander("Show QP matrix and linear term"):
            st.dataframe(pd.DataFrame(result["problem"].H))
            st.dataframe(pd.DataFrame({"q":result["problem"].q}))
    else:
        st.write(f"Synthetic data · n = {cfg.samples} · p = {len(result['problem'].x0)} · λ = {cfg.penalty:g}.")
        if ref is None:
            st.caption("No numerical reference passed the residual checks; objective gaps are not reported.")

    st.header("03 · Optimizer comparison")
    if rows:
        display = [{"Optimizer": NAMES[r["method"]], "Family": CATALOG[r["method"]]["family"], "Backend": CATALOG[r["method"]]["backend"], "Status": r["status"],
                    "Objective": r["objective"], "Objective gap": r["gap"],
                    "Stationarity": r["residual"], "Iterations": r["iterations"],
                    "Runtime (ms)": round(r["seconds"]*1000, 3), "Nonzero": r["nonzero"], "Feasibility":r["feasibility"], "Objective evaluations":r["objective_evals"], "Gradient evaluations":r["gradient_evals"], "Hessian evaluations":r["hessian_evals"], "ADMM primal":r["primal_residual"], "ADMM dual":r["dual_residual"]} for r in rows]
        table=pd.DataFrame(display)
        order=st.selectbox("Sort comparison by", ["Stationarity", "Objective", "Iterations", "Runtime (ms)"])
        st.dataframe(table.sort_values(order), hide_index=True, use_container_width=True)
        st.caption("Evaluation counters exclude diagnostic evaluations and are available for the additional methods only. Missing values are not zero.")
        with st.expander("Individual solver report"):
            choice=st.selectbox("Inspect optimizer", [r["method"] for r in rows], format_func=lambda m:NAMES[m])
            item=next(r for r in rows if r["method"]==choice)
            st.write(f"**{item['status']}** · {item['iterations']} recorded steps · residual {scientific(item['residual'])}")
            if item['solver_message']: st.write(item['solver_message'])
            if item['primal_residual'] is not None:
                st.write(f"ADMM primal residual {scientific(item['primal_residual'])} (threshold {scientific(item['eps_primal'])}); dual residual {scientific(item['dual_residual'])} (threshold {scientific(item['eps_dual'])}).")
            st.dataframe(pd.DataFrame({"Index": np.arange(1,len(item['x'])+1), "Coefficient":item['x']}), hide_index=True)
            st.download_button("Download this solver's coefficients",csv_text([{"index":i+1,"value":v} for i,v in enumerate(item['x'])],["index","value"]), "solver_solution.csv", "text/csv")
        st.download_button("Download comparison (CSV)", csv_text(rows, ["method", "status", "objective", "gap", "residual", "iterations", "seconds", "nonzero", "feasibility", "primal_residual", "dual_residual", "eps_primal", "eps_dual", "objective_evals", "gradient_evals", "hessian_evals", "initial_objective", "objective_reduction", "solver_message"]), "comparison.csv", "text/csv")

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
        st.caption("This rule compares recorded iterations (including sweeps and library callbacks), not equal computational work. A single timing run cannot establish universal superiority; repeat trials for runtime claims. ADMM splitting criteria may stop before the common stationarity tolerance is met.")
    else:
        st.write("No finite candidate is available for interpretation.")

    if result["traces"]:
        methods_to_plot=st.multiselect("Algorithms to visualize", list(result["traces"]), default=list(result["traces"])[:8], format_func=lambda m:NAMES[m], key="plot_"+cfg.kind+"_"+"_".join(result["traces"]))
        plot_traces={m:t for m,t in result["traces"].items() if m in methods_to_plot}
        with st.expander("05 · Convergence analysis", expanded=False):
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
            for method, trace in plot_traces.items():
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
            st.download_button("Download iteration trace (CSV)", csv_text(trace_rows, ["method", "iteration", "objective", "stationarity", "seconds", "feasibility", "primal_residual", "dual_residual", "eps_primal", "eps_dual", "objective_evals", "gradient_evals", "hessian_evals"]), "trace.csv", "text/csv")
        with st.expander("06 · Runtime and accuracy comparison"):
            valid=[r for r in rows if r["finite"]]
            fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained")
            for r in valid:
                ax.scatter(max(r["seconds"]*1000,1e-9),max(r["residual"],1e-16),marker="o" if r["converged"] else "x")
                if r["method"] in methods_to_plot: ax.annotate(r["method"],(max(r["seconds"]*1000,1e-9),max(r["residual"],1e-16)),fontsize=8)
            ax.set(xscale="log",yscale="log",xlabel="Elapsed time (ms, single run)",ylabel="Final stationarity")
            ax.axhline(cfg.tolerance,color="gray",linestyle="--"); ax.grid(alpha=.2)
            st.pyplot(fig); plt.close(fig)
        if "admm" in result["traces"]:
            with st.expander("07 · ADMM splitting diagnostics"):
                trace=[r for r in result["traces"]["admm"] if r.get("primal_residual") is not None]
                fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
                for field in ("primal_residual","dual_residual","eps_primal","eps_dual"):
                    ax.semilogy([r["iteration"] for r in trace],np.maximum([r[field] for r in trace],1e-16),label=field)
                ax.set(xlabel="Iteration",ylabel="Residual / threshold"); ax.legend(); ax.grid(alpha=.2)
                st.pyplot(fig); plt.close(fig)
        if cfg.kind == "quadratic" and len(result["problem"].x0)==2:
            with st.expander("08 · Optimization trajectories", expanded=False):
                fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
                grid = np.linspace(-3, 4, 100)
                X, Y = np.meshgrid(grid, grid)
                problem = result["problem"]
                Z = np.array([problem.value(np.array([x, y])) for x, y in zip(X.ravel(), Y.ravel())]).reshape(X.shape)
                ax.contour(X, Y, Z, levels=np.geomspace(.02, max(.03, Z.max()), 18), cmap="Greys")
                for method, trace in plot_traces.items():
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
    st.caption("Numerical Optimization & Statistical Learning Workbench · 42 optimizer entries · six objective families")
    st.sidebar.header("Problem settings")
    kind = st.sidebar.selectbox("Objective", ["quadratic","ridge","lasso","logistic","box","simplex"], format_func=lambda k: {"box":"Box-constrained QP","simplex":"Simplex-constrained QP"}.get(k,k.title()))
    available = available_methods(kind)
    st.sidebar.caption(f"{len(CATALOG)} optimizer entries across six objectives; {len(available)} compatible with this objective.")
    families=sorted({CATALOG[m]["family"] for m in available})
    family=st.sidebar.multiselect("Filter method families",families,default=families,key=f"family_{kind}")
    filtered=tuple(m for m in available if CATALOG[m]["family"] in family)
    preset=st.sidebar.selectbox("Method selection preset",["Representative methods","All compatible methods"],key=f"preset_{kind}")
    default=filtered if preset=="All compatible methods" else tuple(m for m in filtered if m in ("gd","momentum","adam","newton","bfgs","linear_cg","lbfgs","prox","fista","coordinate","admm","pgd","apgd","slsqp"))
    if not default: default=filtered[:3]
    with st.sidebar.expander("Browse optimizer catalog"):
        st.dataframe([{"Method":v["name"],"Family":v["family"],"Backend":v["backend"]} for v in CATALOG.values()],hide_index=True)
    with st.sidebar.form("experiment_settings"):
        seed = int(st.number_input("Random seed", min_value=0, max_value=9999, value=42))
        steps = st.slider("Maximum iterations", 10, 2000, 300, step=10)
        condition = st.slider("Condition number", 1, 1000, 20, disabled=kind not in ("quadratic","box","simplex"))
        dimension = st.number_input("Dimension / features", min_value=2,max_value=100,value=2 if kind=="quadratic" else 8 if kind in ("box","simplex") else 20,key=f"dim_{kind}")
        samples = st.number_input("Synthetic samples", min_value=30,max_value=1000,value=250,disabled=kind in ("quadratic","box","simplex"))
        rho=st.select_slider("ADMM penalty ρ", options=[.1,.5,1.,2.,5.,10.,20.],value=1.,disabled=kind not in ("lasso","box","simplex"))
        penalty = st.slider("Regularization λ", .01, 1.0, .1, step=.01, disabled=kind in ("quadratic","box","simplex"))
        tolerance = float(st.selectbox("Stationarity tolerance", [1e-4,1e-5,1e-6,1e-7,1e-8], index=3, format_func=lambda v:f"{v:.0e}"))
        selected = st.multiselect("Optimizers", filtered, default=default, format_func=lambda m: NAMES[m], key=f"methods_{kind}_{preset}_{'_'.join(family)}")
        submitted = st.form_submit_button("Run optimization", type="primary", use_container_width=True)
    st.sidebar.caption("Change settings, then click Run optimization. Results remain unchanged until the next run.")
    cfg = Config(kind, seed, steps, condition, penalty, tolerance, tuple(selected), int(dimension), int(samples), rho)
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
