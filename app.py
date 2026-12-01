import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from optilab import quadratic, regression, solve, constrained_quadratic
from optilab.reference import reference_solution

st.set_page_config(page_title="OptiLab", layout="wide")
st.title("OptiLab | Numerical optimization")
st.caption("Compare numerical methods on convex objectives with reproducible experiments.")
kind = st.sidebar.selectbox("Objective", ["quadratic", "lasso", "ridge", "logistic", "box", "simplex"])
seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
steps = st.sidebar.slider("Maximum iterations", 10, 1000, 300)
condition = st.sidebar.slider("Condition number", 1, 100, 20)
penalty = st.sidebar.slider("Regularization", .01, 1., .1)
rho = st.sidebar.number_input("ADMM penalty rho",min_value=.01,max_value=100.,value=1.)
if kind in {"box","simplex"}:
    p=constrained_quadratic(kind,condition,seed,dimension=2)
    methods=["pgd","admm"]
elif kind=="quadratic":
    p=quadratic(condition,seed)
    methods=["gd","momentum","adam","newton","bfgs"]
else:
    p=regression(kind,penalty=penalty,seed=seed)
    methods=["prox","fista","admm"] if p.l1 else ["gd","momentum","adam","newton","bfgs"]
selected = st.sidebar.multiselect("Optimizers", methods, default=methods)
if not selected:
    st.info("Select at least one optimizer.")
    st.stop()
traces = {m: solve(p, m, steps,rho=rho) for m in selected}
ref,ref_label,ref_status=reference_solution(p)
ref_value=p.value(ref)
ref_valid=bool(np.isfinite(ref_value) and p.stationarity(ref)<=1e-4 and
               (p.feasibility(ref)<=1e-7 if kind in {"box","simplex"} else True))
st.caption(f"Reference: {ref_label} • objective {ref_value:.8g} • residual check {'passed' if ref_valid else 'failed'}")
st.subheader("Final iterate diagnostics")
st.dataframe([{"Optimizer":m, "Objective":r[-1]["objective"],
               "Objective gap":r[-1]["objective"]-ref_value if ref_valid else None,
               "Stationarity":r[-1]["stationarity"], "Iterations":len(r)-1,
               "Feasibility":r[-1].get("feasibility"),
               "ADMM primal":r[-1].get("primal_residual"),"ADMM dual":r[-1].get("dual_residual"),
               "Seconds":r[-1]["seconds"], "Nonzero":int(np.count_nonzero(np.abs(r[-1]["x"])>1e-8))}
              for m,r in traces.items()], hide_index=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for m, r in traces.items():
    axes[0].plot([z["iteration"] for z in r], [z["objective"] for z in r], label=m)
    axes[1].semilogy([z["iteration"] for z in r], np.maximum([z["stationarity"] for z in r], 1e-15), label=m)
for ax, label in zip(axes, ["Objective", "Stationarity residual"]):
    ax.set(xlabel="Iteration", ylabel=label)
    ax.legend()
st.pyplot(fig)
plt.close(fig)
if "admm" in traces:
    st.subheader("ADMM residuals and stopping thresholds")
    fig,ax=plt.subplots(figsize=(9,4))
    for key in ["primal_residual","dual_residual","eps_primal","eps_dual"]:
        r=traces["admm"][1:]
        ax.semilogy([z["iteration"] for z in r],np.maximum([z[key] for z in r],1e-16),label=key)
    ax.set(xlabel="Iteration",ylabel="Residual norm")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
if kind in {"quadratic","box","simplex"}:
    fig, ax = plt.subplots(figsize=(6,5))
    grid = np.linspace(-3, 4, 100)
    X,Y = np.meshgrid(grid, grid)
    Z = np.array([p.value(np.array([x,y])) for x,y in zip(X.ravel(), Y.ravel())]).reshape(X.shape)
    ax.contour(X,Y,Z,levels=22)
    if kind=="box":
        ax.fill([0,1,1,0],[0,0,1,1],alpha=.12,color="green",label="Feasible set")
    elif kind=="simplex":
        ax.plot([0,1],[1,0],color="green",lw=4,alpha=.5,label="Feasible set")
    for m,r in traces.items():
        path = np.array([z["x"] for z in r])
        ax.plot(path[:,0],path[:,1],marker=".",ms=2,label=m)
    ax.legend()
    ax.set(xlabel="x1",ylabel="x2", title="Optimization trajectories")
    st.pyplot(fig)
    plt.close(fig)
st.caption("Timings are illustrative; repeated trials are needed for performance claims.")
