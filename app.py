import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from optilab import quadratic, regression, solve

st.set_page_config(page_title="OptiLab", layout="wide")
st.title("OptiLab | Numerical optimization")
st.caption("Compare numerical methods on convex objectives with reproducible experiments.")
kind = st.sidebar.selectbox("Objective", ["quadratic", "lasso", "ridge", "logistic"])
seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
steps = st.sidebar.slider("Maximum iterations", 10, 1000, 300)
condition = st.sidebar.slider("Condition number", 1, 100, 20)
penalty = st.sidebar.slider("Regularization", .01, 1., .1)
p = quadratic(condition, seed) if kind == "quadratic" else regression(kind, penalty=penalty, seed=seed)
methods = ["prox", "fista"] if p.l1 else ["gd", "momentum", "adam", "newton", "bfgs"]
selected = st.sidebar.multiselect("Optimizers", methods, default=methods)
if not selected:
    st.info("Select at least one optimizer.")
    st.stop()
traces = {m: solve(p, m, steps) for m in selected}
st.subheader("Final iterate diagnostics")
st.dataframe([{"Optimizer":m, "Objective":r[-1]["objective"],
               "Stationarity":r[-1]["stationarity"], "Iterations":len(r)-1,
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
if kind == "quadratic":
    fig, ax = plt.subplots(figsize=(6,5))
    grid = np.linspace(-3, 4, 100)
    X,Y = np.meshgrid(grid, grid)
    Z = np.array([p.value(np.array([x,y])) for x,y in zip(X.ravel(), Y.ravel())]).reshape(X.shape)
    ax.contour(X,Y,Z,levels=np.geomspace(.02,max(.03,Z.max()),18))
    for m,r in traces.items():
        path = np.array([z["x"] for z in r])
        ax.plot(path[:,0],path[:,1],marker=".",ms=2,label=m)
    ax.legend()
    ax.set(xlabel="x1",ylabel="x2", title="Optimization trajectories")
    st.pyplot(fig)
    plt.close(fig)
st.caption("Timings are illustrative; repeated trials are needed for performance claims.")
