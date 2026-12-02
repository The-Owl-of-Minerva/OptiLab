# OptiLab

**An Interactive Numerical Optimization and Statistical Learning Workbench**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Optimizers](https://img.shields.io/badge/Optimizer%20catalog-42-445566)
![Objectives](https://img.shields.io/badge/Objective%20families-6-445566)
![Version](https://img.shields.io/badge/Version-0.3.0-445566)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://optilab-owlofminvervva.streamlit.app/)

---

## Live Demo

**[Launch OptiLab on Streamlit Cloud](https://optilab-owlofminvervva.streamlit.app/)**

Explore numerical optimization algorithms, configure mathematical problems, compare convergence performance, and visualize experimental results directly in your browser. No local installation is required.

## Overview

OptiLab is a Python-based scientific computing framework for implementing, evaluating, and visualizing numerical optimization algorithms. It connects mathematical optimization with statistical learning through controlled numerical experiments, interactive problem configuration, and reproducible convergence analysis.

Rather than treating optimization as a black-box function call, OptiLab exposes the relationship between objective geometry, curvature, conditioning, regularization, constraints, and algorithmic behavior. Its interactive workbench makes it possible to examine both the final numerical solution and the path taken by competing algorithms. A unified experiment interface brings together first-order, adaptive, second-order, quasi-Newton, Krylov, coordinate, proximal, splitting, derivative-free, and constrained methods.

The current release includes **42 selectable optimizer entries (31 native implementations or variants and 11 SciPy-backed methods)**, six families of convex objectives, a summary-first Streamlit dashboard, synthetic and public-data benchmarks, reference-solution checks, and automated numerical tests. Its intended scope is small and medium-sized research and educational experiments, not a replacement for industrial-scale mathematical programming solvers.

---

## Contents

- [Core features](#1-core-features)
- [Optimization algorithm catalog](#2-optimization-algorithm-catalog)
- [Mathematical problem library](#3-mathematical-problem-library)
- [Interactive workbench](#4-interactive-workbench)
- [Numerical diagnostics and selection policy](#5-numerical-diagnostics-and-selection-policy)
- [Installation and quick start](#6-installation-and-quick-start)
- [Reproducible experiments](#7-reproducible-experiments)
- [Public-data evaluation](#8-public-data-evaluation)
- [Python API](#9-python-api)
- [Project structure](#10-project-structure)
- [Testing and continuous integration](#11-testing-and-continuous-integration)
- [Development roadmap](#12-development-roadmap)
- [Technology stack](#13-technology-stack)

## 1. Core Features

| Capability | Description |
| --- | --- |
| Broad optimizer catalog | 42 methods and variants with compatibility filtering by problem type |
| Native algorithms | Explicit numerical update equations for gradient, adaptive, coordinate, proximal and splitting methods |
| External solver adapters | SciPy methods integrated with the same objective and iteration diagnostics |
| Objective library | Quadratic, Ridge, Lasso, logistic regression, box QP and simplex QP |
| Configurable experiments | Seed, dimension, sample count, conditioning, regularization, ADMM penalty, iteration budget and tolerance |
| Summary-first interface | Solution vector, numerical objective, convergence status, candidate recommendation and runtime |
| Reference validation | Analytic references for quadratic and Ridge; residual-checked numerical references for other objectives |
| Detailed comparison | Stationarity, objective gap, feasibility, iteration count, sparsity and available evaluation counters |
| Visual analytics | Convergence histories, runtime–accuracy comparison, two-dimensional paths and ADMM residual plots |
| Reproducible exports | CSV solutions and diagnostics, JSON experiment settings, PNG figures |
| Statistical evaluation | Public-data experiments with train/test isolation, held-out metrics and repeated timing |
| Software verification | Unit tests, compatibility tests, CLI benchmark checks and GitHub Actions configuration |

## 2. Optimization Algorithm Catalog

The catalog distinguishes methods implemented in the package from adapters to SciPy. Each entry has a stable identifier for command-line experiments and Python calls. Availability is determined by the selected mathematical objective. The full catalog is not intended to be applied indiscriminately to every problem.

**Problem abbreviations:** Q = unconstrained quadratic, R = Ridge, L = Lasso, G = logistic regression, B = box QP, S = simplex QP.

### First-order

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| Gradient Descent | `gd` | Native | Q, R, G |
| Heavy-ball Momentum | `momentum` | Native | Q, R, G |
| Nesterov Momentum | `nesterov` | Native | Q, R, G |
| Accelerated Gradient (FISTA schedule) | `agd` | Native | Q, R, G |
| Steepest Descent (Armijo) | `armijo` | Native | Q, R, G |
| Barzilai–Borwein | `bb` | Native | Q, R, G |
| Exact-line-search Gradient | `exact_gd` | Native | Q, R |
| Jacobi-preconditioned Gradient | `jacobi` | Native | Q, R, G |

### Adaptive

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| Adam | `adam` | Native | Q, R, G |
| AdaGrad | `adagrad` | Native | Q, R, G |
| RMSProp | `rmsprop` | Native | Q, R, G |
| AdaDelta | `adadelta` | Native | Q, R, G |
| Adamax | `adamax` | Native | Q, R, G |
| AMSGrad | `amsgrad` | Native | Q, R, G |
| NAdam (constant momentum) | `nadam` | Native | Q, R, G |
| RPROP- | `rprop` | Native | Q, R, G |
| Lion (no weight decay) | `lion` | Native | Q, R, G |

### Second-order

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| Damped Newton | `newton` | Native | Q, R, G |
| Newton-CG | `newton_cg` | SciPy | Q, R, G |

### Quasi-Newton

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| BFGS | `bfgs` | Native | Q, R, G |
| L-BFGS-B | `lbfgs` | SciPy | Q, R, G, B |

### Proximal

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| Proximal Gradient | `prox` | Native | L |
| FISTA | `fista` | Native | L |
| Restarted FISTA | `restart_fista` | Native | L |
| Backtracking Proximal Gradient | `prox_backtrack` | Native | L |

### Constrained

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| Projected Gradient | `pgd` | Native | B, S |
| Accelerated Projected Gradient | `apgd` | Native | B, S |
| Frank–Wolfe (exact step) | `frank_wolfe` | Native | B, S |
| Spectral Projected Gradient | `spectral_pgd` | Native | B, S |
| SLSQP | `slsqp` | SciPy | B, S |
| Truncated Newton (TNC) | `tnc` | SciPy | B |

### Splitting

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| ADMM | `admm` | Native | L, B, S |

### Krylov

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| Linear Conjugate Gradient | `linear_cg` | Native | Q, R |
| Nonlinear Conjugate Gradient | `nonlinear_cg` | SciPy | Q, R, G |

### Coordinate

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| Cyclic Coordinate Descent | `coordinate` | Native | Q, R, L, B |
| Greedy Coordinate Descent | `greedy_coordinate` | Native | Q, R, L, B |

### Trust-region

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| Trust-region Newton-CG | `trust_ncg` | SciPy | Q, R, G |
| Exact Trust-region | `trust_exact` | SciPy | Q, R, G |
| Krylov Trust-region | `trust_krylov` | SciPy | Q, R, G |
| Dogleg Trust-region | `dogleg` | SciPy | Q, R, G |

### Derivative-free

| Algorithm | Identifier | Backend | Objectives |
| --- | --- | --- | --- |
| Nelder–Mead | `nelder_mead` | SciPy | Q, R, G |
| Powell Direction Set | `powell` | SciPy | Q, R, G |

### Algorithmic design

The first-order methods expose several distinct step-selection mechanisms. Fixed-step gradient descent uses a Lipschitz-based step, heavy-ball momentum carries a velocity term, and accelerated methods extrapolate from previous iterates. Armijo descent reduces the step until a sufficient-decrease condition is met; spectral methods use displacement and gradient differences to estimate curvature. Exact-line-search descent and linear conjugate gradient exploit constant quadratic curvature.

Adaptive methods maintain first moments, second moments, coordinate-wise accumulators, or sign-based states. They operate on **full deterministic gradients** in this workbench, rather than stochastic mini-batches. NAdam uses a constant-momentum variant; Lion is used without weight decay; the AMSGrad entry uses a bias-corrected second-moment variant. AdaDelta uses its internal update scale. Default learning rates are illustrative and are not individually tuned for every objective.

Second-order and quasi-Newton approaches exploit curvature through analytic Hessians, inverse-Hessian approximations, or Krylov subproblems. The SciPy interfaces provide additional trust-region, derivative-free and constrained baselines, while recording their outer iteration callbacks. Dogleg and the second-order methods are used only on the supported smooth convex objectives.

For L1 objectives, soft-thresholding implements the proximal map. FISTA uses Nesterov-style acceleration, while restarted FISTA resets its acceleration under a gradient-restart condition. Coordinate descent applies exact one-dimensional updates for quadratic smooth terms; cyclic and greedy coordinate selection are separate entries. For constrained QPs, projection-based methods maintain the feasible set, Frank–Wolfe uses a linear minimization oracle with a quadratic exact step, and ADMM splits a quadratic minimization from the nonsmooth penalty or constraint projection.

## 3. Mathematical Problem Library

### 3.1 Smooth unconstrained quadratic

$$
\min_{x}\; \frac{1}{2}(x-x^{\ast})^{\top} A (x-x^{\ast}),
\qquad A \succ 0
$$

The Hessian is constructed using a seeded random orthogonal basis and geometrically spaced positive eigenvalues. The dimension and condition number are configurable. The known minimizer is the all-ones vector; initialization is the all-minus-two vector. This problem isolates numerical behavior associated with curvature and ill-conditioning.

### 3.2 Ridge regression

$$\min_w \; \frac1{2n}\lVert Xw-y\rVert_2^2+\frac\lambda2\lVert w\rVert_2^2$$

Ridge regression is a smooth convex statistical learning objective. For positive regularization the Hessian is positive definite, with a unique minimizer obtained through a linear system. The workbench supports comparison against the analytic solution.

### 3.3 Lasso regression

$$\min_w \; \frac1{2n}\lVert Xw-y\rVert_2^2+\lambda\lVert w\rVert_1$$

Lasso provides a nonsmooth objective with sparse solutions. The supported methods use soft-thresholding, coordinate minimization, or ADMM splitting. Varying the regularization parameter provides a controlled way to study sparsity, stationarity and convergence speed.

### 3.4 L2-regularized logistic regression

$$\min_w \; \frac1n\sum_{i=1}^n[\log(1+e^{x_i^\top w})-y_i x_i^\top w]+\frac\lambda2\lVert w\rVert_2^2$$

The binary classification objective uses numerically stable log-sum-exp calculations and analytic gradients and Hessians. The synthetic labels are generated from a seeded logistic model. This objective extends the comparison beyond constant-Hessian quadratic losses.

### 3.5 Box-constrained quadratic programming

$$\min_{0\leq x\leq1}\;\frac12x^\top Hx+q^\top x$$

Box constraints introduce active boundaries into the optimization process. The solver library includes coordinate methods, projection-based methods, Frank–Wolfe, ADMM and compatible external solvers. The feasibility residual measures distance to the box projection.

### 3.6 Simplex-constrained quadratic programming

$$\min_{x\geq0,\;\mathbf1^\top x=1}\;\frac12x^\top Hx+q^\top x$$

The simplex represents nonnegative allocation weights summing to one. It provides a generic test environment for constrained resource allocation and portfolio-style mathematical formulations. The objective is synthetic; it is not a financial trading or portfolio forecasting system.

| Objective | Compatible entries | Main research use |
| --- | ---: | --- |
| Quadratic | 31 | Curvature and conditioning |
| Ridge | 31 | Smooth regularized estimation |
| Logistic | 27 | Nonquadratic classification loss |
| Lasso | 7 | Nonsmooth learning and sparsity |
| Box QP | 10 | Active constraints and feasibility |
| Simplex QP | 6 | Constrained allocation and projection |

## 4. Interactive Workbench

The Streamlit interface follows a **summary-first** workflow. Users specify a problem, select compatible algorithms, set an accuracy target, and run an experiment. The previous result remains available until another experiment is submitted.

### Experiment configuration

- Objective type and reproducible random seed.
- Matrix condition number, optimization dimension, feature count and synthetic sample size, where applicable.
- Regularization strength for statistical learning objectives and ADMM penalty for splitting methods.
- Maximum recorded iterations and common stationarity tolerance.
- Algorithm family filters, a representative-method preset, an all-compatible-method preset and individual algorithm selection.

### Result modules

| Module | Output |
| --- | --- |
| **Solution summary** | Recommended candidate, objective value, computed parameters, iterations, elapsed time, convergence status |
| **Experiment overview** | Number of methods meeting tolerance, lowest feasible final objective, smallest observed residual, fastest converged method in the current run |
| **Problem formulation** | Mathematical objective, configuration, available Hessian or QP matrices and reference information |
| **Optimizer comparison** | Sortable results with method families, backend, objective gap, stationarity, feasibility, sparsity, runtime and evaluation counts when available |
| **Individual solver report** | Method-specific coefficients, termination message where available and ADMM residual thresholds |
| **Automated interpretation** | Deterministic comparison of numerical accuracy, iteration counts and convergence status |
| **Convergence analysis** | Objective and stationarity histories with selectable plotted algorithms |
| **Runtime–accuracy analysis** | Log-scale scatter plot separating converged and unconverged methods |
| **Splitting diagnostics** | ADMM primal and dual residuals relative to their stopping thresholds |
| **Trajectory analysis** | Contour plots and optimization paths for two-dimensional quadratic problems |

The dashboard can export selected or individual solutions, full comparison tables, recorded traces and experiment settings. A large comparison need not display all trajectories simultaneously; users can select a subset of methods for plotting.

## 5. Numerical Diagnostics and Selection Policy

For smooth unconstrained problems, stationarity corresponds to the gradient norm. For nonsmooth composite objectives, OptiLab uses a proximal gradient mapping:

$$
G_{t}(x)=\frac{x-\mathrm{prox}_{tg}(x-t\nabla f(x))}{t}.
$$

For box and simplex constraints, the proximal map is replaced by Euclidean projection onto the constraint set. The norm of this mapping is a first-order optimality diagnostic for the supported convex problems. Feasibility is checked separately using distance to the constraint projection.

A candidate is considered converged by the common dashboard rule only if its stationarity residual meets the selected tolerance and, for constrained problems, its feasibility residual also meets that tolerance. ADMM uses its own primal and dual stopping criteria internally and can therefore stop before satisfying the common comparison rule. External solvers can similarly terminate according to their internal criteria before meeting the dashboard tolerance.

Analytic references are available for Quadratic and Ridge. Other objectives use separate numerical reference calculations, accepted only if their stationarity and feasibility residuals pass the implemented checks (1e-4 and 1e-7, respectively). An approximate reference is not a certified lower bound; a signed objective gap can be negative. Missing reference values are left blank rather than treated as zero.

The selection policy first filters candidates using the common accuracy and feasibility requirements, then selects the method with the fewest recorded iterations, breaking ties by residual and objective. When no feasible candidate meets the target, the interface reports a finite feasible candidate with the smallest residual rather than declaring an optimum. The lowest objective and fastest converged single-run method are separately reported.

A coordinate sweep, a gradient step, a dense Newton step and a SciPy callback do not represent equal computational work. The extended optimizer adapters provide objective, gradient and Hessian call counts excluding diagnostic calls; original solver traces do not provide these counters. Derivative-free methods do not use gradient evaluations in their update rule, although gradients are evaluated for common stationarity diagnostics. Runtime includes trace overhead and depends on hardware, implementation and numerical libraries. A single timing measurement does not establish general algorithm superiority.

## 6. Installation and Quick Start

**Requirements:** Python 3.10 or later; Python 3.11 recommended.

```bash
git clone https://github.com/The-Owl-of-Minerva/OptiLab.git
cd OptiLab
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies and launch the interface:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app_dashboard.py
```

Open `http://localhost:8501` in a browser. The `app.py` entrypoint opens the same upgraded dashboard, allowing an existing Streamlit deployment to continue using its original entrypoint.

For package-oriented development:

```bash
python -m pip install -e ".[benchmark,ui]"
python -m unittest discover -s tests -v
```

For Streamlit Community Cloud deployment, select the repository, the `main` branch, and `app.py` or `app_dashboard.py` as the main file. The root `requirements.txt` includes the application dependencies. Python 3.11 is recommended.

## 7. Reproducible Experiments

### Example A — Conditioning and smooth solvers

```bash
python benchmark.py --problem quadratic --condition 100 --dimension 2 --methods all --iterations 500 --output results/quadratic
```

Repeat with condition numbers 1, 20, 100 and 1000 while holding the seed and dimension fixed. Compare first-order, curvature-informed and derivative-free methods. Examine how the condition number changes convergence rates and whether each algorithm reaches a common target.

### Example B — Sparse optimization

```bash
python benchmark.py --problem lasso --penalty 0.1 --methods all --iterations 500 --output results/lasso
```

Repeat with regularization parameters 0.01, 0.1 and 0.5. Compare proximal acceleration, coordinate selection and ADMM using both stationarity and sparsity. The number of nonzero coefficients is computed using an absolute threshold of 1e-8.

### Example C — Constrained allocation

```bash
python benchmark.py --problem simplex --dimension 8 --rho 5 --methods all --iterations 1000 --output results/simplex
```

Inspect objective gap, stationarity and feasibility. Repeat with different ADMM penalties to observe how splitting residuals change. A feasible point alone is not sufficient to demonstrate optimality.

### Example D — Nonquadratic classification loss

```bash
python benchmark.py --problem logistic --dimension 20 --samples 250 --methods gd adam bfgs newton trust_exact lbfgs --iterations 300 --output results/logistic
```

Compare full-gradient, adaptive and curvature-based methods under a fixed statistical learning objective. Use the public-data workflow below to investigate held-out predictive performance separately.

### Benchmark output files

| File | Description |
| --- | --- |
| `trace.csv` | Per-method iteration records and available residuals and evaluation counters |
| `comparison.csv` | Final numerical diagnostics and stopping status |
| `solutions.csv` | Final coefficient vectors for each method |
| `config.json` | Exact problem and experiment settings |
| `convergence.png` | Objective and stationarity plots |
| `admm_residuals.png` | Splitting residual plots when ADMM is selected |

### Example benchmark snapshot

The following convergence counts were obtained with seed 42, 300 iterations, a stationarity target of 1e-7, condition number 20, regularization 0.1, and ADMM penalty 1. All compatible entries were selected. Quadratic dimension is 2, QP dimension is 8, and statistical learning uses 250 samples and 20 features.

| Objective | Methods executed | Met common tolerance |
| --- | ---: | ---: |
| Quadratic | 31 | 20 |
| Ridge | 31 | 21 |
| Logistic | 27 | 19 |
| Lasso | 7 | 6 |
| Box | 10 | 8 |
| Simplex | 6 | 5 |

The raw results are available in [`examples/default_benchmark.csv`](examples/default_benchmark.csv) with environment and configuration information in [`examples/default_benchmark_config.json`](examples/default_benchmark_config.json). Convergence counts are configuration-specific; changes in seeds, budgets, software versions and dimensions can change the results.

## 8. Public-Data Evaluation

The package also contains a separate research benchmark using public datasets distributed with scikit-learn. Unlike the synthetic dashboard, this workflow evaluates learning objectives on fixed train/test splits and records held-out predictive metrics.

| Experiment | Dataset | Held-out metrics |
| --- | --- | --- |
| `diabetes-ridge` | Diabetes regression dataset | Mean squared error |
| `diabetes-lasso` | Diabetes regression dataset | Mean squared error |
| `breast-cancer-logistic` | Breast Cancer Wisconsin dataset | Log loss and classification accuracy |

```bash
python -m optilab.research --seeds 7 21 42 --repeats 3 --iterations 500 --output results/public
```

The public-data runner fits preprocessing on the training split only. Regression targets are standardized using training-set statistics and transformed back for test MSE. Reference solutions are produced using scikit-learn or SciPy and checked through numerical residuals. The benchmark uses a representative subset of methods rather than all 42 catalog entries. Repeated timing runs on the same split are not independent statistical observations.

Outputs include raw trials, aggregate convergence rates, objective gaps, median and quantile runtime summaries, held-out metrics, a runtime distribution figure and an environment configuration file. This separates statistical generalization from numerical convergence: minimizing a training objective more accurately does not necessarily imply better predictive accuracy on unseen data.

## 9. Python API

The optimizer catalog and solver functions can be used directly without launching Streamlit.

```python
from optilab import quadratic, solve, available_methods, CATALOG

problem = quadratic(condition=50, seed=42, dimension=10)
print(available_methods("quadratic"))
trace = solve(problem, "linear_cg", iterations=500, tolerance=1e-8)
print(trace[-1]["x"])
print(trace[-1]["stationarity"])
print(CATALOG["linear_cg"])
```

For constrained problems:

```python
from optilab import constrained_quadratic, solve

problem = constrained_quadratic("simplex", condition=20, dimension=8)
trace = solve(problem, "admm", iterations=1000, rho=5.0)
final = trace[-1]
print(final["x"], final["feasibility"], final["primal_residual"])
```

To work with preprocessed observations, use `regression_problem(X, y, kind="ridge", penalty=0.1)`. To define a convex box or simplex QP from a matrix and vector, use `QuadraticProgram(H, q, constraint="box")`. The extended catalog identifies the supported built-in objective families; arbitrary custom objective dispatch is not part of this release.

## 10. Project Structure

```text
OptiLab/
├── optilab/
│   ├── __init__.py            # Public API and solver dispatch
│   ├── core.py                # Smooth and proximal optimization engine
│   ├── optimizers.py          # Extended catalog and SciPy adapters
│   ├── constrained.py         # Box/simplex QP, projection and ADMM
│   ├── reference.py           # Independent numerical reference solvers
│   └── research.py            # Public-data benchmarking and evaluation
├── app.py                     # Streamlit entrypoint
├── app_dashboard.py           # Summary-first experiment dashboard
├── benchmark.py               # Synthetic experiment CLI and exports
├── optilab.py                 # Compatibility module
├── examples/                  # Recorded benchmark snapshot and settings
├── tests/                     # Numerical, catalog and research tests
├── .github/workflows/ci.yml   # Continuous integration configuration
├── pyproject.toml             # Packaging and optional dependency groups
├── requirements.txt           # Complete application dependencies
├── requirements-ui.txt        # Compatible dashboard installation entry
└── README.md
```

Generated experiment outputs are stored under `results/` by default and excluded from normal Git tracking. The curated benchmark snapshot in `examples/` is included in the repository.

## 11. Testing and Continuous Integration

```bash
python -m unittest discover -s tests -v
```

The test suite checks analytic gradients, known quadratic optima, sparse optimization, independent reference solutions, simplex projection, box feasibility, ADMM residuals, invalid method combinations, dashboard result selection, train/test preprocessing, and public-data export. The expanded catalog is exercised across all 112 compatible method–objective pairs. Smoke tests check finite numerical outputs and consistent trace data; selected methods are additionally checked against known solutions or reference objective values. These tests do not require every method to converge under every iteration budget.

The GitHub Actions workflow specifies Python 3.10, 3.11 and 3.12, runs the test suite, and executes representative public-data and constrained benchmarks. Local numerical tests and command-line benchmarks can also be run independently of the Streamlit interface.

## 12. Development Roadmap

- **Problem modeling:** safe custom objective expressions, explicit user-defined constraints, and interactive dataset upload.
- **Benchmark methodology:** full evaluation accounting across all solvers, repeated timing, parameter sweeps and accuracy-adjusted performance comparisons.
- **Large-scale optimization:** sparse matrix support, matrix-free Hessian-vector products, stronger preconditioners and larger dimensional experiments.
- **Stochastic statistical learning:** mini-batch objectives, stochastic gradient methods, learning-rate schedules and variance reduction.
- **Nonconvex optimization:** Rosenbrock and additional test landscapes, initialization sensitivity and local convergence analysis.
- **Intelligent solver selection:** problem characterization, algorithm performance prediction and data-driven selection policies.
- **Adaptive hybrid strategies:** switching between first-order, proximal and curvature-informed methods under computational budgets.
- **Interactive research workflow:** saved experiment histories, comparative parameter sweeps and downloadable experiment reports.


