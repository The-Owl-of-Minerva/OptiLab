# OptiLab

**An Interactive Numerical Optimization and Statistical Learning Workbench**

OptiLab is a Python-based framework for implementing, evaluating, and visualizing numerical optimization algorithms. It connects mathematical optimization with statistical learning through reproducible experiments, interactive parameter configuration, and numerical convergence analysis.

The project provides a computational environment for investigating how objective function geometry, conditioning, regularization, and optimization strategies influence numerical accuracy, convergence behavior, and computational efficiency.

## 1. Core Features

- Numerical optimization algorithms implemented from their mathematical update equations.
- Smooth and nonsmooth convex statistical learning objectives.
- Interactive solution dashboard powered by Streamlit.
- Automatic convergence diagnostics and tolerance-based optimizer comparison.
- Two-dimensional optimization trajectory visualization.
- Reproducible benchmarking using seeded synthetic datasets.
- CSV export of solution vectors, algorithm comparisons, and iteration histories.
- Unit tests for numerical correctness and result interpretation.

## 2. Supported Optimization Algorithms

| Algorithm | Method family | Supported objectives |
| --- | --- | --- |
| Gradient Descent (GD) | First-order | Smooth convex |
| Heavy-ball Momentum | First-order | Smooth convex |
| Adam | Adaptive first-order | Smooth convex |
| Damped Newton | Second-order | Smooth convex |
| BFGS | Quasi-Newton | Smooth convex |
| Proximal Gradient | Proximal | L1-regularized least squares |
| FISTA | Accelerated proximal | L1-regularized least squares |

The numerical engine uses analytical gradients, Hessian information, Lipschitz-based step sizes, Armijo backtracking, and soft-thresholding where applicable.

## 3. Optimization Problems

| Objective | Mathematical formulation | Application |
| --- | --- | --- |
| Quadratic | $\frac{1}{2}(x-x^*)^\top A(x-x^*)$ | Conditioning and convergence |
| Ridge | $\frac{1}{2n}\lVert Xw-y\rVert_2^2+\frac{\lambda}{2}\lVert w\rVert_2^2$ | L2-regularized regression |
| Lasso | $\frac{1}{2n}\lVert Xw-y\rVert_2^2+\lambda\lVert w\rVert_1$ | Sparse statistical learning |
| Logistic | $\frac{1}{n}\sum_i[\log(1+e^{x_i^\top w})-y_ix_i^\top w]+\frac{\lambda}{2}\lVert w\rVert_2^2$ | L2-regularized binary classification |

The condition number, regularization strength, random seed, iteration budget, and selected algorithms can be adjusted to investigate different numerical regimes.

## 4. Interactive Workbench

The summary-first dashboard organizes each experiment into six modules:

| Module | Function |
| --- | --- |
| Solution Summary | Computed solution vector, objective value, iterations, runtime, and convergence status |
| Problem Formulation | Mathematical objective and experiment parameters |
| Optimizer Comparison | Numerical accuracy, stationarity, objective gap where available, runtime, and sparsity |
| Automated Interpretation | Rule-based analysis of the observed optimization results |
| Convergence Analysis | Objective and stationarity residual curves |
| Optimization Trajectories | Two-dimensional paths on quadratic objective contours |

An optimizer is selected by first requiring the requested stationarity tolerance, then minimizing iteration count among qualifying methods. If no method meets the tolerance, the dashboard identifies the finite candidate with the smallest residual and reports nonconvergence.

Analytic reference solutions are available for quadratic and Ridge objectives. Runtime is recorded separately from the selection rule.

## 5. Installation and Quick Start

**Requirements:** Python 3.10 or later; Python 3.11 recommended.

```bash
git clone https://github.com/The-Owl-of-Minerva/OptiLab.git
cd OptiLab
python -m venv .venv
```

Activate the environment on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies and launch the dashboard:

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run app_dashboard.py
```

Open `http://localhost:8501` in a browser. The original visualization interface is also available through `python -m streamlit run app.py`.

## 6. Reproducible Experiments

Run the benchmark directly from the command line:

```bash
python benchmark.py --problem quadratic --condition 60 --iterations 500 --output results/quadratic
python benchmark.py --problem lasso --penalty 0.1 --iterations 500 --output results/lasso
```

Each experiment exports `trace.csv` and `convergence.png`.

Example investigations include the effect of matrix conditioning on convergence, regularization strength on coefficient sparsity, and acceleration on proximal optimization. Comparisons distinguish iteration counts, numerical residuals, and elapsed time, since different algorithms have different computational costs per iteration.

## 7. Project Structure

```text
OptiLab/
├── optilab.py             # Numerical optimization engine
├── benchmark.py           # Reproducible benchmark runner
├── app.py                 # Original visualization interface
├── app_dashboard.py       # Summary-first interactive dashboard
├── tests/                 # Numerical and dashboard tests
├── results/               # Generated benchmark outputs
├── requirements.txt       # Core dependencies
├── requirements-ui.txt    # Interactive interface dependencies
└── README.md
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

## 8. Development Roadmap

- Constrained optimization: projected gradient, quadratic programming, and ADMM.
- Custom objective functions and user-provided datasets.
- Repeated-seed benchmarks and reference-solver validation on public datasets.
- Automated problem characterization and data-driven optimizer selection.
- Adaptive hybrid optimization strategies.
- Python package distribution and continuous integration.

## 9. Technology Stack

Python · NumPy · SciPy · Matplotlib · Pandas · Streamlit
