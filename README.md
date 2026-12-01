# OptiLab

**数值优化与统计学习工具包 / Numerical Optimization and Statistical Learning Toolkit**

Version 0.2.0 · Python 3.10+

OptiLab 是面向数值优化、凸分析和统计学习的教育与研究型工具包。它从数学更新公式实现优化算法，在合成问题及公开数据集上比较收敛性、最优性差距、计算时间和样本外表现，并提供交互式可视化。它不是通用工业级求解器。

OptiLab is an educational and research-oriented toolkit for numerical optimization, convex analysis and statistical learning. It implements algorithms from mathematical update equations and compares convergence, optimality gaps, runtime and out-of-sample performance on synthetic and public datasets, with interactive visualization. It is not a general-purpose production solver.

## 1. 核心功能 / Features

| 功能 / Feature | 实现 / Implementation |
|---|---|
| 一阶优化 / First-order optimization | Gradient Descent, Momentum, Adam |
| 二阶及拟牛顿优化 / Second-order methods | Damped Newton, BFGS |
| 非光滑优化 / Nonsmooth optimization | Proximal Gradient, FISTA, ADMM |
| 约束凸二次规划 / Constrained convex QP | Projected Gradient, box and simplex QP, ADMM |
| 数值诊断 / Diagnostics | Objective, stationarity, feasibility, primal/dual residuals |
| 真实数据实验 / Public data | Diabetes, Wisconsin Diagnostic Breast Cancer |
| 参考求解器 / Reference solvers | SciPy, scikit-learn |
| 可复现性 / Reproducibility | Multiple seeds, repeated trials, CSV, JSON, plots |
| 工程化 / Engineering | pip package, CLI, unit tests, GitHub Actions CI |

## 2. 快速开始 / Quick Start

进入解压后的 OptiLab 目录，推荐 Python 3.10–3.12。  
Open the extracted OptiLab directory; Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -e ".[benchmark,ui]"
```

macOS / Linux:

```bash
source .venv/bin/activate
python -m pip install -e ".[benchmark,ui]"
```

仅安装核心库可用 `python -m pip install .`；项目支持本地源码安装，尚未发布至 PyPI。  
For the core package only, use `python -m pip install .`. The package can be installed from local source; it has not been published to PyPI.

### 2.1 单元测试 / Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 2.2 合成优化实验 / Synthetic Experiments

```bash
python benchmark.py --problem quadratic --condition 60 --output results/quadratic
python benchmark.py --problem lasso --iterations 500 --output results/lasso
python benchmark.py --problem box --iterations 1000 --output results/box
python benchmark.py --problem simplex --iterations 1000 --output results/simplex
```

### 2.3 公开数据集实验 / Public-Dataset Benchmark

```bash
optilab-benchmark --seeds 7 21 42 --repeats 3 --iterations 500 --output results/public
```

等价命令 / Equivalent command:

```bash
python -m optilab.research --seeds 7 21 42 --repeats 3 --iterations 500 --output results/public
```

使用 `--cases diabetes-lasso` 可只运行一个实验。默认采用三个随机种子、每个训练集划分重复三次。两个公开数据集随 scikit-learn 提供，不需要另外下载。  
Use `--cases diabetes-lasso` to run only one experiment. Defaults are three split seeds and three repeated fits per split. Both datasets are bundled with scikit-learn.

### 2.4 交互式网页 / Interactive Dashboard

```bash
python -m streamlit run app.py
```

网页支持选择目标函数、优化算法、随机种子、条件数、正则化强度、ADMM 参数，并绘制收敛曲线、二维优化路径和 ADMM 残差。  
The optional dashboard supports objective and optimizer selection, seeds, condition numbers, regularization, ADMM penalty, convergence plots, two-dimensional trajectories and residual diagnostics.

## 3. 数学模型与算法 / Mathematical Models and Algorithms

### 3.1 光滑与复合凸优化 / Smooth and Composite Optimization

$$
\min_w F(w)=f(w)+\lambda\lVert w\rVert_1.
$$

| 模型 / Model | 目标函数 / Objective | 算法 / Methods |
|---|---|---|
| Quadratic | $\frac12(x-c)^TH(x-c)$ | GD, Momentum, Adam, Newton, BFGS |
| Ridge | $\frac1{2n}\lVert Xw-y\rVert_2^2+\frac\lambda2\lVert w\rVert_2^2$ | GD, Momentum, Adam, Newton, BFGS |
| Lasso | $\frac1{2n}\lVert Xw-y\rVert_2^2+\lambda\lVert w\rVert_1$ | Proximal Gradient, FISTA, ADMM |
| Logistic (L2) | $\frac1n\sum_i[\log(1+e^{x_i^Tw})-y_ix_i^Tw]+\frac\lambda2\lVert w\rVert_2^2$ | GD, Momentum, Adam, Newton, BFGS |

默认固定步长为 $1/L$，其中 $L$ 为光滑项梯度的 Lipschitz 常数。Newton 与 BFGS 使用 Armijo 回溯线搜索；近端方法使用软阈值算子。  
The default fixed step is $1/L$, where $L$ is a Lipschitz constant of the smooth gradient. Newton and BFGS use Armijo backtracking, and proximal methods use soft thresholding.

### 3.2 约束二次规划 / Constrained Quadratic Programming

$$
\min_{x\in C}\frac12 x^THx+q^Tx,\qquad H\succeq0.
$$

当前支持两个具有显式投影的凸集合 / Two convex sets with explicit projections are supported:

- 箱约束 / Box: $C=\{x:l\le x\le u\}$.
- 单纯形 / Simplex: $C=\{x:x\ge0,\ \mathbf{1}^Tx=m\},\ m>0$.

投影梯度法 / Projected gradient descent:

$$
x^{k+1}=\Pi_C(x^k-\eta(Hx^k+q)).
$$

箱约束采用逐元素裁剪，单纯形采用排序阈值投影。当前不支持任意线性不等式矩阵或整数约束。  
Box projection uses elementwise clipping; simplex projection uses sorting and thresholding. General linear inequality matrices and integer constraints are not supported.

### 3.3 交替方向乘子法 / ADMM

引入共识约束 $x=z$，分解二次光滑项与近端项 / Introduce consensus $x=z$ to separate the quadratic smooth term from the proximal term:

$$
\begin{aligned}
x^{k+1}&=(H+\rho I)^{-1}[\rho(z^k-u^k)-q],\\
z^{k+1}&=\operatorname{prox}_{g/\rho}(x^{k+1}+u^k),\\
u^{k+1}&=u^k+x^{k+1}-z^{k+1}.
\end{aligned}
$$

Lasso 的 $g$ 是 L1 正则项；QP 的 $g$ 是约束集合的指示函数。计算使用 Cholesky 分解而不是显式求逆。  
For Lasso, $g$ is the L1 penalty; for QP it is an indicator of the feasible set. Computation uses Cholesky factorization rather than explicit matrix inversion.

原始与对偶残差 / Primal and dual residuals:

$$
r^k=x^k-z^k,\qquad s^k=\rho(z^k-z^{k-1}).
$$

两种残差均达到由绝对和相对容差定义的阈值时停止。返回 $z$；在约束 QP 中 $z$ 始终可行。  
ADMM stops when both residual norms satisfy their absolute/relative tolerance thresholds. It returns $z$, which is feasible for constrained QP.

## 4. 实验设计 / Experimental Design

| 数据集 / Dataset | 样本 / Samples | 特征 / Features | 模型 / Model | 参考求解器 / Reference |
|---|---:|---:|---|---|
| Diabetes | 442 | 10 | Ridge | sklearn Ridge (SVD) |
| Diabetes | 442 | 10 | Lasso | sklearn Lasso (coordinate descent) |
| Wisconsin Diagnostic Breast Cancer | 569 | 30 | L2 Logistic | SciPy BFGS |
| Synthetic QP | 可配置 / Configurable | 可配置 / Configurable | Box / Simplex | SciPy L-BFGS-B / SLSQP |

- 每个种子划分 75% 训练集及 25% 测试集，分类采用分层抽样。标准化仅在训练集拟合；Diabetes 使用未预标准化的特征，目标标准化后将预测还原到原始单位。  
  Each seed creates a 75/25 train/test split, stratified for classification. Fit preprocessing on training data only; load unscaled Diabetes features and transform regression predictions back to original units.
- 各算法使用同一训练目标与正则化系数，不用测试集调整超参数。  
  All methods optimize an identical training objective with matched regularization. Test data are not used for tuning.
- 独立检查参考解的驻点残差和约束可行性；将求解器报告状态与数值检查结果分开记录。  
  Check reference stationarity and feasibility independently; distinguish reported status from numerical verification.
- 每个划分重复计时，以固定随机种子随机化算法顺序，保存每次观测。  
  Repeat timed fits on each split in seeded randomized method order and retain all trials.

### 4.1 评价指标 / Metrics

| 指标 / Metric | 定义 / Definition |
|---|---|
| Objective gap | $F(\hat x)-F(x_{ref})$ |
| Relative gap | Gap / $\max(1,\lvert F(x_{ref})\rvert)$ |
| Stationarity | 梯度、近端梯度或投影梯度映射的范数 / Norm of gradient, proximal or projected gradient mapping |
| Feasibility | $\lVert x-\Pi_C(x)\rVert_2$ |
| ADMM residuals | 原始与对偶残差及阈值 / Primal and dual residuals and thresholds |
| Runtime | 均值、中位数、标准差、10/90 分位数 / Mean, median, SD and 10th/90th percentiles |
| Holdout | 回归 MSE；分类准确率、对数损失 / Regression MSE; classification accuracy and log loss |

目标差距保留带符号数值；微小负值可能来自参考解误差。参考解独立检查失败时，差距留空。  
Gaps remain signed; small negative values may reflect reference accuracy. If the reference fails its independent residual check, gaps are omitted.

## 5. Python API 示例 / Python API Example

```python
import numpy as np
from optilab import QuadraticProgram, regression, solve

# Lasso with ADMM / Lasso 的 ADMM 求解
p = regression("lasso", n=500, p=30, penalty=0.1, seed=42)
trace = solve(p, "admm", iterations=1000, rho=1.0)
print(trace[-1]["objective"], trace[-1]["primal_residual"])

# Simplex-constrained QP / 单纯形约束 QP
qp = QuadraticProgram(
    H=np.array([[2., 0.2], [0.2, 1.]]),
    q=np.array([-0.4, -0.1]),
    constraint="simplex",
)
result = solve(qp, "pgd", iterations=1000)
print(result[-1]["x"])
```

接口返回每次迭代的字典列表，包括目标值、驻点残差、时间、参数向量及方法专用诊断。  
The API returns iteration dictionaries containing objective, stationarity, elapsed time, parameter vectors and method-specific diagnostics.

## 6. 文件结构及输出 / Repository and Outputs

```text
OptiLab/
├── optilab/
│   ├── __init__.py       # Public API
│   ├── core.py           # Smooth and proximal optimizers
│   ├── constrained.py    # QP, PGD, ADMM
│   ├── reference.py      # Independent references
│   └── research.py       # Public data experiments and CLI
├── tests/
├── .github/workflows/    # CI
├── benchmark.py          # Synthetic experiments
├── app.py                # Interactive dashboard
├── pyproject.toml        # Packaging
├── requirements.txt
├── requirements-ui.txt
└── results/              # Example runs
```

| 文件 / File | 内容 / Contents |
|---|---|
| trace.csv | 逐次迭代诊断与参考差距 / Iteration-level diagnostics and objective gap |
| convergence.png | 收敛曲线 / Convergence plots |
| admm_residuals.png | 两类残差及阈值 / ADMM residuals and thresholds |
| public/trials.csv | 各数据划分及运行原始结果 / Raw trial results |
| public/summary.csv | 分组统计与样本外指标 / Grouped statistics and holdout results |
| public/config.json | 实验与运行环境配置 / Experiment and environment settings |
| public/runtime_distribution.png | 运行时间箱线图 / Runtime box plots |

### 示例结果 / Example Results (bundled run)

本次示例使用种子 7、21、42，每个划分重复 3 次，共 126 个算法运行记录。所有 9 个划分-模型参考解均通过数值驻点检查。以下是独立参考算法在三个划分上的平均样本外指标，并非正式研究结论。

The bundled run uses seeds 7, 21 and 42, with three repeats per split and 126 timed fits. All nine split/model reference solutions passed the stationarity check. The table reports mean holdout metrics from the references; these are illustrative, not formal research findings.

| Case | Mean holdout MSE | Mean holdout accuracy |
|---|---:|---:|
| Diabetes Ridge | 2941.93 | — |
| Diabetes Lasso | 3064.33 | — |
| Breast Cancer Logistic | — | 96.97% |

详见 `results/public/summary.csv`，包括算法最优性差距与耗时分布。生成的 `results/` 被 Git 忽略；如果需要公开复现实验结果，可将选择后的结果单独提交到仓库。  
See `results/public/summary.csv` for per-method gaps and runtime distributions. Generated `results/` is Git-ignored; curate selected outputs before publishing.

## 7. 开发路线图（已实现） / Roadmap (Implemented)

- [x] 投影梯度法、约束 QP、ADMM 及原始和对偶残差 / Projected gradient, box/simplex QP, ADMM with primal and dual residuals.
- [x] 公开数据集、成熟参考求解器、留出数据及多随机种子 / Public data, reference solvers, holdout evaluation and multiple seeds.
- [x] 参考最优性差距、重复计时及运行时间分布 / Reference objective gaps, repeated timing and runtime distributions.
- [x] pip 本地安装、自动化测试与 GitHub Actions CI 配置 / Local pip installation, tests and GitHub Actions CI configuration.

下一步研究方向 / Future extensions:

- 任意线性约束、大型稀疏 QP / General linear constraints and large sparse QP.
- 自适应 ADMM 参数与预条件 / Adaptive ADMM penalty and preconditioning.
- 梯度、Hessian 计算次数与内存占用 / Evaluation counts and memory profiling.
- 验证集超参数选择及更多数据集 / Validation-set tuning and additional datasets.

## 8. 数值计算局限性 / Numerical Limitations

1. 仅支持已实现的凸目标和约束；不保证求解任意非凸问题。  
   Only implemented convex objectives and constraints are supported; arbitrary nonconvex problems are not covered.
2. 稠密 Newton、BFGS 和 ADMM 的计算与内存随维度增长，不适合大规模稀疏问题。  
   Dense Newton, BFGS and ADMM become expensive as dimensionality grows.
3. 默认步长、Momentum 和 Adam 参数未经逐数据集优化。ADMM 使用固定 $\rho$；达到迭代上限不意味着收敛。  
   Default step sizes, momentum and Adam parameters are illustrative. ADMM uses fixed $\rho$; hitting the iteration limit does not establish convergence.
4. 每步算法成本不同；OptiLab 计时包含诊断轨迹生成，参考库未必记录同等诊断，不应视为完全公平的速度排名。  
   Per-iteration work differs. OptiLab timings include trace construction, unlike some reference solvers; do not interpret the results as a strictly fair speed ranking.
5. 数据集较小，同一划分的重复计时并非独立样本，不同划分也存在重叠。时间分位数属于描述性统计。  
   Small datasets, repeated fits and overlapping splits are not independent; runtime quantiles are descriptive.
6. 预测性能用于算法验证而非最优建模，Logistic 不单独拟合截距。  
   Holdout performance validates algorithms rather than tuned prediction quality; logistic has no separate intercept.
7. 参考解是数值近似而非严格最优证书；应结合驻点残差及可行性判断结果。  
   References are numerical approximations, not certificates of exact optimality; interpret gaps alongside residuals and feasibility.
8. CI 配置需上传 GitHub 后触发。本地测试不等于远程 CI 已通过。  
   The CI workflow runs after pushing to GitHub; local tests do not establish remote CI success.

