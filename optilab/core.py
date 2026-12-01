"""Transparent numerical optimization algorithms for small learning problems."""
from dataclasses import dataclass
import math
import time
import numpy as np


@dataclass
class Problem:
    name: str
    smooth: object
    grad: object
    lipschitz: float
    x0: np.ndarray
    l1: float = 0.0
    hessian: object = None
    # Constant Hessian of a quadratic smooth term, if applicable.
    quadratic_hessian: np.ndarray | None = None

    def value(self, x):
        return float(self.smooth(x) + self.l1 * np.abs(x).sum())

    def prox(self, x, step):
        return np.sign(x) * np.maximum(np.abs(x) - step * self.l1, 0)

    def stationarity(self, x):
        step = 1 / self.lipschitz
        return float(np.linalg.norm((x-self.prox(x-step*self.grad(x), step))/step))


def quadratic(condition=20, seed=42, dimension=2):
    if condition < 1 or dimension < 1:
        raise ValueError("condition >= 1 and dimension >= 1 required")
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    A = q @ np.diag(np.geomspace(1, condition, dimension)) @ q.T
    center = np.ones(dimension)
    return Problem("Quadratic", lambda x: .5*(x-center)@A@(x-center),
                   lambda x: A@(x-center), float(condition),
                   np.full(dimension, -2.), hessian=lambda x: A, quadratic_hessian=A)


def regression(kind="lasso", n=250, p=20, penalty=.1, seed=42):
    if n < 2 or p < 1 or penalty < 0:
        raise ValueError("invalid dimensions or penalty")
    if kind not in {"lasso", "ridge", "logistic"}:
        raise ValueError("unknown regression problem")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    X = (X-X.mean(0))/np.maximum(X.std(0), 1e-12)
    truth = np.zeros(p)
    truth[:min(p, 5)] = rng.normal(size=min(p, 5))
    if kind == "logistic":
        from scipy.special import expit
        y = rng.binomial(1, expit(X@truth))
    else:
        y = X@truth + rng.normal(scale=.5, size=n)
    return regression_problem(X, y, kind, penalty)


def regression_problem(X, y, kind="lasso", penalty=.1):
    """Construct a learning objective from already preprocessed data."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or y.shape != (X.shape[0],) or not X.size:
        raise ValueError("X must be a nonempty matrix and y a matching vector")
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("finite data and nonnegative finite penalty required")
    n, p = X.shape
    L = np.linalg.norm(X, 2)**2/n
    if kind == "logistic":
        from scipy.special import expit
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Logistic labels must be 0 or 1")
        return Problem("Logistic (L2)",
            lambda w: np.mean(np.logaddexp(0, X@w)-y*(X@w))+.5*penalty*(w@w),
            lambda w: X.T@(expit(X@w)-y)/n+penalty*w,
            max(L/4+penalty, 1e-12), np.zeros(p),
            hessian=lambda w: (X.T*(expit(X@w)*(1-expit(X@w))))@X/n+penalty*np.eye(p))
    if kind not in {"ridge", "lasso"}:
        raise ValueError("unknown regression problem")
    ridge = penalty if kind == "ridge" else 0.
    H = X.T@X/n+ridge*np.eye(p)
    return Problem(kind.title(),
        lambda w: .5*np.mean((X@w-y)**2)+.5*ridge*(w@w),
        lambda w: X.T@(X@w-y)/n+ridge*w,
        max(L+ridge, 1e-12), np.zeros(p), penalty if kind == "lasso" else 0.,
        lambda w: H, quadratic_hessian=H)


def solve(problem, method, iterations=300, tolerance=1e-7, learning_rate=None):
    """Return iteration diagnostics. One row is one recorded iterate."""
    methods = {"gd", "momentum", "adam", "newton", "bfgs", "prox", "fista"}
    if method not in methods:
        raise ValueError("unknown optimizer")
    if problem.l1 > 0 and method not in {"prox", "fista"}:
        raise ValueError("L1 objective requires a proximal method")
    if iterations < 1 or tolerance <= 0 or not math.isfinite(tolerance):
        raise ValueError("positive iterations and tolerance required")
    step = 1/problem.lipschitz if learning_rate is None else float(learning_rate)
    if step <= 0 or not math.isfinite(step):
        raise ValueError("learning rate must be positive and finite")
    x = problem.x0.copy()
    v = np.zeros_like(x)
    m = np.zeros_like(x)
    second = np.zeros_like(x)
    Hinv = np.eye(len(x))
    z, t = x.copy(), 1.
    start = time.perf_counter()
    rows = []
    for i in range(iterations+1):
        g = problem.grad(x)
        residual = problem.stationarity(x)
        rows.append(dict(iteration=i, objective=problem.value(x),
                         stationarity=residual, seconds=time.perf_counter()-start,
                         x=x.copy()))
        if not np.isfinite(rows[-1]["objective"]) or not np.isfinite(residual):
            break
        if residual <= tolerance or i == iterations:
            break
        if method == "gd":
            x = x-step*g
        elif method == "momentum":
            v = .9*v-step*g
            x = x+v
        elif method == "adam":
            m = .9*m+.1*g
            second = .999*second+.001*g*g
            x = x-step*(m/(1-.9**(i+1)))/(np.sqrt(second/(1-.999**(i+1)))+1e-8)
        elif method == "prox":
            x = problem.prox(x-step*g, step)
        elif method == "fista":
            nxt = problem.prox(z-step*problem.grad(z), step)
            new_t = (1+np.sqrt(1+4*t*t))/2
            z = nxt+(t-1)/new_t*(nxt-x)
            x, t = nxt, new_t
        else:
            if method == "newton":
                if problem.hessian is None:
                    raise ValueError("Newton requires a Hessian")
                try:
                    direction = -np.linalg.solve(problem.hessian(x), g)
                except np.linalg.LinAlgError:
                    direction = -g
            else:
                direction = -Hinv@g
            if g@direction >= 0:
                direction = -g
            # Armijo backtracking; never accept a failed line search.
            a = 1.
            for _ in range(50):
                nxt = x+a*direction
                if problem.value(nxt) <= problem.value(x)+1e-4*a*(g@direction):
                    break
                a *= .5
            else:
                break
            if method == "bfgs":
                s, y = nxt-x, problem.grad(nxt)-g
                if s@y > 1e-12:
                    rho = 1/(s@y)
                    I = np.eye(len(x))
                    V = I-rho*np.outer(s, y)
                    Hinv = V@Hinv@V.T+rho*np.outer(s, s)
            x = nxt
    return rows
