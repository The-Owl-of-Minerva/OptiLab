"""OptiLab public API."""
from .core import Problem, quadratic, regression, regression_problem
from .core import solve as _solve_smooth
from .constrained import QuadraticProgram, constrained_quadratic, project_simplex, solve_qp, solve_admm

from .optimizers import CATALOG, available_methods, solve_extended, ORIGINAL

__version__ = "0.3.0"


def solve(problem, method, iterations=300, tolerance=1e-7,
          learning_rate=None, *, rho=1.0, relative_tolerance=1e-6):
    """Dispatch to smooth/proximal methods, projected gradient, or ADMM."""
    if method not in ORIGINAL:
        return solve_extended(problem, method, iterations, tolerance, learning_rate)
    if isinstance(problem, QuadraticProgram):
        if method == "admm":
            return solve_admm(problem, iterations, tolerance, rho, relative_tolerance)
        if method != "pgd":
            raise ValueError("Constrained QP supports pgd or admm")
        return solve_qp(problem, iterations, tolerance, learning_rate)
    if method == "admm":
        return solve_admm(problem, iterations, tolerance, rho, relative_tolerance)
    return _solve_smooth(problem, method, iterations, tolerance, learning_rate)


__all__ = ["Problem", "QuadraticProgram", "quadratic", "regression",
           "regression_problem", "constrained_quadratic", "project_simplex", "solve", "CATALOG", "available_methods"]
