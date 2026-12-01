"""Independent SciPy reference solutions for synthetic experiments."""
import numpy as np
from scipy.optimize import minimize
from .constrained import QuadraticProgram


def reference_solution(problem):
    """Return x, solver name and reported status. Check residual separately."""
    if isinstance(problem, QuadraticProgram):
        if problem.constraint == "box":
            result = minimize(problem.value,problem.x0,jac=problem.grad,
                              bounds=list(zip(problem.lower,problem.upper)),method="L-BFGS-B",
                              options={"ftol":1e-15,"gtol":1e-10,"maxiter":10000})
            return result.x,"SciPy L-BFGS-B",bool(result.success)
        result = minimize(problem.value,problem.x0,jac=problem.grad,method="SLSQP",
                          bounds=[(0.,None)]*len(problem.q),
                          constraints=[{"type":"eq","fun":lambda x:x.sum()-problem.mass,
                                        "jac":lambda x:np.ones_like(x)}],
                          options={"ftol":1e-12,"maxiter":10000})
        return result.x,"SciPy SLSQP",bool(result.success)
    if problem.l1:
        # Split w=u-v, u,v>=0; minimize smooth(u-v)+lambda*sum(u+v).
        n=len(problem.x0)
        def fun(z):
            return problem.smooth(z[:n]-z[n:])+problem.l1*z.sum()
        def grad(z):
            g=problem.grad(z[:n]-z[n:])
            return np.r_[g+problem.l1,-g+problem.l1]
        result=minimize(fun,np.r_[np.maximum(problem.x0,0),np.maximum(-problem.x0,0)],
                        jac=grad,method="L-BFGS-B",bounds=[(0.,None)]*(2*n),
                        options={"ftol":1e-15,"gtol":1e-10,"maxiter":10000})
        return result.x[:n]-result.x[n:],"SciPy split L-BFGS-B",bool(result.success)
    result=minimize(problem.value,problem.x0,jac=problem.grad,method="BFGS",
                    options={"gtol":1e-9,"maxiter":10000})
    return result.x,"SciPy BFGS",bool(result.success)
