"""Convex QP with projection onto a box or probability simplex; splitting ADMM."""
from dataclasses import dataclass
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def project_simplex(v, mass=1.0):
    """Euclidean projection onto {x >= 0, sum(x) = mass}."""
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all() or not np.isfinite(mass) or mass <= 0:
        raise ValueError("finite nonempty vector and positive mass required")
    u = np.sort(v)[::-1]
    css = np.cumsum(u)-mass
    indices = np.arange(1, len(u)+1)
    valid = np.flatnonzero(u-css/indices > 0)
    tau = css[valid[-1]]/indices[valid[-1]]
    return np.maximum(v-tau, 0)


@dataclass
class QuadraticProgram:
    """Minimize 0.5*x.T@H@x + q.T@x over a box or simplex."""
    H: np.ndarray
    q: np.ndarray
    constraint: str = "box"
    lower: float | np.ndarray = 0.
    upper: float | np.ndarray = 1.
    mass: float = 1.
    x0: np.ndarray | None = None

    def __post_init__(self):
        self.H, self.q = np.asarray(self.H,dtype=float), np.asarray(self.q,dtype=float)
        if self.q.ndim != 1 or not self.q.size or self.H.shape != (self.q.size,self.q.size):
            raise ValueError("H and q have incompatible shapes")
        if not np.isfinite(self.H).all() or not np.isfinite(self.q).all():
            raise ValueError("H and q must be finite")
        if not np.allclose(self.H,self.H.T,rtol=1e-10,atol=1e-12):
            raise ValueError("H must be symmetric")
        self.H = (self.H+self.H.T)/2
        eigen = np.linalg.eigvalsh(self.H)
        if eigen[0] < -1e-10*max(1.,abs(eigen[-1])):
            raise ValueError("H must be positive semidefinite")
        self.lipschitz = max(float(eigen[-1]),1e-12)
        self.name = f"{self.constraint.title()} QP"
        self.l1 = 0.
        if self.constraint == "box":
            self.lower = np.broadcast_to(np.asarray(self.lower,float),self.q.shape).copy()
            self.upper = np.broadcast_to(np.asarray(self.upper,float),self.q.shape).copy()
            if not np.isfinite(self.lower).all() or not np.isfinite(self.upper).all() or np.any(self.lower>self.upper):
                raise ValueError("box needs finite ordered bounds")
        elif self.constraint == "simplex":
            if not np.isfinite(self.mass) or self.mass <= 0:
                raise ValueError("simplex mass must be positive")
        else:
            raise ValueError("constraint must be box or simplex")
        x0 = np.zeros_like(self.q) if self.x0 is None else np.asarray(self.x0,float)
        if x0.shape != self.q.shape or not np.isfinite(x0).all():
            raise ValueError("invalid initial iterate")
        self.x0 = self.project(x0)

    def value(self,x):
        return float(.5*x@self.H@x+self.q@x)

    def grad(self,x):
        return self.H@x+self.q

    def project(self,x):
        return np.clip(x,self.lower,self.upper) if self.constraint=="box" else project_simplex(x,self.mass)

    def feasibility(self,x):
        return float(np.linalg.norm(x-self.project(x)))

    def stationarity(self,x):
        step = 1/self.lipschitz
        return float(np.linalg.norm(x-self.project(x-step*self.grad(x)))/step)


def constrained_quadratic(constraint="box", condition=20, seed=42, dimension=8):
    if dimension<1 or not np.isfinite(condition) or condition<1:
        raise ValueError("dimension >= 1, condition >= 1 required")
    rng = np.random.default_rng(seed)
    Q,_ = np.linalg.qr(rng.normal(size=(dimension,dimension)))
    H = Q@np.diag(np.geomspace(1,condition,dimension))@Q.T
    q = -H@rng.uniform(-.5,1.5,size=dimension)
    return QuadraticProgram(H,q,constraint=constraint)


def _validate(iterations,tolerance):
    if iterations<1 or not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError("positive iterations and tolerance required")


def solve_qp(problem,iterations=300,tolerance=1e-7,learning_rate=None):
    _validate(iterations,tolerance)
    step = 1/problem.lipschitz if learning_rate is None else float(learning_rate)
    if not np.isfinite(step) or step<=0:
        raise ValueError("positive finite learning rate required")
    x = problem.x0.copy()
    rows = []
    start=time.perf_counter()
    for i in range(iterations+1):
        stationarity=problem.stationarity(x)
        rows.append(dict(iteration=i,objective=problem.value(x),stationarity=stationarity,
                         feasibility=problem.feasibility(x),seconds=time.perf_counter()-start,x=x.copy()))
        if not np.isfinite(stationarity) or stationarity<=tolerance or i==iterations:
            break
        x=problem.project(x-step*problem.grad(x))
    return rows


def solve_admm(problem,iterations=300,tolerance=1e-7,rho=1.,relative_tolerance=1e-6):
    """Scaled ADMM for quadratic+L1 or box/simplex quadratic objectives.

    The returned iterate is z (feasible for QP); r=x-z and s=rho*(z-z_old).
    """
    _validate(iterations,tolerance)
    if not np.isfinite(rho) or rho<=0 or not np.isfinite(relative_tolerance) or relative_tolerance<0:
        raise ValueError("rho must be positive; relative_tolerance nonnegative")
    qp=isinstance(problem,QuadraticProgram)
    if qp:
        H,q=problem.H,problem.q
        prox=lambda v: problem.project(v)
    else:
        H=problem.quadratic_hessian
        if H is None:
            raise ValueError("ADMM requires a constant quadratic smooth term")
        q=problem.grad(np.zeros_like(problem.x0))
        prox=lambda v: problem.prox(v,1/rho)
    start=time.perf_counter()
    factor=cho_factor(H+rho*np.eye(len(q)),check_finite=True)
    z=problem.x0.copy()
    x=z.copy()
    u=np.zeros_like(z)
    rows=[dict(iteration=0,objective=problem.value(z),stationarity=problem.stationarity(z),
               feasibility=problem.feasibility(z) if qp else None,primal_residual=None,
               dual_residual=None,eps_primal=None,eps_dual=None,seconds=time.perf_counter()-start,x=z.copy())]
    for i in range(1,iterations+1):
        previous=z.copy()
        x=cho_solve(factor,rho*(z-u)-q)
        z=prox(x+u)
        u=u+x-z
        r=float(np.linalg.norm(x-z))
        s=float(rho*np.linalg.norm(z-previous))
        ep=float(np.sqrt(len(q))*tolerance+relative_tolerance*max(np.linalg.norm(x),np.linalg.norm(z)))
        ed=float(np.sqrt(len(q))*tolerance+relative_tolerance*np.linalg.norm(rho*u))
        stat=problem.stationarity(z)
        rows.append(dict(iteration=i,objective=problem.value(z),stationarity=stat,
                         feasibility=problem.feasibility(z) if qp else None,
                         primal_residual=r,dual_residual=s,eps_primal=ep,eps_dual=ed,
                         seconds=time.perf_counter()-start,x=z.copy()))
        if not np.isfinite([r,s,stat]).all() or (r<=ep and s<=ed):
            break
    return rows
