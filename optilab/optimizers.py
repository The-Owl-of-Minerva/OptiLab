"""Optimizer catalog and additional numerical methods.

Native adaptive methods use full gradients, not mini-batches. SciPy adapters
record outer callbacks; function evaluations and iterations are distinct.
"""
import time
import numpy as np
from scipy.optimize import minimize
from .constrained import QuadraticProgram

# ID: (display name, family, backend, compatible objective types)
S = ('quadratic','ridge','logistic')
Q = ('box','simplex')
P = ('lasso',)
CATALOG = {}
def register(key, name, family, backend, kinds):
    CATALOG[key] = dict(name=name, family=family, backend=backend, kinds=kinds)
for key,name,family,kinds in [
    ('gd','Gradient Descent','First-order',S),('momentum','Heavy-ball Momentum','First-order',S),
    ('adam','Adam','Adaptive',S),('newton','Damped Newton','Second-order',S),('bfgs','BFGS','Quasi-Newton',S),
    ('prox','Proximal Gradient','Proximal',P),('fista','FISTA','Proximal',P),
    ('pgd','Projected Gradient','Constrained',Q),('admm','ADMM','Splitting',P+Q),
    ('nesterov','Nesterov Momentum','First-order',S),('agd','Accelerated Gradient (FISTA schedule)','First-order',S),
    ('armijo','Steepest Descent (Armijo)','First-order',S),('bb','Barzilai–Borwein','First-order',S),
    ('exact_gd','Exact-line-search Gradient','First-order',('quadratic','ridge')),
    ('adagrad','AdaGrad','Adaptive',S),('rmsprop','RMSProp','Adaptive',S),('adadelta','AdaDelta','Adaptive',S),
    ('adamax','Adamax','Adaptive',S),('amsgrad','AMSGrad','Adaptive',S),('nadam','NAdam (constant momentum)','Adaptive',S),
    ('rprop','RPROP-','Adaptive',S),('lion','Lion (no weight decay)','Adaptive',S),
    ('linear_cg','Linear Conjugate Gradient','Krylov',('quadratic','ridge')),
    ('jacobi','Jacobi-preconditioned Gradient','First-order',S),
    ('coordinate','Cyclic Coordinate Descent','Coordinate',('quadratic','ridge','lasso','box')),
    ('greedy_coordinate','Greedy Coordinate Descent','Coordinate',('quadratic','ridge','lasso','box')),
    ('restart_fista','Restarted FISTA','Proximal',P),('prox_backtrack','Backtracking Proximal Gradient','Proximal',P),
    ('apgd','Accelerated Projected Gradient','Constrained',Q),('frank_wolfe','Frank–Wolfe (exact step)','Constrained',Q),
    ('spectral_pgd','Spectral Projected Gradient','Constrained',Q),
]: register(key,name,family,'Native',kinds)
for key,name,family,kinds in [
    ('lbfgs','L-BFGS-B','Quasi-Newton',S+('box',)),('nonlinear_cg','Nonlinear Conjugate Gradient','Krylov',S),
    ('newton_cg','Newton-CG','Second-order',S),('trust_ncg','Trust-region Newton-CG','Trust-region',S),
    ('trust_exact','Exact Trust-region','Trust-region',S),('trust_krylov','Krylov Trust-region','Trust-region',S),
    ('dogleg','Dogleg Trust-region','Trust-region',S),('nelder_mead','Nelder–Mead','Derivative-free',S),
    ('powell','Powell Direction Set','Derivative-free',S),('slsqp','SLSQP','Constrained',Q),
    ('tnc','Truncated Newton (TNC)','Constrained',('box',)),
]: register(key,name,family,'SciPy',kinds)

SCIPY = {'lbfgs':'L-BFGS-B','nonlinear_cg':'CG','newton_cg':'Newton-CG','trust_ncg':'trust-ncg',
         'trust_exact':'trust-exact','trust_krylov':'trust-krylov','dogleg':'dogleg',
         'nelder_mead':'Nelder-Mead','powell':'Powell','slsqp':'SLSQP','tnc':'TNC'}
ORIGINAL = {'gd','momentum','adam','newton','bfgs','prox','fista','pgd','admm'}

def available_methods(kind):
    return tuple(k for k,v in CATALOG.items() if kind in v['kinds'])

def kind_of(p):
    if isinstance(p,QuadraticProgram): return p.constraint
    return {'Quadratic':'quadratic','Ridge':'ridge','Lasso':'lasso','Logistic (L2)':'logistic'}.get(p.name)

def solve_extended(p, method, iterations, tolerance, learning_rate=None):
    if iterations < 1 or not np.isfinite(tolerance) or tolerance <= 0: raise ValueError('Invalid budget or tolerance')
    if method not in CATALOG or kind_of(p) not in CATALOG[method]['kinds']: raise ValueError('Incompatible optimizer and objective')
    step = 1/p.lipschitz if learning_rate is None else float(learning_rate)
    if not np.isfinite(step) or step<=0: raise ValueError('Positive finite step required')
    qp = isinstance(p,QuadraticProgram)
    x = p.x0.copy(); start=time.perf_counter(); rows=[]
    counts={'objective_evals':0,'gradient_evals':0,'hessian_evals':0}
    def f(y):
        counts['objective_evals']+=1; return p.value(y)
    def grad(y):
        counts['gradient_evals']+=1; return p.grad(y)
    def hess(y):
        counts['hessian_evals']+=1; return p.H if qp else p.hessian(y)
    def record(y):
        # Diagnostics are not counted as solver evaluations.
        row=dict(iteration=len(rows),objective=p.value(y),stationarity=p.stationarity(y),
                 seconds=time.perf_counter()-start,x=y.copy(),**counts)
        if qp: row['feasibility']=p.feasibility(y)
        rows.append(row)
        return np.isfinite([row['objective'],row['stationarity']]).all() and (row['stationarity']>tolerance or row.get('feasibility',0)>tolerance)
    if not record(x): return rows
    if method in SCIPY:
        class Stop(Exception): pass
        def callback(y):
            if len(rows)>iterations: raise Stop()
            if not record(np.asarray(y)): raise Stop()
            if len(rows)>iterations: raise Stop()
        options={'maxiter':iterations}; kwargs={}
        if method not in {'nelder_mead','powell'}: kwargs['jac']=grad
        if method in {'newton_cg','trust_ncg','trust_exact','trust_krylov','dogleg'}: kwargs['hess']=hess
        if method in {'lbfgs','nonlinear_cg','trust_ncg','trust_exact','trust_krylov','dogleg'}: options['gtol']=tolerance
        if method=='lbfgs': options['ftol']=1e-15
        if method=='newton_cg': options['xtol']=tolerance*0.01
        if method=='nelder_mead': options.update(xatol=tolerance*.01,fatol=tolerance**2)
        if method=='powell': options.update(xtol=tolerance*.01,ftol=tolerance**2)
        if method=='tnc': options={'maxfun':max(20,iterations*10),'gtol':tolerance,'ftol':1e-15}
        if method=='slsqp': options['ftol']=max(tolerance**2,1e-15)
        if qp:
            kwargs['bounds']=list(zip(p.lower,p.upper)) if p.constraint=='box' else [(0.,None)]*len(x)
            if p.constraint=='simplex': kwargs['constraints']=[{'type':'eq','fun':lambda z:z.sum()-p.mass,'jac':lambda z:np.ones_like(z)}]
        try:
            out=minimize(f,x,method=SCIPY[method],callback=callback,options=options,**kwargs)
            if len(rows)<=iterations and not np.array_equal(out.x,rows[-1]['x']): record(out.x)
            rows[-1].update(solver_message=str(out.message),**counts,seconds=time.perf_counter()-start)
        except Stop: pass
        return rows
    v=np.zeros_like(x); m=v.copy(); s=v.copy(); u=v.copy(); prev_g=v.copy(); prev_x=x.copy();
    z=x.copy(); t=1.; delta=np.full_like(x,min(step,.1)); direction=None
    for i in range(1,iterations+1):
        g=grad(x); old=x.copy()
        if method=='nesterov':
            v=.9*v-step*grad(x+.9*v); x=x+v
        elif method in {'agd','restart_fista','apgd'}:
            candidate=z-step*grad(z)
            nxt=p.project(candidate) if qp else p.prox(candidate,step)
            tnew=(1+np.sqrt(1+4*t*t))/2
            if method=='restart_fista' and np.dot(z-nxt,nxt-x)>0: tnew=1.; z=nxt.copy()
            else: z=nxt+(t-1)/tnew*(nxt-x)
            x,t=nxt,tnew
        elif method in {'armijo','bb','jacobi','spectral_pgd','prox_backtrack'}:
            a=1. if method=='armijo' and learning_rate is None else step
            if method in {'bb','spectral_pgd'} and i>1:
                dx=x-prev_x; dg=g-prev_g; curvature=dx@dg
                if curvature>0: a=float(np.clip(dx@dx/curvature,1e-12,1e6))
            d=-g if method!='jacobi' else -g/np.maximum(np.diag(hess(x)),1e-12)
            if method=='jacobi': a=1.
            val=f(x)
            for _ in range(60):
                nxt=p.project(x-a*g) if qp else p.prox(x-a*g,a) if method=='prox_backtrack' else x+a*d
                diff=nxt-x
                if method=='prox_backtrack':
                    # Composite sufficient-decrease test.
                    accept=f(nxt)<=val-(diff@diff)/(2*a)+1e-14*max(1,abs(val))
                else: accept=f(nxt)<=val+1e-4*(g@diff)+1e-14*max(1,abs(val))
                if accept: break
                a*=.5
            else: break
            x=nxt
        elif method=='exact_gd':
            Hg=hess(x)@g; denom=g@Hg
            if denom<=0: break
            x=x-(g@g/denom)*g
        elif method=='linear_cg':
            direction=-g if direction is None else -g+(g@g/max(prev_g@prev_g,1e-300))*direction
            Hd=hess(x)@direction; den=direction@Hd
            if den<=0: break
            x=x-(g@direction/den)*direction
        elif method=='adagrad':
            s+=g*g; x=x-step*g/(np.sqrt(s)+1e-8)
        elif method=='rmsprop':
            s=.9*s+.1*g*g; x=x-step*g/(np.sqrt(s)+1e-8)
        elif method=='adadelta':
            s=.95*s+.05*g*g; change=-np.sqrt(u+1e-6)/np.sqrt(s+1e-6)*g
            u=.95*u+.05*change*change; x=x+change
        elif method=='adamax':
            m=.9*m+.1*g; u=np.maximum(.999*u,np.abs(g)); x=x-step*m/((1-.9**i)*(u+1e-8))
        elif method in {'amsgrad','nadam'}:
            m=.9*m+.1*g; s=.999*s+.001*g*g
            if method=='amsgrad':
                u=np.maximum(u,s); num=m/(1-.9**i); den=np.sqrt(u/(1-.999**i))
            else:
                num=.9*m/(1-.9**(i+1))+.1*g/(1-.9**i); den=np.sqrt(s/(1-.999**i))
            x=x-step*num/(den+1e-8)
        elif method=='rprop':
            prod=g*prev_g; delta=np.clip(delta*np.where(prod>0,1.2,np.where(prod<0,.5,1.)),1e-8,50.)
            g=np.where(prod<0,0.,g); x=x-delta*np.sign(g)
        elif method=='lion':
            x=x-.1*step*np.sign(.9*m+.1*g); m=.99*m+.01*g
        elif method in {'coordinate','greedy_coordinate'}:
            H=hess(x); diag=np.maximum(np.diag(H),1e-12)
            def proposal(y,gg):
                q=y-gg/diag
                return p.project(q) if qp else np.sign(q)*np.maximum(np.abs(q)-p.l1/diag,0)
            if method=='greedy_coordinate':
                q=proposal(x,g); j=int(np.argmax(diag*(q-x)**2)); x[j]=q[j]
            else:
                for j in range(len(x)):
                    q=proposal(x,grad(x)); x[j]=q[j]
        elif method=='frank_wolfe':
            if p.constraint=='box': vertex=np.where(g>=0,p.lower,p.upper)
            else: vertex=np.zeros_like(x); vertex[np.argmin(g)]=p.mass
            d=vertex-x; den=d@hess(x)@d
            a=np.clip(-(g@d)/den,0,1) if den>0 else float(g@d<0)
            x=x+a*d
        else: raise ValueError(method)
        prev_x,prev_g=old,g.copy()
        if not np.all(np.isfinite(x)):
            rows[-1]['solver_message']='Nonfinite trial iterate; stopped at previous recorded iterate'
            break
        if not record(x): break
    return rows
