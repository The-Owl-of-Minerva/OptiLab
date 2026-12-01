"""Run compatible solvers on a fixed synthetic problem and export diagnostics."""
import argparse
import csv
import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from app_dashboard import Config, run_experiment
from optilab import CATALOG, available_methods

KINDS=('quadratic','ridge','lasso','logistic','box','simplex')
DEFAULT=('gd','momentum','adam','newton','bfgs','prox','fista','pgd','admm')

def write(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def run(kind, iterations, seed, output, condition=20, penalty=.1, methods=None,
        tolerance=1e-7, dimension=0, samples=250, rho=1.):
    available=available_methods(kind)
    methods=available if methods==['all'] else tuple(methods or [m for m in DEFAULT if m in available])
    if any(m not in available for m in methods): raise ValueError(f'Compatible methods: {", ".join(available)}')
    result=run_experiment(Config(kind,seed,iterations,condition,penalty,tolerance,tuple(methods),dimension,samples,rho))
    if result['errors']: raise RuntimeError(result['errors'])
    traces=result['traces']; out=Path(output); out.mkdir(parents=True,exist_ok=True)
    fields=['method','iteration','objective','stationarity','seconds','feasibility','primal_residual','dual_residual','eps_primal','eps_dual','objective_evals','gradient_evals','hessian_evals','solver_message']
    write(out/'trace.csv',[dict(method=m,**r) for m,t in traces.items() for r in t],fields)
    write(out/'comparison.csv',result['rows'],['method','status','objective','gap','residual','iterations','seconds','nonzero','feasibility','objective_reduction','primal_residual','dual_residual','objective_evals','gradient_evals','hessian_evals','solver_message'])
    write(out/'solutions.csv',[dict(method=r['method'],index=i+1,value=x) for r in result['rows'] for i,x in enumerate(r['x'])],['method','index','value'])
    (out/'config.json').write_text(json.dumps(asdict(result['cfg']),indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for m,t in traces.items():
        axes[0].plot([z['iteration'] for z in t],[z['objective'] for z in t],label=m)
        axes[1].semilogy([z['iteration'] for z in t],np.maximum([z['stationarity'] for z in t],1e-16),label=m)
        print(f"{m:20s} objective={t[-1]['objective']:.8g} residual={t[-1]['stationarity']:.3g} steps={len(t)-1}")
    axes[1].axhline(tolerance,color='gray',linestyle='--')
    for ax,label in zip(axes,['Objective','Stationarity']):
        ax.set(xlabel='Recorded iteration',ylabel=label); ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='outside lower center',ncols=min(6,len(labels)),fontsize=7)
    fig.savefig(out/'convergence.png',dpi=160); plt.close(fig)
    if 'admm' in traces:
        t=[r for r in traces['admm'] if r.get('primal_residual') is not None]
        if t:
            fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
            for field in ('primal_residual','dual_residual','eps_primal','eps_dual'):
                ax.semilogy([r['iteration'] for r in t],np.maximum([r[field] for r in t],1e-16),label=field)
            ax.set(xlabel='Iteration',ylabel='Residual / threshold'); ax.legend(); ax.grid(alpha=.2)
            fig.savefig(out/'admm_residuals.png',dpi=160); plt.close(fig)
    return traces

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--problem',choices=KINDS,default='lasso'); p.add_argument('--iterations',type=int,default=300)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--condition',type=float,default=20)
    p.add_argument('--penalty',type=float,default=.1); p.add_argument('--tolerance',type=float,default=1e-7)
    p.add_argument('--dimension',type=int,default=0); p.add_argument('--samples',type=int,default=250)
    p.add_argument('--rho',type=float,default=1.); p.add_argument('--methods',nargs='+',choices=['all',*CATALOG])
    p.add_argument('--output',default='results'); a=p.parse_args()
    run(a.problem,a.iterations,a.seed,a.output,a.condition,a.penalty,a.methods,a.tolerance,a.dimension,a.samples,a.rho)
