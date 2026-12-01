"""Public-data experiments with train/test isolation, solver checks and raw timing."""
import argparse
import csv
from collections import defaultdict
import json
import platform
import time
from pathlib import Path
import numpy as np
import scipy
import sklearn
from scipy.special import expit
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.linear_model import Lasso,Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .core import regression_problem
from .reference import reference_solution
from . import solve


CASES={"diabetes-ridge":("ridge",load_diabetes,["gd","momentum","newton","bfgs"]),
       "diabetes-lasso":("lasso",load_diabetes,["prox","fista","admm"]),
       "breast-cancer-logistic":("logistic",load_breast_cancer,["gd","momentum","newton","bfgs"])}


def prepare(case,seed,penalty):
    kind,loader,methods=CASES[case]
    # The diabetes loader defaults to scaling using the whole dataset.
    # Request unscaled features to prevent even unsupervised test leakage.
    X,y=loader(return_X_y=True,scaled=False) if loader is load_diabetes else loader(return_X_y=True)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=seed,
                                    stratify=y if kind=="logistic" else None)
    scaler=StandardScaler().fit(Xtr)
    Xtr,Xte=scaler.transform(Xtr),scaler.transform(Xte)
    if kind!="logistic":
        center,scale=float(ytr.mean()),max(float(ytr.std()),1e-12)
        target=(ytr-center)/scale
    else:
        center,scale=0.,1.
        target=ytr
    p=regression_problem(Xtr,target,kind,penalty)
    return p,Xtr,target,Xte,yte,center,scale,methods


def _reference(p,X,y,kind,penalty):
    if kind=="lasso":
        model=Lasso(alpha=penalty,fit_intercept=False,max_iter=100000,tol=1e-12).fit(X,y)
        return model.coef_,"sklearn Lasso",bool(model.n_iter_<model.max_iter)
    if kind=="ridge":
        # sklearn Ridge minimizes sum squared error + alpha*||w||².
        model=Ridge(alpha=len(y)*penalty,fit_intercept=False,solver="svd").fit(X,y)
        return model.coef_,"sklearn Ridge (SVD)",True
    return reference_solution(p)


def _test_metrics(kind,x,Xte,yte,center,scale):
    score=Xte@x
    if kind=="logistic":
        return {"test_mse":None,"test_logloss":float(np.mean(np.logaddexp(0,score)-yte*score)),
                "test_accuracy":float(np.mean((expit(score)>=.5)==yte))}
    return {"test_mse":float(np.mean((center+scale*score-yte)**2)),
            "test_logloss":None,"test_accuracy":None}


def _write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_public(cases=None,seeds=(7,21,42),repeats=3,iterations=500,penalty=.1,output="results/public"):
    cases=list(CASES if cases is None else cases)
    if not cases or not seeds or repeats<1 or iterations<1 or not np.isfinite(penalty) or penalty<=0:
        raise ValueError("nonempty cases/seeds and positive repeats, iterations and penalty required")
    if len(set(seeds))!=len(seeds) or len(set(cases))!=len(cases):
        raise ValueError("seeds and cases must be unique")
    rows=[]
    for case in cases:
        kind=CASES[case][0]
        for seed in seeds:
            p,Xtr,ytr,Xte,yte,center,scale,methods=prepare(case,seed,penalty)
            # Fixed train split, one checked reference, independent of holdout scores.
            ref,label,status=_reference(p,Xtr,ytr,kind,penalty)
            ref_value=p.value(ref)
            ref_stationarity=p.stationarity(ref)
            ref_valid=bool(np.isfinite(ref_value) and ref_stationarity<=1e-4)
            # Warm-up outside timed trials; shuffle method order deterministically.
            solve(p,methods[0],iterations=2)
            rng=np.random.default_rng(seed)
            for repeat in range(repeats):
                for method in rng.permutation(["reference"]+methods):
                    start=time.perf_counter()
                    if method=="reference":
                        x,_,method_status=_reference(p,Xtr,ytr,kind,penalty)
                        elapsed=time.perf_counter()-start
                        stat=p.stationarity(x)
                        n_iter=None
                        primal=dual=None
                        converged=bool(np.isfinite(stat) and stat<=1e-4)
                        termination="reference_checked" if converged else "reference_unverified"
                    else:
                        trace=solve(p,method,iterations,tolerance=1e-7)
                        elapsed=time.perf_counter()-start
                        last=trace[-1]
                        x,stat,n_iter=last["x"],last["stationarity"],last["iteration"]
                        primal,dual=last.get("primal_residual"),last.get("dual_residual")
                        if method=="admm":
                            converged=bool(primal is not None and primal<=last["eps_primal"] and dual<=last["eps_dual"])
                        else:
                            converged=bool(np.isfinite(stat) and stat<=1e-7)
                        method_status=None
                        termination="tolerance" if converged else ("iteration_limit" if n_iter==iterations else "early_stop")
                    objective=p.value(x)
                    gap=objective-ref_value if ref_valid and np.isfinite(objective) else None
                    rows.append(dict(case=case,seed=seed,repeat=repeat+1,method=str(method),
                                     reference=label,reference_reported_success=status,reference_checked=ref_valid,
                                     reference_stationarity=ref_stationarity,reference_objective=ref_value,
                                     objective=objective,objective_gap=gap,
                                     relative_gap=gap/max(1,abs(ref_value)) if gap is not None else None,
                                     stationarity=stat,iterations=n_iter,converged=converged,termination=termination,
                                     solver_reported_success=method_status,primal_residual=primal,dual_residual=dual,
                                     seconds=elapsed,n_train=len(ytr),n_test=len(yte),
                                     **_test_metrics(kind,x,Xte,yte,center,scale)))
    groups=defaultdict(list)
    for r in rows:
        groups[(r["case"],r["method"])].append(r)
    summary=[]
    def mean(rs,key):
        a=[r[key] for r in rs if r[key] is not None and np.isfinite(r[key])]
        return float(np.mean(a)) if a else None
    for (case,method),rs in sorted(groups.items()):
        times=np.array([r["seconds"] for r in rs])
        summary.append(dict(case=case,method=method,n_trials=len(rs),n_seeds=len(set(r["seed"] for r in rs)),
                            reference_check_rate=mean(rs,"reference_checked"),convergence_rate=mean(rs,"converged"),
                            mean_objective_gap=mean(rs,"objective_gap"),mean_relative_gap=mean(rs,"relative_gap"),
                            mean_stationarity=mean(rs,"stationarity"),mean_seconds=float(times.mean()),
                            median_seconds=float(np.median(times)),p10_seconds=float(np.quantile(times,.1)),
                            p90_seconds=float(np.quantile(times,.9)),std_seconds=float(times.std(ddof=1)) if len(times)>1 else 0.,
                            mean_test_mse=mean(rs,"test_mse"),mean_test_logloss=mean(rs,"test_logloss"),
                            mean_test_accuracy=mean(rs,"test_accuracy")))
    out=Path(output)
    out.mkdir(parents=True,exist_ok=True)
    _write_csv(out/"trials.csv",rows)
    _write_csv(out/"summary.csv",summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(cases),1,figsize=(9,3.5*len(cases)),squeeze=False)
    for ax,case in zip(axes[:,0],cases):
        methods=sorted(m for c,m in groups if c==case)
        ax.boxplot([[r["seconds"] for r in groups[case,m]] for m in methods],
                   showfliers=True)
        ax.set_xticks(range(1,len(methods)+1),methods)
        ax.set_ylabel("Fit seconds")
        ax.set_yscale("log")
        ax.set_title(case)
        ax.grid(axis="y",alpha=.25)
    fig.tight_layout()
    fig.savefig(out/"runtime_distribution.png",dpi=160)
    plt.close(fig)
    config=dict(cases=cases,seeds=list(seeds),repeats=repeats,iterations=iterations,penalty=penalty,
                test_size=.25,python=platform.python_version(),platform=platform.platform(),
                numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                note="Fit timing includes per-iteration trace overhead for OptiLab. Repeated trials on the same split are not independent.")
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(f"Saved {len(rows)} trials across {len(cases)} cases to {out}")
    return rows,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    p.add_argument("--seeds",nargs="+",type=int,default=[7,21,42])
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--iterations",type=int,default=500)
    p.add_argument("--penalty",type=float,default=.1)
    p.add_argument("--output",default="results/public")
    a=p.parse_args()
    run_public(a.cases,a.seeds,a.repeats,a.iterations,a.penalty,a.output)


if __name__=="__main__":
    main()
