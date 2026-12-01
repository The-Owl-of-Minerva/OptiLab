import unittest
import numpy as np
from optilab import QuadraticProgram, constrained_quadratic, project_simplex, regression, solve
from optilab.reference import reference_solution


class ConstrainedTests(unittest.TestCase):
    def test_projection(self):
        np.testing.assert_allclose(project_simplex([.2,-.5,2.]),[0,0,1])
        x=project_simplex([.8,.7,-.2],2.)
        self.assertAlmostEqual(x.sum(),2.)
        self.assertTrue(np.all(x>=0))
        np.testing.assert_allclose(project_simplex(x,2.),x)

    def test_box_known_optimum(self):
        p=QuadraticProgram(np.eye(3),np.array([-2.,-.5,1.]))
        for method in ["pgd","admm"]:
            r=solve(p,method,1000,tolerance=1e-9,relative_tolerance=1e-8)
            np.testing.assert_allclose(r[-1]["x"],[1,.5,0],atol=1e-6)
            self.assertLess(r[-1]["feasibility"],1e-10)
        with self.assertRaises(ValueError):
            solve(p,"gd")

    def test_simplex_reference(self):
        p=constrained_quadratic("simplex",10,seed=3)
        ref,_,_=reference_solution(p)
        self.assertLess(p.stationarity(ref),1e-4)
        for method in ["pgd","admm"]:
            r=solve(p,method,3000,tolerance=1e-8,relative_tolerance=1e-8)
            self.assertLess(abs(r[-1]["objective"]-p.value(ref)),1e-7)
            self.assertLess(p.feasibility(r[-1]["x"]),1e-10)
            if method=="admm":
                self.assertLessEqual(r[-1]["primal_residual"],r[-1]["eps_primal"])
                self.assertLessEqual(r[-1]["dual_residual"],r[-1]["eps_dual"])

    def test_lasso_admm(self):
        p=regression("lasso")
        r=solve(p,"admm",1000,tolerance=1e-9,relative_tolerance=1e-8)[-1]
        f=solve(p,"fista",1000)[-1]
        self.assertAlmostEqual(r["objective"],f["objective"],places=7)
        self.assertLessEqual(r["primal_residual"],r["eps_primal"])
        self.assertLessEqual(r["dual_residual"],r["eps_dual"])

    def test_invalid_qp(self):
        with self.assertRaises(ValueError):
            QuadraticProgram(np.diag([1.,-1.]),np.ones(2))
        with self.assertRaises(ValueError):
            QuadraticProgram(np.eye(2),np.ones(2),lower=1,upper=0)
        with self.assertRaises(ValueError):
            solve(regression("logistic"),"admm")
