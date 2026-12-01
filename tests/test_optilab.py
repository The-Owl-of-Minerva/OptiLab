import unittest
import numpy as np
from scipy.optimize import minimize
from optilab import quadratic, regression, solve


class OptimizationTests(unittest.TestCase):
    def test_quadratic(self):
        p = quadratic(10)
        for m in ["gd", "newton", "bfgs", "prox", "fista"]:
            x = solve(p,m,1500)[-1]["x"]
            np.testing.assert_allclose(x,np.ones(2),atol=1e-4)

    def test_lasso(self):
        p = regression("lasso")
        a = solve(p,"prox",1000)[-1]
        b = solve(p,"fista",1000)[-1]
        self.assertLess(a["stationarity"],1e-5)
        self.assertAlmostEqual(a["objective"],b["objective"],places=7)
        with self.assertRaises(ValueError):
            solve(p,"gd")

    def test_logistic_reference(self):
        p = regression("logistic")
        ref = minimize(p.smooth,p.x0,jac=p.grad,method="BFGS")
        actual = solve(p,"newton")[-1]
        self.assertAlmostEqual(actual["objective"],ref.fun,places=7)

    def test_gradient(self):
        p = regression("ridge")
        x = np.ones_like(p.x0)
        eps = 1e-5
        fd = np.array([(p.smooth(x+eps*v)-p.smooth(x-eps*v))/(2*eps) for v in np.eye(len(x))])
        np.testing.assert_allclose(fd,p.grad(x),atol=1e-7)


if __name__ == "__main__":
    unittest.main()
