import unittest
import numpy as np
from optilab import CATALOG, available_methods, quadratic, regression, constrained_quadratic, solve
from app_dashboard import Config, run_experiment

class CatalogTests(unittest.TestCase):
    def test_every_compatible_pair(self):
        tested=set()
        for kind in ('quadratic','ridge','logistic','lasso','box','simplex'):
            p=quadratic() if kind=='quadratic' else constrained_quadratic(kind) if kind in ('box','simplex') else regression(kind)
            for method in available_methods(kind):
                with self.subTest(kind=kind, method=method):
                    rows=solve(p,method,150)
                    self.assertGreaterEqual(len(rows),1)
                    self.assertLessEqual(rows[-1]['iteration'],150)
                    self.assertTrue(np.isfinite(rows[-1]['objective']))
                    self.assertTrue(np.isfinite(rows[-1]['stationarity']))
                    self.assertTrue(np.isfinite(rows[-1]['x']).all())
                    self.assertEqual(rows[-1]['x'].shape,p.x0.shape)
                    self.assertAlmostEqual(rows[-1]['objective'],p.value(rows[-1]['x']))
                    if hasattr(p,'feasibility'):
                        self.assertLessEqual(p.feasibility(rows[-1]['x']),1e-6)
                    tested.add(method)
        self.assertEqual(tested,set(CATALOG))

    def test_quadratic_accuracy(self):
        p=quadratic(condition=20,dimension=4)
        for method in ('linear_cg','bb','lbfgs','trust_exact','newton_cg','powell','coordinate'):
            with self.subTest(method=method):
                x=solve(p,method,2000,1e-7)[-1]['x']
                np.testing.assert_allclose(x,np.ones(4),atol=2e-6)

    def test_sparse_methods(self):
        p=regression('lasso'); target=solve(p,'prox',2000,1e-10)[-1]['objective']
        for method in ('coordinate','greedy_coordinate','restart_fista','prox_backtrack'):
            with self.subTest(method=method):
                row=solve(p,method,2000,1e-8)[-1]
                self.assertLess(abs(row['objective']-target),1e-8)

    def test_dashboard_all_catalog(self):
        for k in ('quadratic','ridge','logistic','lasso','box','simplex'):
            with self.subTest(kind=k):
                r=run_experiment(Config(k,42,150,20,.1,1e-7,available_methods(k)))
                self.assertFalse(r['errors']); self.assertIsNotNone(r['selected'])
                self.assertEqual(len(r['rows']),len(available_methods(k)))

    def test_invalid_pair(self):
        with self.assertRaises(ValueError): solve(regression('lasso'),'rmsprop')
        with self.assertRaises(ValueError): solve(constrained_quadratic('simplex'),'coordinate')
