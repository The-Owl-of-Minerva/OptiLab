import unittest
import numpy as np
from app_dashboard import Config, run_experiment, analyze

class DashboardTests(unittest.TestCase):
    def test_all_objectives(self):
        for kind in ('quadratic','ridge','lasso','logistic'):
            with self.subTest(kind=kind):
                methods = ('prox','fista') if kind=='lasso' else ('gd','momentum','adam','newton','bfgs')
                result = run_experiment(Config(kind,42,300,20,.1,1e-7,methods))
                self.assertFalse(result['errors'])
                self.assertEqual(len(result['rows']),len(methods))
                self.assertIsNotNone(result['selected'])
    def test_newton_quadratic(self):
        result = run_experiment(Config('quadratic',42,300,20,.1,1e-7,('newton',)))
        best = result['selected']
        np.testing.assert_allclose(best['x'],[1,1],atol=1e-12)
        self.assertTrue(best['converged'])
        self.assertEqual(best['iterations'],1)
    def test_nonconverged(self):
        result = run_experiment(Config('quadratic',42,10,100,.1,1e-12,('gd',)))
        self.assertFalse(result['selected']['converged'])
        self.assertEqual(result['selected']['status'],'Iteration limit')
    def test_empty(self):
        self.assertEqual(analyze({},1e-7,300),([],None,None))
