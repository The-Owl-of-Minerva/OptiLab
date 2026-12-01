import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from optilab.research import prepare,run_public


class ResearchTests(unittest.TestCase):
    def test_train_scaling(self):
        _,X,y,Xtest,ytest,center,scale,_=prepare("diabetes-lasso",7,.1)
        np.testing.assert_allclose(X.mean(0),0,atol=1e-10)
        self.assertAlmostEqual(y.mean(),0)
        self.assertEqual(len(X)+len(Xtest),442)
        self.assertEqual(len(Xtest),len(ytest))

    def test_reference_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows,summary=run_public(seeds=[7],repeats=1,iterations=500,output=tmp)
            self.assertTrue(all(r["reference_checked"] for r in rows))
            self.assertTrue(all(r["seconds"]>=0 for r in rows))
            for r in rows:
                if r["method"]=="reference":
                    self.assertAlmostEqual(r["objective_gap"],0.,places=9)
            for r in summary:
                self.assertLessEqual(r["p10_seconds"],r["median_seconds"])
                self.assertLessEqual(r["median_seconds"],r["p90_seconds"])
            with (Path(tmp)/"trials.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),len(rows))
            self.assertTrue((Path(tmp)/"config.json").is_file())
