import unittest
import numpy as np
from experiment import data, effects, fit, run, TOLERANCE


class ExperimentTests(unittest.TestCase):
    def test_deterministic(self): self.assertEqual(run(),run())

    def test_split_disjoint_and_complete(self):
        _,_,tr,va,te=data(.1)
        self.assertEqual(len(set(tr)|set(va)|set(te)),720)
        self.assertFalse(set(tr)&set(va)); self.assertFalse(set(tr)&set(te)); self.assertFalse(set(va)&set(te))

    def test_selection_predefined(self):
        for c in run()['conditions']:
            best=min(x['validation_rmse'] for x in c['models'])
            for m in c['models']:
                self.assertEqual(m['selected'],m['validation_rmse'] <= best*(1+TOLERANCE)+1e-5)

    def test_effects_centered_and_finite(self):
        X,y,tr,_,te=data(.92); fn=fit(X[tr],y[tr],'Full linear')
        _,counts,pdp,ale=effects(X[te],fn,0)
        self.assertEqual(sum(counts),len(te))
        for curve in (pdp,ale):
            self.assertTrue(np.isfinite(curve).all()); self.assertAlmostEqual(float(np.average(curve,weights=counts)),0,places=9)

    def test_model_agreement_metric(self):
        for c in run()['conditions']:
            for f in c['features']:
                self.assertEqual(len(f['grid']),8)
                self.assertEqual(len(f['curves']),c['selected_count'])
                for value in f['mean_pairwise_disagreement'].values():
                    self.assertTrue(value is None or value>=0)
