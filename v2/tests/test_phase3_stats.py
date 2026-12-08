import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase3_stats import bootstrap_weights,within_moments,bunching_estimate,dollar_notch_cost,familywise_placebos,logistic_fit
from phase3_events import monthly_arrays
from phase2_runtime import peak_mb


class Phase3EstimateFixture(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        print('Phase 3 estimation CPU fixture peak MB:',peak_mb(),flush=True)

    def test_buyer_multiplicities_and_exact_within_slope(self):
        weights=bootstrap_weights(20,99,4)
        self.assertTrue(np.all(weights.sum(axis=1)==20))
        b=np.tile(np.arange(20),3);fe=np.repeat(np.arange(3),20)
        x=np.tile(np.arange(20)/10,3);y=2*x+fe
        slopes,_=within_moments(b,fe,x,y,weights,np.zeros(60,dtype=int))
        self.assertTrue(np.allclose(slopes[:,0],2))

    def test_known_instrument_recovers_the_ratio(self):
        w=bootstrap_weights(20,49,5);b=np.arange(20);x=np.arange(20)/10;z=x*.8;y=.5*x+2
        slopes,first=within_moments(b,np.zeros(20,dtype=int),x,y,w,np.zeros(20,dtype=int),z)
        self.assertTrue(np.allclose(slopes[:,0],.5));self.assertTrue(np.allclose(first[:,0],1.25))

    def test_packaging_mass_and_support_ceiling(self):
        baseline=np.ones((100,21))*100;baseline[:,10]+=500
        d=dict(kind='tier',width=.05,threshold=12,window=.5)
        result=bunching_estimate(baseline,d)
        self.assertAlmostEqual(result['excess'][0],500,delta=1e-4)
        ceiling=np.ones((100,20))*100;ceiling[:,10:]=0
        result=bunching_estimate(ceiling,dict(kind='notch',width=.05,threshold=5000,window=.5))
        self.assertFalse(result['valid'][0])

    def test_cost_in_dollars_requires_elasticity(self):
        cost=dollar_notch_cost(5000,np.array([5000,5500]),1)
        self.assertEqual(cost[0],0);self.assertAlmostEqual(cost[1],5500*np.log(1.1)-500)
        self.assertGreater(cost[1],0)

    def test_placebo_gate_reports_a_nonzero_fake_effect(self):
        rng=np.random.default_rng(1);draws=np.r_[.3,.3+rng.normal(0,.01,199)]
        tests,gate=familywise_placebos([('fake',draws)])
        self.assertFalse(gate['passed']);self.assertTrue(tests[0]['detected_nonzero'])

    def test_unsupported_placebo_is_retained_and_not_reported_as_zero(self):
        tests,gate=familywise_placebos([('outside_channel_support',np.full(100,np.nan))])
        self.assertFalse(gate['passed']);self.assertEqual(len(tests),1)
        self.assertFalse(tests[0]['estimable']);self.assertIsNone(tests[0]['estimate'])

    def test_seasonal_factors_are_refitted_and_known_response_survives(self):
        season=np.array([[b,0,2024,m,10*(m+1)] for b in range(4) for m in range(12)],float)
        post=np.array([[b,0,m,20*(m+1)] for b in range(4) for m in (6,7,8,9)],float)
        values,months=monthly_arrays(season,post,bootstrap_weights(4,49,5),1)
        self.assertTrue(np.allclose(values[:,0],values[0,0,0]))
        self.assertEqual(months,[6,7,8,9])

    def test_logistic_coefficients_with_known_binomial_probabilities(self):
        rng=np.random.default_rng(2);X=np.column_stack((np.ones(200),rng.normal(size=(200,2))))
        beta=np.array([-.5,.8,.4]);p=1/(1+np.exp(-(X@beta)));trials=np.full(200,100.)
        fitted=logistic_fit(X,p*trials,trials,np.ones(200))
        self.assertTrue(np.allclose(fitted,beta,atol=1e-6))


if __name__=='__main__':unittest.main()
