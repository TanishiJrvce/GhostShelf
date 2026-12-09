import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase3_retail_stats import paired_draws
from phase3_stats import bootstrap_weights,familywise_placebos


class RetailQuantityControl(unittest.TestCase):
    def test_persistent_pack_heaping_cancels_without_erasing_a_real_response(self):
        weights=bootstrap_weights(12,99,31)
        unchanged=[dict(b=b,active_probability=.9,inactive_probability=.9,difference=0) for b in range(12)]
        draws=paired_draws(unchanged,weights)
        self.assertTrue(np.allclose(draws['difference'],0))
        response=[dict(b=b,active_probability=.9,inactive_probability=.7,difference=.2) for b in range(12)]
        self.assertTrue(np.allclose(paired_draws(response,weights)['difference'],.2))

    def test_preperiod_trend_remains_a_failed_placebo(self):
        weights=bootstrap_weights(20,199,32)
        rows=[dict(b=b,active_probability=.5+.001*b,inactive_probability=.3,difference=.2+.001*b) for b in range(20)]
        draws=paired_draws(rows,weights)['difference']
        _,gate=familywise_placebos([('retail_shuffled_preperiod',draws)])
        self.assertFalse(gate['passed'])

    def test_absent_paired_buyers_are_unidentified_not_zero(self):
        draws=paired_draws([],bootstrap_weights(5,39,33))
        self.assertTrue(np.isnan(draws['difference']).all())


if __name__=='__main__':unittest.main()
