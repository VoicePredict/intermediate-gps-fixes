import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reproduce import macro, paired_weights, contrast_vector, pivot_scores, summarize


class ScientificInvariants(unittest.TestCase):
    def test_equal_user_weight_not_pooled(self):
        self.assertAlmostEqual(macro(np.array([1.,0.,0.,0.]),np.array([1,2,2,2])),.5)

    def test_repeated_users_keep_distinct_draws(self):
        plan=dict(user_draw_positions=np.array([[0,0],[0,1]]),
                  within_user_draw_offsets=np.array([0,2,4,6,7]),
                  within_user_draw_positions=np.array([0,0,1,1,0,1,0]),
                  trajectories_per_user=np.array([2,1]))
        w=paired_weights(plan)
        np.testing.assert_allclose(w,[[.5,.5,0],[.25,.25,.5]])
        x=np.array([[0,1],[1,0],[1,1]])
        np.testing.assert_allclose(w@x,[[.5,.5],[.75,.75]])

    def test_difference_in_change(self):
        cols=[('m','uni_full',.25),('m','uni_full',.75),('m','uni_last',.25),('m','uni_last',.75)]
        v=contrast_vector(cols,('m','uni_full_minus_last'),'last_minus_first')
        np.testing.assert_array_equal(v,[-100,100,100,-100])

    def test_seed_average_is_score_average(self):
        rows=[dict(user_id=1,case_id=1,method='uni_full',stage=.25,seed=s,
                   hit_r90_all=v,within_200m=v,within_1000m=v) for s,v in [(1,0),(2,1)]]
        self.assertTrue((pivot_scores(pd.DataFrame(rows)).to_numpy()==.5).all())

    def test_leave_one_user_out(self):
        r=summarize([2,4,-3]);self.assertEqual(r['positive'],2)
        self.assertEqual(r['loo_min_pp'],-.5);self.assertEqual(r['loo_max_pp'],3)


if __name__=='__main__':unittest.main()
