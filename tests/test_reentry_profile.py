import unittest

import casadi as ca
import numpy as np

from LV_Optimization_Type import LV_Optimization
from LV_Type_scaled import DispesrionFactorsType


class ReentryStepTests(unittest.TestCase):
    def setUp(self):
        self.model = LV_Optimization(DispesrionFactorsType()).rocket_return
        self.state = self.model.scale_x(np.array([80e3, 60e3, -300., -1200., 60e3]))
        self.dt = 25. / self.model.scaleT

    def test_any_substep_count_is_honoured(self):
        # Five chunks of four RK4 substeps equal twenty substeps for a constant control.
        state = self.state
        for _ in range(5):
            state = self.model.dynamics_kp1_Mn_p(4)(state, 0.7, self.dt / 5, ca.DM.ones(3))
        reference = self.model.dynamics_kp1_M20(self.state, 0.7, self.dt)
        np.testing.assert_allclose(np.asarray(state).ravel(), np.asarray(reference).ravel(), rtol=1e-12, atol=1e-12)
        single = self.model.dynamics_kp1(self.state, 0.7, self.dt / 5)
        four = self.model.dynamics_kp1_Mn_p(4)(self.state, 0.7, self.dt / 5, ca.DM.ones(3))
        self.assertGreater(float(ca.norm_2(single - four)), 0.)

    def test_step_functions_are_cached(self):
        self.assertIs(self.model.dynamics_kp1_Mn_p(4), self.model.dynamics_kp1_Mn_p(4))
        self.assertIs(self.model.dynamics_kp1_Mn_p(20), self.model.dynamics_kp1_M20_p)

    def test_interval_count(self):
        self.assertEqual(20 % self.model.REENTRY_INTERVALS, 0)


if __name__ == '__main__':
    unittest.main()
