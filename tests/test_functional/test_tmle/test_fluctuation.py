import unittest

import numpy as np

from CausalEstimate.estimators.functional.tmle import (
    compute_estimates,
    estimate_fluctuation_parameter,
)

from CausalEstimate.estimators.functional.utils import (
    compute_clever_covariate_ate,
    compute_clever_covariate_att,
)
from tests.helpers.setup import TestEffectBase


class TestTMLEFunctions(TestEffectBase):
    """Basic tests for TMLE functions"""

    def test_estimate_fluctuation_parameter(self):
        H = compute_clever_covariate_ate(self.A, self.ps)
        epsilon = estimate_fluctuation_parameter(H, self.Y, self.Yhat)
        self.assertIsInstance(epsilon, float)
        # Check that epsilon is a finite number
        self.assertTrue(np.isfinite(epsilon))


class TestTMLE_ATT_Functions(TestEffectBase):
    """Basic tests for TMLE functions"""

    def test_estimate_fluctuation_parameter_att(self):
        H = compute_clever_covariate_att(self.A, self.ps)
        epsilon = estimate_fluctuation_parameter(H, self.Y, self.Yhat)
        self.assertIsInstance(epsilon, float)
        self.assertTrue(np.isfinite(epsilon))


class TestTMLEScoreEquations(TestEffectBase):
    def _arm_scores(self, separate_arms):
        Q1, Q0, _, _ = compute_estimates(
            self.A,
            self.Y,
            self.ps,
            self.Y0_hat,
            self.Y1_hat,
            self.Yhat,
            separate_arms=separate_arms,
        )
        A, Y, ps = self.A, self.Y, self.ps
        return (
            np.mean(A / ps * (Y - Q1)),
            np.mean((1 - A) / (1 - ps) * (Y - Q0)),
        )

    def test_single_epsilon_solves_only_ate_score(self):
        s1, s0 = self._arm_scores(separate_arms=False)
        self.assertAlmostEqual(s1 - s0, 0, delta=1e-6)
        self.assertGreater(abs(s1), 1e-6)

    def test_separate_arms_solve_both_scores(self):
        s1, s0 = self._arm_scores(separate_arms=True)
        self.assertAlmostEqual(s1, 0, delta=1e-6)
        self.assertAlmostEqual(s0, 0, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
