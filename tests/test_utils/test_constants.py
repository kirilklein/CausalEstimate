import unittest

from CausalEstimate.estimators.aipw import AIPW
from CausalEstimate.estimators.ipw import IPW
from CausalEstimate.estimators.matching import Matching
from CausalEstimate.estimators.tmle import TMLE
from CausalEstimate.simulation.binary_simulation import simulate_binary_data
from CausalEstimate.utils.constants import (
    OUTCOME_COL,
    PS_COL,
    SIM_OUTCOME_CF_COL,
    SIM_OUTCOME_COL,
    TREATMENT_COL,
)


class TestOutcomeColumnConstants(unittest.TestCase):
    def test_estimator_default_columns_are_consistent(self):
        estimators = [IPW(), AIPW(), TMLE(), Matching()]
        for estimator in estimators:
            self.assertEqual(estimator.treatment_col, TREATMENT_COL)
            self.assertEqual(estimator.outcome_col, OUTCOME_COL)
            self.assertEqual(estimator.ps_col, PS_COL)

    def test_outcome_col_is_the_estimator_default(self):
        self.assertEqual(OUTCOME_COL, "outcome")

    def test_simulation_columns_keep_their_names(self):
        self.assertEqual(SIM_OUTCOME_COL, "Y")
        self.assertEqual(SIM_OUTCOME_CF_COL, "Y_cf")
        data = simulate_binary_data(n=10, alpha=[0, 0, 0, 0], beta=[0, 0, 0, 0], seed=1)
        self.assertIn(SIM_OUTCOME_COL, data.columns)
        self.assertIn(SIM_OUTCOME_CF_COL, data.columns)


if __name__ == "__main__":
    unittest.main()
