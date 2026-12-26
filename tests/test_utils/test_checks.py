import pandas as pd

from CausalEstimate.utils.checks import check_inputs


def _inputs(variable_names):
    df = pd.DataFrame(
        {
            "treatment": [0, 1, 0, 1],
            "outcome": [0, 1, 0, 1],
            "ps": [0.2, 0.4, 0.6, 0.8],
        }
    )
    check_inputs(
        df["treatment"].to_numpy(),
        df["outcome"].to_numpy(),
        df["ps"].to_numpy(),
        variable_names=variable_names,
    )


def test_check_inputs_custom_outcome_label():
    _inputs({"treatment": "A", "outcome": "Outcome", "ps": "p"})


def test_check_inputs_legacy_y_outcome_label():
    _inputs({"treatment": "A", "Y": "Outcome", "ps": "p"})


def test_check_inputs_outcome_label_falls_back_to_y():
    _inputs({"treatment": "A", "ps": "p"})
