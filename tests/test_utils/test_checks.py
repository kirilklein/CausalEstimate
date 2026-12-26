import pandas as pd

from CausalEstimate.utils.checks import check_inputs


def _inputs(variable_names):
    df = pd.DataFrame(
        {
            "treatment": [0, 1, 0, 1],
            "outcome": [1.0, 2.0, 3.0, 4.0],
            "ps": [0.2, 0.4, 0.6, 0.8],
        }
    )
    check_inputs(
        A=df["treatment"].to_numpy(),
        Y=df["outcome"].to_numpy(),
        ps=df["ps"].to_numpy(),
        df=df,
        variable_names=variable_names,
    )


def test_check_inputs_custom_outcome_label():
    _inputs(
        {"treatment": "treatment", "outcome": "My Outcome", "ps": "ps"}
    )


def test_check_inputs_outcome_label_falls_back_to_y():
    _inputs({"treatment": "treatment", "ps": "ps"})
