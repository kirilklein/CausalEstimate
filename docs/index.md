# CausalEstimate

**CausalEstimate** is a Python library for **causal inference**: it estimates treatment effects from observational data using doubly robust techniques such as **Targeted Maximum Likelihood Estimation (TMLE)**, alongside **propensity score**-based methods like inverse probability weighting (IPW).

## Why CausalEstimate?

Many causal-inference libraries combine model fitting and effect estimation. CausalEstimate keeps the two separate:

- **Bring your own predictions.** Fit propensity and outcome models with scikit-learn, XGBoost, a deep model, or an external system. CausalEstimate uses the resulting columns to estimate effects.
- **Pandas-native.** Pass a DataFrame with named columns and get back a plain dictionary.
- **Focused.** Estimate ATE, ATT, and risk ratios. TMLE includes influence-curve standard errors, while bootstrap confidence intervals are available for IPW, AIPW, and TMLE. Built-in diagnostics help assess overlap, covariate balance, and weights.

Choose [DoWhy](https://github.com/py-why/dowhy) or [EconML](https://github.com/py-why/EconML) instead if you need an end-to-end modeling pipeline, causal-graph construction, or heterogeneous treatment effects.

## Quick example

```python
import numpy as np
import pandas as pd
from CausalEstimate.estimators import IPW

np.random.seed(42)
n = 1000
ps = np.random.uniform(0, 1, n)
treatment = np.random.binomial(1, ps)
outcome = 2 + 0.5 * treatment + np.random.normal(0, 1, n)
df = pd.DataFrame({"ps": ps, "treatment": treatment, "outcome": outcome})

ipw = IPW(effect_type="ATE", treatment_col="treatment", outcome_col="outcome", ps_col="ps")
print(ipw.compute_effect(df))
# {'effect': 0.5518, 'effect_1': 2.5260, 'effect_0': 1.9742}
```

## Where to go next

- [Getting Started](getting-started.md) — installation and the input-data contract
- [Estimators](user-guide/estimators.md) — IPW, AIPW, TMLE, Matching, and which effect types each supports
- [Multiple Estimators & Bootstrap](user-guide/multi-estimator.md) — run several estimators in one pass with confidence intervals
- [API Reference](api/estimators.md) — full signatures and docstrings
