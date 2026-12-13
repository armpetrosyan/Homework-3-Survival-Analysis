"""Helper functions for the telco survival analysis and CLV homework.

Everything the notebook needs that is longer than a few lines lives here so
the notebook can stay focused on results and interpretation.
"""

from __future__ import annotations

import warnings

import autograd.numpy as anp
import numpy as np
import pandas as pd
from lifelines import (
    GeneralizedGammaRegressionFitter,
    LogLogisticAFTFitter,
    LogNormalAFTFitter,
    WeibullAFTFitter,
)
from lifelines.fitters import ParametricRegressionFitter
from lifelines.utils import concordance_index

DURATION = "tenure"
EVENT = "churn"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(path: str) -> pd.DataFrame:
    """Read the raw CSV and turn the churn flag into 0/1."""
    df = pd.read_csv(path)
    df[EVENT] = (df[EVENT] == "Yes").astype(int)
    return df


def make_design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals (first level = reference) and clean names.

    Reference levels: region=Zone 1, marital=Married, ed=College degree,
    retire=No, gender=Female, voice/internet/forward=No, custcat=Basic service.
    """
    X = pd.get_dummies(df.drop(columns=["ID"]), drop_first=True, dtype=float)
    X.columns = [c.replace(" ", "_").replace("-", "_") for c in X.columns]
    return X


def feature_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in (DURATION, EVENT)]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class ExponentialAFTFitter(ParametricRegressionFitter):
    """Exponential AFT: constant hazard, S(t|x) = exp(-t / exp(x'b)).

    lifelines has no built-in exponential *regression* model, so it is defined
    here through the generic ParametricRegressionFitter. It is the Weibull AFT
    with the shape parameter fixed at 1.
    """

    _fitted_parameter_names = ["lambda_"]

    def _cumulative_hazard(self, params, T, Xs):
        scale = anp.exp(anp.dot(Xs["lambda_"], params["lambda_"]))
        return T / scale


def _formula(features: list[str]) -> str:
    return "1 + " + " + ".join(features)


def fit_all_aft_models(X: pd.DataFrame, features: list[str] | None = None) -> dict:
    """Fit every parametric AFT family available in lifelines (+ exponential)."""
    features = features or feature_columns(X)
    data = X[features + [DURATION, EVENT]]
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models["Weibull"] = WeibullAFTFitter().fit(data, DURATION, EVENT)
        models["Exponential"] = ExponentialAFTFitter().fit(
            data, DURATION, EVENT, regressors={"lambda_": _formula(features)}
        )
        models["Log-Normal"] = LogNormalAFTFitter().fit(data, DURATION, EVENT)
        models["Log-Logistic"] = LogLogisticAFTFitter().fit(data, DURATION, EVENT)
        # Generalized gamma nests Weibull (lambda=1), log-normal (lambda=0)
        # and exponential; covariates act on the location (AFT) parameter.
        models["Generalized Gamma"] = GeneralizedGammaRegressionFitter().fit(
            data,
            DURATION,
            EVENT,
            regressors={"mu_": _formula(features), "sigma_": "1", "lambda_": "1"},
        )
    return models


def survival_at(model, X: pd.DataFrame, times, conditional_after=None) -> pd.DataFrame:
    """Predicted survival, rows = times, columns = customers."""
    return model.predict_survival_function(
        X, times=times, conditional_after=conditional_after
    )


def compare_models(models: dict, X: pd.DataFrame, horizon: int = 36) -> pd.DataFrame:
    """Information criteria + discrimination for each fitted model.

    The C-index is computed the same way for every model, from predicted
    survival at `horizon` months (higher survival = lower risk). This avoids
    infinite predicted medians, which the generalized gamma model produces for
    low-risk customers.
    """
    n = len(X)
    rows = []
    for name, m in models.items():
        k = len(m.params_)
        s_h = survival_at(m, X, [horizon]).values[0]
        rows.append(
            {
                "model": name,
                "n_params": k,
                "log_likelihood": m.log_likelihood_,
                "AIC": m.AIC_,
                "BIC": -2 * m.log_likelihood_ + k * np.log(n),
                f"C-index (S at {horizon}m)": concordance_index(
                    X[DURATION], s_h, X[EVENT]
                ),
            }
        )
    out = pd.DataFrame(rows).set_index("model")
    out["delta_AIC"] = out["AIC"] - out["AIC"].min()
    return out.sort_values("AIC")


# --------------------------------------------------------------------------- #
# CLV
# --------------------------------------------------------------------------- #
def clv_from_survival(surv: pd.DataFrame, monthly_margin: float, annual_rate: float) -> np.ndarray:
    """CLV = sum_t  MM * S(t) / (1 + r/12)^(t-1), t = 1..H (rows of `surv`)."""
    t = np.asarray(surv.index, dtype=float)
    t = t - t.min() + 1  # month 1, 2, ..., H
    discount = 1.0 / (1.0 + annual_rate / 12.0) ** (t - 1)
    return monthly_margin * (surv.values * discount[:, None]).sum(axis=0)
