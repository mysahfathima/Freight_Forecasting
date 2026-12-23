"""Multi-model training (linear baselines + ensembles), evaluation (MAE, RMSE, R2), forecasting."""
import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestRegressor,
                              StackingRegressor, VotingRegressor)
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import add_features
from .events import apply_scenarios

SIMPLE_FEATURE = ["freight_rate"]
TARGET = "cargo_demand"
SIMPLE_NAME = "Simple Linear Regression"
DEFAULT_FORECAST_MODEL = "Stacking Ensemble"


def split(df: pd.DataFrame, test_size: float = 0.2):
    """Chronological split: learn from the past, test on the most recent records."""
    n_test = max(1, int(len(df) * test_size))
    return df.iloc[:-n_test], df.iloc[-n_test:]


def _metrics(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


def build_models():
    """All models that use the full feature set. Order = order shown in the app."""
    base = {
        "Multiple Linear Regression": LinearRegression(),
        "Ridge Regression": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                               n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                       max_depth=3, subsample=0.8, random_state=42),
    }
    members = list(base.items())
    # Voting: plain average of the four models.
    base["Voting Ensemble"] = VotingRegressor(members)
    # Stacking: a Ridge meta-model learns how much to trust each base model.
    # (KFold without shuffling keeps blocks contiguous in time; sklearn's stacking
    #  rejects TimeSeriesSplit because it is not a partition of the data.)
    base["Stacking Ensemble"] = StackingRegressor(
        estimators=members, final_estimator=RidgeCV(), cv=KFold(5, shuffle=False))
    return base


def train_models(train, test, routes):
    Xtr, Xte = add_features(train, routes), add_features(test, routes)
    ytr, yte = train[TARGET], test[TARGET]

    models, preds = {}, {}
    simple = LinearRegression().fit(Xtr[SIMPLE_FEATURE], ytr)
    preds[SIMPLE_NAME] = simple.predict(Xte[SIMPLE_FEATURE])
    for name, m in build_models().items():
        models[name] = m.fit(Xtr, ytr)
        preds[name] = models[name].predict(Xte)

    metrics = pd.DataFrame({n: _metrics(yte, p) for n, p in preds.items()}).T
    resid_std = {n: float(np.std(yte - p)) for n, p in preds.items()}

    cols = list(Xtr.columns)
    importance = pd.DataFrame({
        "Random Forest": models["Random Forest"].feature_importances_,
        "Gradient Boosting": models["Gradient Boosting"].feature_importances_,
    }, index=cols).sort_values("Random Forest", ascending=False)

    stack = models["Stacking Ensemble"]
    weights = pd.Series(stack.final_estimator_.coef_, index=[n for n, _ in stack.estimators],
                        name="weight")

    return dict(models=models, simple=simple, routes=routes, features=cols,
                metrics=metrics, preds=preds, resid_std=resid_std,
                importance=importance, stack_weights=weights,
                coefs=pd.Series(models["Multiple Linear Regression"].coef_, index=cols,
                                name="coefficient"))


def recent_factors(hist, route, weeks=8):
    h = hist[hist.route == route].tail(weeks)
    return {c: float(h[c].mean()) for c in ["freight_rate", "vessel_availability", "fuel_price"]}


def make_future(hist, route, horizon, factors):
    dates = pd.date_range(hist["date"].max() + pd.Timedelta(weeks=1), periods=horizon, freq="W")
    fut = pd.DataFrame({"date": dates, "route": route, "disruption_index": 0.0})
    for k, v in factors.items():
        fut[k] = v
    return fut


def forecast(res, hist, route, horizon, factors, scenario=None, model_name=DEFAULT_FORECAST_MODEL):
    fut = make_future(hist, route, horizon, factors)
    unc = np.ones(horizon)
    if scenario:
        fut, unc = apply_scenarios(fut, **scenario)
    X = add_features(fut, res["routes"])[res["features"]]
    pred = np.clip(res["models"][model_name].predict(X), 0, None)
    band = 1.96 * res["resid_std"][model_name] * unc * np.sqrt(1 + np.arange(horizon) / 26)
    return fut.assign(forecast=pred, lower=np.clip(pred - band, 0, None), upper=pred + band)
