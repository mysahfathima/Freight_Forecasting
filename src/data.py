"""Dataset creation (synthetic demo data or user CSV) and preprocessing."""
import numpy as np
import pandas as pd

# route: (base demand in kt/week, base freight rate in $/t)
ROUTES = {
    "Australia-China": (220, 38),
    "Brazil-China": (260, 52),
    "India-Japan": (150, 30),
    "Indonesia-India": (180, 22),
}
# (start date, duration in weeks, severity 0-1): COVID, Ukraine war, Red Sea crisis, port strike
HIST_EVENTS = [("2020-03-01", 30, 0.8), ("2021-08-01", 6, 0.3),
               ("2022-03-01", 20, 0.5), ("2023-12-01", 25, 0.4)]

REQUIRED = ["date", "route", "freight_rate", "vessel_availability", "cargo_demand"]
NUMERIC = ["freight_rate", "vessel_availability", "fuel_price", "disruption_index", "cargo_demand"]


def generate_data(weeks: int = 400, seed: int = 42) -> pd.DataFrame:
    """Synthetic weekly shipping records, including past disruption episodes."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-06", periods=weeks, freq="W")
    t = np.arange(weeks)
    disr = np.zeros(weeks)
    for start, dur, sev in HIST_EVENTS:
        i = int(dates.searchsorted(pd.Timestamp(start)))
        for k in range(dur):
            if i + k < weeks:
                disr[i + k] = max(disr[i + k], sev * np.exp(-k / (dur / 1.5)))
    fuel = 70 + 15 * np.sin(t / 40) + rng.normal(0, 3, weeks)
    season = np.sin(2 * np.pi * t / 52)
    parts = []
    for route, (base, r0) in ROUTES.items():
        vessels = 100 + 10 * np.cos(2 * np.pi * t / 52 + 1) - 30 * disr + rng.normal(0, 3, weeks)
        rate = r0 * (1 + 0.10 * season + 0.004 * (fuel - 70) + 0.9 * disr) + rng.normal(0, 0.02 * r0, weeks)
        demand = (base * (1 + 0.12 * season) - 1.5 * (rate - r0) + 0.6 * (vessels - 100)
                  - 0.45 * base * disr + rng.normal(0, 0.02 * base, weeks))
        parts.append(pd.DataFrame({
            "date": dates, "route": route, "freight_rate": rate.round(2),
            "vessel_availability": vessels.round(1), "fuel_price": fuel.round(2),
            "disruption_index": disr.round(3), "cargo_demand": demand.round(1)}))
    return pd.concat(parts).sort_values(["date", "route"]).reset_index(drop=True)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, type-convert, de-duplicate, sort and fill gaps."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    if "fuel_price" not in df:
        df["fuel_price"] = 70.0
    if "disruption_index" not in df:
        df["disruption_index"] = 0.0
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(["date", "route"]).sort_values(["date", "route"])
    df[NUMERIC] = df.groupby("route")[NUMERIC].transform(lambda s: s.interpolate().bfill().ffill())
    df = df.dropna(subset=NUMERIC)
    df["disruption_index"] = df["disruption_index"].clip(0, 1)
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame, routes: list) -> pd.DataFrame:
    """Model input columns (the 'factors'). Target cargo_demand is NOT included."""
    X = df[["freight_rate", "vessel_availability", "fuel_price", "disruption_index"]].copy()
    m = df["date"].dt.month
    X["month_sin"] = np.sin(2 * np.pi * m / 12)
    X["month_cos"] = np.cos(2 * np.pi * m / 12)
    for r in routes[1:]:
        X["route_" + r] = (df["route"] == r).astype(float)
    return X