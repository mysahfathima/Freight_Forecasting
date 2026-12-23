"""Intelligent Freight Forecasting Model - Streamlit app.  Run: streamlit run app.py"""
import math
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data import generate_data, preprocess, add_features
from src.events import PRESETS
from src.models import (split, train_models, forecast, recent_factors, TARGET,
                        SIMPLE_NAME, DEFAULT_FORECAST_MODEL)

st.set_page_config(page_title="Freight Forecasting", layout="wide")
st.title("🚢 Intelligent Freight Forecasting Model")
st.caption("Optimized vesxsel chartering & bulk cargo procurement | SIH26006")

# ---------------- Sidebar: data + split ----------------
with st.sidebar:
    st.header("1. Data")
    source = st.radio("Source", ["Demo (synthetic) data", "Upload CSV"])
    st.caption("CSV columns: date, route, freight_rate, vessel_availability, cargo_demand "
               "(optional: fuel_price, disruption_index)")
    raw = None
    if source == "Upload CSV":
        f = st.file_uploader("CSV file", type="csv")
        if f:
            raw = pd.read_csv(f)
    else:
        raw = st.cache_data(generate_data)()
    test_pct = st.slider("Testing data %", 10, 40, 20, 5)

if raw is None:
    st.info("Upload a CSV to begin.")
    st.stop()
try:
    df = preprocess(raw)
except ValueError as e:
    st.error(str(e))
    st.stop()

routes = sorted(df["route"].unique())
train, test = split(df, test_pct / 100)


@st.cache_data(show_spinner="Training models (linear, Random Forest, Gradient Boosting, ensembles)...")
def get_results(train, test, routes):
    return train_models(train, test, routes)   # cached: reruns only when data / split changes


res = get_results(train, test, routes)

tab1, tab2, tab3 = st.tabs(["📊 Dataset", "🧪 Train & Evaluate", "🔮 Forecast & Disruptions"])

# ---------------- Tab 1 ----------------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total records", len(df))
    c2.metric("Training records", len(train))
    c3.metric("Testing records", len(test))
    st.dataframe(df.tail(20), use_container_width=True)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for r in routes:
        d = df[df.route == r]
        ax.plot(d["date"], d[TARGET], label=r, lw=1)
    ax.set_ylabel("Cargo demand"); ax.legend(fontsize=7); ax.set_title("Historical demand by route")
    st.pyplot(fig)

# ---------------- Tab 2 ----------------
with tab2:
    st.subheader("Model comparison on the same test data")
    metrics = res["metrics"].sort_values("RMSE")
    st.dataframe(metrics.style.format("{:.3f}")
                 .highlight_min(subset=["MAE", "RMSE"], color="#c8e6c9")
                 .highlight_max(subset=["R2"], color="#c8e6c9"), use_container_width=True)
    st.caption("Lower MAE / RMSE is better. R² closer to 1 is better. Green = best in column.")
    r = st.selectbox("Route to plot", routes, key="plot_route")
    chosen = st.multiselect("Models to plot", list(res["preds"]),
                            default=["Multiple Linear Regression", "Random Forest", DEFAULT_FORECAST_MODEL])
    m = (test.route == r).values
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(test["date"][m], test[TARGET][m], label="Actual", color="black", lw=1.8)
    for name in chosen:
        ax.plot(test["date"][m], res["preds"][name][m], label=name, lw=1.1,
                ls="--" if name == SIMPLE_NAME else "-")
    ax.legend(fontsize=7); ax.set_ylabel("Cargo demand")
    st.pyplot(fig)

    st.subheader("What the models learned")
    c1, c2 = st.columns(2)
    c1.markdown("**Feature importance (tree models)**")
    c1.bar_chart(res["importance"])
    c2.markdown("**Stacking ensemble: weight given to each base model**")
    c2.dataframe(res["stack_weights"].to_frame(), use_container_width=True)
    with st.expander("Multiple linear regression coefficients"):
        st.dataframe(res["coefs"].to_frame(), use_container_width=True)

# ---------------- Tab 3 ----------------
with tab3:
    st.subheader("Forecast future freight demand")
    a, b = st.columns(2)
    route = a.selectbox("Route", routes)
    horizon = b.slider("Forecast horizon (weeks)", 4, 52, 26)
    base = recent_factors(df, route)
    st.markdown("**Input factor values** (defaults = last 8 weeks; edit to test your own). "
                "Do not enter demand - the model predicts it.")
    k1, k2, k3 = st.columns(3)
    factors = {
        "freight_rate": k1.number_input("Freight rate ($/t)", value=round(base["freight_rate"], 2)),
        "vessel_availability": k2.number_input("Vessel availability", value=round(base["vessel_availability"], 1)),
        "fuel_price": k3.number_input("Fuel price", value=round(base["fuel_price"], 2)),
    }

    st.markdown("### ⚠️ Unforeseen event scenario")
    events = st.multiselect("Events (combine several if needed)", list(PRESETS))
    scenario = None
    if events:
        e1, e2, e3 = st.columns(3)
        start = e1.slider("Starts in week", 0, horizon - 1, 2)
        dur = e2.slider("Duration (weeks)", 1, horizon, min(8, horizon))
        sev = e3.slider("Severity", 0.1, 1.0, 0.7, 0.05)
        scenario = dict(events=events, start_week=start, duration=dur, severity=sev)

    names = list(res["models"])
    best = res["metrics"].loc[names, "RMSE"].idxmin()
    model_name = st.selectbox("Forecast model", names, index=names.index(DEFAULT_FORECAST_MODEL),
                              help=f"Best on test data (lowest RMSE): {best}")
    base_fc = forecast(res, df, route, horizon, factors, model_name=model_name)
    fc = (forecast(res, df, route, horizon, factors, scenario, model_name=model_name)
          if scenario else base_fc)

    hist = df[df.route == route].tail(52)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(hist["date"], hist[TARGET], color="black", label="History")
    ax.plot(base_fc["date"], base_fc["forecast"], color="tab:blue", label="Baseline forecast")
    if scenario:
        ax.plot(fc["date"], fc["forecast"], color="tab:red", label="With disruption")
    ax.fill_between(fc["date"], fc["lower"], fc["upper"], color="tab:red" if scenario else "tab:blue",
                    alpha=0.15, label="95% range")
    ax.set_ylabel("Cargo demand"); ax.legend()
    st.pyplot(fig)

    tot_b, tot_s = base_fc["forecast"].sum(), fc["forecast"].sum()
    m1, m2, m3 = st.columns(3)
    m1.metric("Baseline total demand", f"{tot_b:,.0f}")
    m2.metric("Scenario total demand", f"{tot_s:,.0f}", f"{(tot_s - tot_b) / tot_b * 100:+.1f}%")
    m3.metric("Avg freight rate (scenario)", f"{fc['freight_rate'].mean():.1f}",
              f"{(fc['freight_rate'].mean() / base_fc['freight_rate'].mean() - 1) * 100:+.1f}%")

    st.markdown("### Chartering & procurement guidance")
    cap = st.number_input("Cargo capacity per vessel per week (same unit as demand)", value=25.0, min_value=1.0)
    core = math.ceil(fc["lower"].quantile(0.5) / cap)          # steady need -> time charter
    peak = math.ceil(fc["upper"].max() / cap)                  # worst-case need
    st.success(f"**Time-charter (secure) ≈ {core} vessels** for the steady base load. "
               f"**Keep ≈ {max(peak - core, 0)} more vessels on spot / flexible options** to cover the upper range.")
    if scenario:
        st.warning("Disruption active: favour shorter contracts, split bulk procurement across suppliers/ports, "
                   "and hold buffer stock - uncertainty is higher than normal.")
    st.download_button("Download forecast CSV", fc.to_csv(index=False), "forecast.csv")