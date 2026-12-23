"""Unforeseen-event scenarios (war, natural calamity, pandemic ...).

Each preset describes how an event shocks the model's input factors at full intensity.
The regression model then converts the shocked factors into a demand forecast, and the
uncertainty band is widened while the event is active.
"""
import numpy as np

PRESETS = {
    "War / armed conflict (route closure)": dict(rate_up=0.60, vessel_down=0.15, fuel_up=0.25, disruption=0.60),
    "Natural calamity (cyclone / flood / port closure)": dict(rate_up=0.30, vessel_down=0.20, fuel_up=0.00, disruption=0.50),
    "Pandemic / lockdown": dict(rate_up=0.50, vessel_down=0.25, fuel_up=-0.20, disruption=0.80),
    "Port strike / labour unrest": dict(rate_up=0.25, vessel_down=0.10, fuel_up=0.00, disruption=0.30),
    "Sanctions / trade embargo": dict(rate_up=0.35, vessel_down=0.10, fuel_up=0.15, disruption=0.50),
    "Fuel price shock": dict(rate_up=0.20, vessel_down=0.00, fuel_up=0.50, disruption=0.20),
}


def apply_scenarios(fut, events, start_week=0, duration=8, severity=1.0):
    """Shock future factor values. Returns (shocked_df, uncertainty_multiplier_array)."""
    out = fut.copy().reset_index(drop=True)
    n = len(out)
    unc = np.ones(n)
    for i in range(n):
        if start_week <= i < start_week + duration:
            # impact starts at full strength and fades as the world adapts
            intensity = severity * max(0.0, 1 - (i - start_week) / (duration * 1.5))
            dis = 0.0
            for name in events:
                p = PRESETS[name]
                out.loc[i, "freight_rate"] *= 1 + p["rate_up"] * intensity
                out.loc[i, "vessel_availability"] *= 1 - p["vessel_down"] * intensity
                out.loc[i, "fuel_price"] *= 1 + p["fuel_up"] * intensity
                dis += p["disruption"] * intensity
            out.loc[i, "disruption_index"] = min(1.0, dis)
            unc[i] = 1 + 2.0 * min(1.0, dis)
    return out, unc