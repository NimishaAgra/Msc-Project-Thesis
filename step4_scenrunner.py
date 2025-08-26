#!/usr/bin/env python
# coding: utf-8

# In[3]:


import numpy as np
import pandas as pd
from itertools import product
from step2_jamshidian_swaption import jamshidian_schedule_builder
import json
import os
from datetime import datetime

# -----------------------
# Hull-White Short Rate Simulation (Euler discretization)
# -----------------------
def simulate_hull_white_paths(a, sigma, r0, T, n_paths, dt):
    n_steps = int(T / dt)
    r = np.zeros((n_paths, n_steps + 1))
    r[:, 0] = r0
    for t in range(1, n_steps + 1):
        dr = a * (0.03 - r[:, t - 1]) * dt + sigma * np.sqrt(dt) * np.random.randn(n_paths)
        r[:, t] = r[:, t - 1] + dr
    return r, np.linspace(0, T, n_steps + 1)

# -----------------------
# LSM Swaption Pricing
# -----------------------
def price_swaption_lsm(cashflows, a, sigma, r0, n_paths=5000, dt=0.25):
    T = max(cf['expiry'] for cf in cashflows)
    r_paths, time_grid = simulate_hull_white_paths(a, sigma, r0, T, n_paths, dt)
    n_steps = len(time_grid)
    V = np.zeros((n_paths, n_steps))
    cf_matrix = np.zeros((n_paths, n_steps))

    for cf in cashflows:
        i = int(cf['expiry'] / dt)
        payoff = np.maximum(cf['P_S'] - cf['strike'] * cf['P_T'], 0)
        cf_matrix[:, i] += cf['notional'] * payoff

    V[:, -1] = cf_matrix[:, -1]

    for t in reversed(range(n_steps - 1)):
        itm = cf_matrix[:, t] > 0
        if np.sum(itm) == 0:
            V[:, t] = V[:, t + 1] * np.exp(-r_paths[:, t] * dt)
            continue
        X = r_paths[itm, t]
        Y = V[itm, t + 1] * np.exp(-r_paths[itm, t] * dt)
        A = np.vstack([np.ones_like(X), X, X**2]).T
        coeffs = np.linalg.lstsq(A, Y, rcond=None)[0]
        continuation = coeffs[0] + coeffs[1] * X + coeffs[2] * X**2
        exercise = cf_matrix[itm, t]
        V[itm, t] = np.maximum(exercise, continuation)
        V[~itm, t] = V[~itm, t + 1] * np.exp(-r_paths[~itm, t] * dt)

    return np.mean(V[:, 0])

# -----------------------
# Cashflow Generator
# -----------------------
def get_cashflows(prepayment, maturity, forward_rate):
    time_grid = list(range(1, maturity + 1))
    upper_band = [0.03 + prepayment for _ in time_grid]
    lower_band = [0.01 for _ in time_grid]
    schedule_matrix = jamshidian_schedule_builder(time_grid, upper_band, lower_band)
    cashflows = []

    for idx, row in enumerate(schedule_matrix):
        for j, value in enumerate(row):
            if value > 0:
                expiry = time_grid[idx]
                maturity_date = time_grid[j]
                notional = value
                strike = forward_rate
                P_T = np.exp(-forward_rate * expiry)
                P_S = np.exp(-forward_rate * maturity_date)
                cashflows.append({
                    'expiry': expiry,
                    'maturity': maturity_date,
                    'strike': strike,
                    'notional': notional,
                    'P_T': P_T,
                    'P_S': P_S
                })
    return cashflows

# -----------------------
# Market Feature Extractors
# -----------------------
def get_forward_rate(curves_df, date, expiry, tenor):
    row = curves_df[curves_df["DATES"] == date]
    if row.empty:
        return 0.02

    def fetch_rate(t):
        label = f"{int(t)}Y" if t.is_integer() else f"{int(t * 12)}M"
        return float(row[label].values[0]) if label in row.columns else 0.02

    r1 = fetch_rate(expiry)
    r2 = fetch_rate(expiry + tenor)
    P1 = np.exp(-r1 * expiry)
    P2 = np.exp(-r2 * (expiry + tenor))
    fwd = (P1 / P2 - 1) / tenor
    return fwd

def get_zero_rates(curves_df, date, tenors=[1, 5, 10, 20, 30]):
    row = curves_df[curves_df["DATES"] == date]
    if row.empty:
        return {f"ZeroRate_{t}Y": np.nan for t in tenors}
    rates = {}
    for t in tenors:
        label = f"{t}Y"
        rates[f"ZeroRate_{t}Y"] = float(row[label].values[0]) if label in row.columns else np.nan
    return rates


def parse_swaptions_data(filepath):
    raw_df = pd.read_excel(filepath, sheet_name="SWAPTIONS_DATA", header=None)
    maturities = raw_df.iloc[1, 1:].tolist()
    expiries = raw_df.iloc[2:, 0].tolist()
    data = raw_df.iloc[2:, 1:]
    data.columns = maturities
    data.index = expiries
    long_df = data.reset_index().melt(id_vars='index', var_name="Maturity", value_name="ATM_Surface_Value")
    long_df = long_df.rename(columns={"index": "Expiry"})
    return long_df

def get_market_swaption_surface_value(atm_surface_df, ref_date, maturity):
    atm_surface_df["Expiry"] = pd.to_datetime(atm_surface_df["Expiry"], errors='coerce').dt.normalize()
    ref_date = pd.to_datetime(ref_date).normalize()
    maturity_str = f"{maturity}Y"

    # Filter surface for the maturity first
    df_maturity = atm_surface_df[atm_surface_df["Maturity"] == maturity_str]
    if df_maturity.empty:
        return np.nan  # No data for this maturity

    # Find closest expiry date to ref_date
    expiry_diffs = (df_maturity["Expiry"] - ref_date).abs()
    closest_idx = expiry_diffs.idxmin()
    closest_expiry = df_maturity.loc[closest_idx, "Expiry"]

    # Get the value at the closest expiry date and maturity
    row = df_maturity[df_maturity["Expiry"] == closest_expiry]
    if not row.empty:
        return float(row["ATM_Surface_Value"].values[0])
    return np.nan


# -----------------------
# Load Inputs
# -----------------------
with open("output/hw_parameters.json") as f:
    hw_params = json.load(f)

base_a = hw_params["a"]
base_sigma = hw_params["sigma"]
base_r0 = 0.02

curves_df = pd.read_excel("input/dati_swaptions_v12.xlsx", sheet_name="CURVES")
atm_surface_df = parse_swaptions_data("input/dati_swaptions_v12.xlsx")

curves_df["DATES"] = pd.to_datetime(curves_df["DATES"])
reference_dates = curves_df["DATES"].dropna().unique()

prepayments = [0.01, 0.03, 0.05, 0.08, 0.10]
maturities = [5, 7, 10, 15, 20, 30]
rate_shifts = [0.0, 0.01, -0.005]
vol_shifts = [0.0, 0.10, -0.05]

# -----------------------
# Run Scenario Grid
# -----------------------
results = []
total = len(reference_dates) * len(prepayments) * len(maturities) * len(rate_shifts) * len(vol_shifts)
counter = 0

for ref_date in reference_dates:
    print(f"🔄 Processing reference date: {pd.to_datetime(ref_date).strftime('%Y-%m-%d')}")

    for pp, mat, r_shift, v_shift in product(prepayments, maturities, rate_shifts, vol_shifts):
        a = base_a
        sigma = base_sigma * (1 + v_shift)
        r0 = base_r0 + r_shift
        expiry = 1
        tenor = mat - expiry

        try:
            fwd_rate = get_forward_rate(curves_df, pd.to_datetime(ref_date), expiry, tenor)
            zero_rates = get_zero_rates(curves_df, pd.to_datetime(ref_date))
            atm_surface_value = get_market_swaption_surface_value(atm_surface_df, ref_date, mat)
            cashflows = get_cashflows(pp, mat, fwd_rate)
            if not cashflows:
                raise ValueError("No cashflows generated")
            price = price_swaption_lsm(cashflows, a, sigma, r0)
        except Exception as e:
            print(f"Error: ref_date={ref_date}, pp={pp}, mat={mat}, r_shift={r_shift}, v_shift={v_shift}: {e}")
            price = np.nan
            zero_rates = get_zero_rates(curves_df, pd.to_datetime(ref_date))
            atm_surface_value = np.nan

        results.append({
            "Reference_Date": pd.to_datetime(ref_date).strftime("%Y-%m-%d"),
            "Prepayment": pp,
            "Maturity": mat,
            "Rate_Shift": r_shift,
            "Vol_Shift": v_shift,
            "Forward_Strike": fwd_rate,
            "ATM_Surface_Value": atm_surface_value,
            **zero_rates,
            "Swaption_Value": price
        })

        counter += 1
        if counter % 50 == 0:
            print(f"{counter}/{total} scenarios completed...")

# -----------------------
# Save Final CSV
# -----------------------
os.makedirs("output", exist_ok=True)
df = pd.DataFrame(results)
df.to_csv("output/scenario_swaption_prices_with_dates.csv", index=False)
print("✅ All scenarios complete. Results saved to 'output/scenario_swaption_prices_with_dates.csv'")


# In[8]:


atm_surface_df.head(10)

