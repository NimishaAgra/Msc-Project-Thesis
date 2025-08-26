#!/usr/bin/env python
# coding: utf-8

# In[4]:


# step3_calibrate.py

import pandas as pd
import numpy as np
import json
from scipy.optimize import minimize
from scipy.stats import norm
import os

# ---------------------------
# Hull-White swaption pricing function
# ---------------------------
def hull_white_swaption_price(a, sigma, expiry, tenor, strike, P0T):
    """
    Computes the swaption price using the Hull-White model (analytical approximation).
    """
    forward_rate = -np.log(P0T) / expiry  # Derive the forward rate from discount factor
    annuity = tenor * P0T  # Annuity factor for the swap
    sigma_p = sigma * np.sqrt((1 - np.exp(-2 * a * expiry)) / (2 * a))  # Adjusted volatility
    d1 = (forward_rate - strike) / sigma_p  # Black-like formula
    return annuity * sigma_p * norm.pdf(d1)  # Price based on normal distribution

# ---------------------------
# Objective function for calibration
# ---------------------------
def objective(params, df):
    """
    Computes the total squared error between market prices and model prices.
    """
    a, sigma = params
    total_error = 0.0
    for _, row in df.iterrows():
        expiry, tenor, strike, P0T, market_price = row[['Expiry', 'Tenor', 'Strike', 'P0T', 'Market_Price']]
        model_price = hull_white_swaption_price(a, sigma, expiry, tenor, strike, P0T)
        total_error += (model_price - market_price) ** 2
    return total_error

# ---------------------------
# Calibration function
# ---------------------------
def calibrate_hull_white(df, bounds, initial_guess):
    """
    Calibrates Hull-White model parameters using market data.
    """
    result = minimize(objective, initial_guess, args=(df,), bounds=bounds)
    a_opt, sigma_opt = result.x
    return a_opt, sigma_opt

# ---------------------------
# Tenor parsing helper
# ---------------------------
def parse_tenor(tenor_str):
    """
    Converts tenor strings like '3M' or '1Y' into a float (in years).
    """
    if tenor_str.endswith("Y"):
        return float(tenor_str[:-1])
    elif tenor_str.endswith("M"):
        return float(tenor_str[:-1]) / 12
    else:
        raise ValueError(f"Unknown tenor format: {tenor_str}")

# ---------------------------
# Load and process input data
# ---------------------------
def prepare_data():
    """
    Loads and prepares data from Excel, including prices, shifts, and discount factors.
    """
    xls = pd.ExcelFile("input/dati_swaptions_v12.xlsx")

    # Read required sheets
    prices_raw = xls.parse("SWAPTIONS_DATA", header=None)
    shifts_raw = xls.parse("SHIFT_DATA_1", header=None)
    curves = xls.parse("CURVES")
    mdl = xls.parse("MDL_DATA")

    # Extract expiry and tenor labels
    maturity_labels = prices_raw.iloc[0, 1:].values
    expiry_labels = prices_raw.iloc[1, 1:].values
    date_index = prices_raw.iloc[2:, 0]

    # Parse price data into long format
    price_data = []
    for i in range(2, prices_raw.shape[0]):
        row = prices_raw.iloc[i]
        try:
            date = pd.to_datetime(row[0])
        except:
            continue  # skip rows that don’t have valid dates
    
    for j in range(1, prices_raw.shape[1]):
        try:
            market_price = float(row[j])
            expiry = parse_tenor(expiry_labels[j - 1])
            tenor = parse_tenor(maturity_labels[j - 1])
            price_data.append([date, expiry, tenor, market_price])
        except:
            continue  # skip invalid or missing cells

    df_prices = pd.DataFrame(price_data, columns=["Date", "Expiry", "Tenor", "Market_Price"])

    # Parse shift data
    shift_data = []
    for i in range(2, shifts_raw.shape[0]):
        row = shifts_raw.iloc[i]
        try:
            date = pd.to_datetime(row[0])
        except:
            continue  # Skip rows with invalid date
    
    for j in range(1, shifts_raw.shape[1]):
        try:
            shift = float(row[j])
            expiry = parse_tenor(expiry_labels[j - 1])
            tenor = parse_tenor(maturity_labels[j - 1])
            shift_data.append([date, expiry, tenor, shift])
        except:
            continue  # Skip bad cell values

    df_shifts = pd.DataFrame(shift_data, columns=["Date", "Expiry", "Tenor", "Shift_bps"])

    # Merge price and shift data
    df = pd.merge(df_prices, df_shifts, on=["Date", "Expiry", "Tenor"], how="left")

    # Build curve map for discount factors
    curve_map = {}
    for _, row in curves.iterrows():
        date = pd.to_datetime(row['DATES'])
        for col in curves.columns[1:]:
            t = parse_tenor(col)
            curve_map[(date, t)] = row[col]

    # Compute discount factor and adjusted strike
    df["P0T"] = df.apply(lambda row: np.exp(-curve_map.get((row["Date"], row["Tenor"]), 0) * row["Tenor"]), axis=1)
    df["Strike"] = df["Market_Price"] + df["Shift_bps"] / 10000  # Adjust market price to compute strike

    # Remove rows with missing critical values
    df = df.dropna(subset=["P0T", "Strike", "Market_Price"])

    return df, mdl

# ---------------------------
# Extract initial values and bounds for optimization
# ---------------------------
def extract_bounds(mdl):
    """
    Extracts initial guesses and bounds for parameters from model configuration.
    """
    a_row = mdl[(mdl["PRM_NAME"].str.lower() == "a")]
    sigma_row = mdl[(mdl["PRM_NAME"].str.lower() == "sigma")]

    def get_vals(df, default):
        return df["X0"].values[0], df["MIN"].values[0], df["MAX"].values[0] if not df.empty else default

    a0, a_min, a_max = get_vals(a_row, (0.03, 0.001, 1.0))
    s0, s_min, s_max = get_vals(sigma_row, (0.01, 0.0001, 0.1))

    return [a0, s0], [(a_min, a_max), (s_min, s_max)]

# ---------------------------
# Main execution
# ---------------------------
if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)  # Ensure output directory exists

    # Load and prepare data
    df, mdl = prepare_data()

    # Extract initial guesses and bounds from MDL
    initial_guess, bounds = extract_bounds(mdl)

    # Perform calibration
    a, sigma = calibrate_hull_white(df, bounds, initial_guess)

    print(f"Calibrated Hull-White parameters:\na = {a:.6f}, sigma = {sigma:.6f}")

    # Save results to JSON and Excel
    with open("output/hw_parameters.json", "w") as f:
        json.dump({"a": a, "sigma": sigma}, f, indent=4)

    pd.DataFrame([{"a": a, "sigma": sigma}]).to_excel("output/hw_parameters.xlsx", index=False)

    print("Saved parameters to output/hw_parameters.json and output/hw_parameters.xlsx")

