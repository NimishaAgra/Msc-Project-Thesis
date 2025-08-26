import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.stats import norm

# Simulates the amortization schedule of a loan under a constant prepayment rate
def simulate_amortization(N0, K, T, pp_rate, freq=2):
    n_periods = int(T * freq)         # Total number of periods
    dt = 1 / freq                     # Time step (e.g., 0.5 for semiannual)
    r = K / freq                      # Periodic interest rate
    notional = np.zeros(n_periods + 1)  # Array to hold outstanding notional at each time
    notional[0] = N0                  # Initial notional
    # Fixed periodic payment formula for amortizing loan
    payment = N0 * r / (1 - (1 + r)**(-n_periods))
    
    # Iterate over each time period to simulate amortization
    for t in range(1, n_periods + 1):
        interest = notional[t-1] * r
        principal = payment - interest
        prepay = notional[t-1] * pp_rate * dt
        notional[t] = notional[t-1] - principal - prepay
        if notional[t] < 0:
            notional[t] = 0  # Ensure no negative notional
    
    return notional

# Constructs Jamshidian decomposition schedule between upper and lower bands
def jamshidian_schedule_builder(dates, upperB, lowerB):
    n = len(dates)

    # Step 1: Create intermediate amortization difference matrix
    a = [[0.0 for _ in range(n - 1)] for _ in range(n - 1)]
    for c in range(n - 1):
        for r in range(c + 1):
            x = upperB[c] - lowerB[r]
            a[r][c] = max(x, 0.0)

    # Step 2: Decompose into B matrix representing cashflow "blocks"
    B = [[0.0 for _ in range(n)] for _ in range(n - 1)]

    for r in range(n - 1):
        if r == 0:
            B[r][n - 1] = a[r][n - 2]
        else:
            B[r][n - 1] = a[r][n - 2] - a[r - 1][n - 2]

    for c in range(n - 1):
        for r in range(c):
            if r == 0:
                B[r][c] = a[r][c - 1] - a[r][c]
            else:
                B[r][c] = a[r][c - 1] - a[r][c] - a[r - 1][c - 1] + a[r - 1][c]

    return B

# Prices a swaption under the 1-factor Hull-White (HW1) model using Black's formula
def hw1_price(alpha, sigma, P0T, K, T):
    # Validate inputs
    if T <= 0 or P0T <= 0:
        return 0.0

    # Approximate the annuity as duration * discount factor
    annuity = T * P0T
    if annuity <= 0:
        annuity = 1e-6  # Avoid divide-by-zero

    # Calculate forward swap rate
    forward = (1 - P0T) / annuity
    if forward <= 0 or K <= 0:
        return 0.0

    # Calculate volatility-adjusted terms
    vol_sqrt = sigma * np.sqrt(T)
    if vol_sqrt < 1e-8:
        return max(annuity * (forward - K), 0.0)  # No volatility case

    d1 = (np.log(forward / K) + 0.5 * sigma**2 * T) / vol_sqrt
    d2 = d1 - vol_sqrt

    # Black's formula for payer swaption
    price = annuity * (forward * norm.cdf(d1) - K * norm.cdf(d2))
    return price

# Simulates short rate paths under the Hull-White model
def simulate_hw_paths(a, sigma, r0, T, dt, n_paths, seed=None):
    if seed is not None:
        np.random.seed(seed)  # For reproducibility

    n_steps = int(T / dt)  # Number of time steps
    times = np.linspace(0, T, n_steps + 1)  # Time grid
    r = np.zeros((n_paths, n_steps + 1))   # Rate paths
    r[:, 0] = r0  # Initial short rate

    # Simulate each time step using Euler discretization of HW model
    for i in range(1, n_steps + 1):
        z = np.random.normal(0, 1, n_paths)  # Standard normal random variables
        dr = -a * r[:, i - 1] * dt + sigma * np.sqrt(dt) * z  # Mean-reversion + volatility
        r[:, i] = r[:, i - 1] + dr  # Update rates

    return times, r

# Computes discount factors from simulated short rate paths
def discount_factors(r_paths, dt):
    """Computes discount factors from short rate paths."""
    return np.exp(-np.cumsum(r_paths * dt, axis=1))  # DF = exp(-∫r dt)

# Computes the value of a fixed-rate swap from each rate path
def compute_swap_value(rates, payment_times, fixed_rate, dt):
    """Compute swap PV per path at each time t."""
    n_paths, n_steps = rates.shape
    values = np.zeros_like(rates)

    # For each time t, compute the present value of remaining payments
    for t in range(n_steps):
        for pt in payment_times:
            if pt >= t:
                # Discount factor from time t to payment time pt
                df = np.exp(-np.sum(rates[:, t:pt+1], axis=1) * dt)
                values[:, t] += fixed_rate * dt * df  # Add fixed leg payment PV

    return values
