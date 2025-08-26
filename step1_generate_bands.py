import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from model_utils import simulate_amortization

def build_bands_to_excel(N0, K, T, pp_rates, filename="bands_output.xlsx"):
    profiles = [simulate_amortization(N0, K, T, pp) for pp in pp_rates]
    profiles = np.array(profiles) / N0 * 100  # Normalize to % of N0

    time = np.arange(0, T + 0.5, 0.5)
    df = pd.DataFrame({'Time': time})
    df['Upper_Band'] = profiles.max(axis=0)
    df['Lower_Band'] = profiles.min(axis=0)

    for i, rate in enumerate(pp_rates):
        df[f'PP_{rate:.2%}'] = profiles[i]

    df.to_excel(filename, index=False)
    print(f"Bands saved to {filename}")
    return df

def plot_bands(df, pp_rates, K, title="Amortization Bands", filename="plot.png"):
    plt.figure(figsize=(8, 5))
    plt.fill_between(df['Time'], df['Lower_Band'], df['Upper_Band'], color='lightgray', alpha=0.5, label='Band Range')
    plt.plot(df['Time'], df['Upper_Band'], '--', color='red', label='Upper Band')
    plt.plot(df['Time'], df['Lower_Band'], '--', color='green', label='Lower Band')

    colors = plt.cm.tab10.colors
    line_styles = ['--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 5)), (0, (1, 1))]
    for i, rate in enumerate(pp_rates):
        plt.plot(df['Time'], df[f'PP_{rate:.2%}'], linestyle=line_styles[i % len(line_styles)],
                 color=colors[i % len(colors)], label=f'Prepay = {rate:.0%}')

    plt.title(title)
    plt.xlabel("Years")
    plt.ylabel("Notional (%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

if __name__ == "__main__":
    df_input = pd.read_excel("input/loan_definitions.xlsx")
    pp_rates = [0.01, 0.03, 0.05, 0.07, 0.10]

    for _, row in df_input[df_input["TO_DO"]].iterrows():
        N0 = row["Notional"]
        K = row["Coupon (%)"] / 100
        T = row["Maturity_Years"]
        loan_id = str(row['Loan_ID']).replace("/", "_")

        out_xlsx = os.path.join("output", f"bands_{loan_id}.xlsx")
        out_plot = out_xlsx.replace(".xlsx", ".png")

        df_band = build_bands_to_excel(N0, K, T, pp_rates, out_xlsx)
        plot_bands(df_band, pp_rates, K, filename=out_plot)


# In[ ]:




