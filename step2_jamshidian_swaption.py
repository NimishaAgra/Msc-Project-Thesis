#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
from model_utils import jamshidian_schedule_builder

def run_jamshidian_matrix(input_file, output_file):
    df = pd.read_excel(input_file)
    time = df['Time'].tolist()
    upperB = df['Upper_Band'].tolist()
    lowerB = df['Lower_Band'].tolist()

    B = jamshidian_schedule_builder(time, upperB, lowerB)
    col_names = [f"Mat_{i}" for i in range(len(time))]
    B_df = pd.DataFrame(B, columns=col_names)
    B_df.insert(0, "Expiry", [f"Exp_{i}" for i in range(len(B))])
    B_df.to_excel(output_file, index=False)
    print(f"Jamshidian matrix saved to {output_file}")

if __name__ == "__main__":
    df = pd.read_excel("input/loan_definitions.xlsx")

    for _, row in df[df["TO_DO"]].iterrows():
        loan_id = row["Loan_ID"]
        input_file = f"output/bands_{loan_id}.xlsx"
        output_file = f"output/swaption_matrix_{loan_id}.xlsx"
        run_jamshidian_matrix(input_file, output_file)

