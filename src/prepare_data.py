
import pandas as pd
from pathlib import Path

# File locations
INPUT_PATH = Path("data/raw/credit_risk_dataset.csv")
OUTPUT_PATH = Path("data/processed/credit_risk_cleaned.csv")

# Load dataset
df = pd.read_csv(INPUT_PATH)

print("Original dataset:", df.shape)

# Remove duplicate records
df = df.drop_duplicates()

# Remove impossible values
df = df[
    (df["person_age"] > 0) &
    (df["person_income"] > 0) &
    (df["loan_amnt"] > 0) &
    (df["person_emp_length"].isna() |
     (df["person_emp_length"] >= 0)) &
    (df["cb_person_cred_hist_length"] >= 0)
]

# Save cleaned dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("Cleaned dataset:", df.shape)
print("Remaining missing values:")
print(df.isnull().sum())
print("\nData cleaning completed.")
