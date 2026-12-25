
import pandas as pd
from pathlib import Path

# Dataset location
DATA_PATH = Path("data/raw/credit_risk_dataset.csv")

# Check whether the dataset exists
if not DATA_PATH.exists():
    print("ERROR: Dataset not found!")
    print("Please check the data/raw folder.")

else:
    # Load dataset
    df = pd.read_csv(DATA_PATH)

    print("\n================================")
    print("CREDIT RISK DATASET")
    print("================================")

    print("\nFirst 5 records:")
    print(df.head())

    print("\nDataset dimensions:")
    print(df.shape)

    print("\nColumn information:")
    print(df.info())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nLoan default distribution:")
    print(df["loan_status"].value_counts())

    print("\n================================")
    print("DATA INSPECTION COMPLETED")
    print("================================")