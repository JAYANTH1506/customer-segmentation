import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_clean(filepath="data/Mall_Customers.csv"):
    """Load CSV, handle missing values, encode Gender."""
    df = pd.read_csv(filepath)

    numeric_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    if df["Gender"].isnull().any():
        df["Gender"].fillna(df["Gender"].mode()[0], inplace=True)

    le = LabelEncoder()
    df["Gender_Encoded"] = le.fit_transform(df["Gender"])

    df.drop(columns=["CustomerID"], inplace=True)

    print(f"[✓] Data loaded: {df.shape[0]} customers, {df.shape[1]} columns")
    print(f"    Missing values: {df.isnull().sum().sum()}")
    return df
