"""Load, clean and engineer features for the Telco churn data."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "telco.csv"
OUT = ROOT / "outputs"
SEED = 42

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def load_data(path=DATA):
    df = pd.read_csv(path).drop_duplicates()
    # TotalCharges is read as text because new customers have a blank value
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # New customer have not been billed yet, so a blank total means 0
    df.loc[df["tenure"] == 0, "TotalCharges"] = df["TotalCharges"].fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    return df.drop(columns="customerID")


def add_features(df):
    """Row-wise features only, so no information leaks between rows."""
    df = df.copy()
    df["NumServices"] = (df[SERVICES] == "Yes").sum(axis=1)
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    return df


def get_xy():
    df = add_features(load_data())
    return df.drop(columns="Churn"), df["Churn"]
