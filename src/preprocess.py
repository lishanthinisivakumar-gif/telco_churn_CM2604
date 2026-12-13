"""Preprocessing fitted inside each CV fold to avoid leakage."""
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(scale):
    numeric = [("impute", SimpleImputer(strategy="median"))]
    if scale:  # needed by KNN and Logistic Regression, not by trees
        numeric.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric), make_column_selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"),
         make_column_selector(dtype_exclude="number")),
    ])
