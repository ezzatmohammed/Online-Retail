"""Basic cleaning helpers for Online Retail II transaction data."""

import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return cleaned transaction rows with dates and revenue normalized."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()

    if "Customer ID" in cleaned.columns:
        cleaned = cleaned.dropna(subset=["Invoice", "InvoiceDate"])
    else:
        cleaned = cleaned.dropna(subset=["Invoice", "InvoiceDate"])

    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"], errors="coerce")
    cleaned = cleaned.dropna(subset=["InvoiceDate"])

    for column in ("Quantity", "Price"):
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["Quantity", "Price"])
    cleaned["Revenue"] = cleaned["Quantity"] * cleaned["Price"]
    return cleaned.reset_index(drop=True)

__all__ = ["clean_data"]
