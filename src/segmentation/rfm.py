import pandas as pd

from src.features import add_rfm_features as build_rfm_features


def _score_series(series: pd.Series, q: int) -> pd.Series:
    """
    Score a series into quantiles, handling ties by ranking first.
    Parameters:
    - series: The pandas Series to score.
    - q: The number of quantiles to create.
    Returns:
    - A pandas Series of integer scores from 1 to q.
    
    This function first ranks the series to handle ties, then uses pd.qcut to assign quantile scores.
    """
    ranked = series.rank(method="first")
    scored = pd.qcut(ranked, q=q, labels=False, duplicates="drop")
    return scored.astype("Int64") + 1


def _score_recency(series: pd.Series, q: int) -> pd.Series:
    """
    Score recency into quantiles where lower recency receives a higher score.
    """
    scored = pd.qcut(series, q=q, labels=False, duplicates="drop")
    return (scored.max() - scored).astype("Int64") + 1


def score_rfm(
    rfm: pd.DataFrame,
    recency_col: str = "Recency",
    frequency_col: str = "Frequency",
    monetary_col: str = "Monetary",
) -> pd.DataFrame:
    scored = rfm.copy()

    # Recency: lower is better
    scored["R_score"] = _score_recency(scored[recency_col], q=5)

    # Frequency: higher is better
    scored["F_score"] = _score_series(scored[frequency_col], q=5)

    # Monetary: higher is better
    scored["M_score"] = _score_series(scored[monetary_col], q=5)

    scored["R_score"] = scored["R_score"].astype(int)
    scored["F_score"] = scored["F_score"].astype(int)
    scored["M_score"] = scored["M_score"].astype(int)

    scored["RFM_Score"] = (
        scored["R_score"].astype(str)
        + scored["F_score"].astype(str)
        + scored["M_score"].astype(str)
    )

    return scored


def assign_rfm_segment(row: pd.Series) -> str:
    r = int(row["R_score"])
    f = int(row["F_score"])
    m = int(row["M_score"])

    if r >= 4 and f >= 4 and m >= 4:
        return "Best Customers"
    if r >= 3 and f >= 4:
        return "Loyal Customers"
    if r >= 4:
        return "Potential Loyalists"
    if r <= 2 and (f >= 3 or m >= 3):
        return "Needs Attention"
    return "At Risk"


def add_rfm_segments(scored_rfm: pd.DataFrame) -> pd.DataFrame:
    segmented = scored_rfm.copy()
    segmented["Segment"] = segmented.apply(assign_rfm_segment, axis=1)
    return segmented


def build_segmented_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the customer-level RFM table, score it, and assign segments.
    """
    rfm = build_rfm_features(df)
    scored = score_rfm(rfm)
    return add_rfm_segments(scored)


def run_rfm_pipeline(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Run the RFM scoring and segmentation workflow for an existing RFM table.
    """
    scored = score_rfm(rfm)
    return add_rfm_segments(scored)
