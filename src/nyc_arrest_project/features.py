import numpy as np
import pandas as pd

from nyc_arrest_project.data import ACS_FEATURES

LOG_FEATURES = {
    "total_population": "log_total_population",
    "median_household_income_usd": "log_median_household_income_usd",
    "median_gross_rent_usd": "log_median_gross_rent_usd",
}

MODEL_FEATURES = [
    LOG_FEATURES.get(feature, feature)
    for feature in ACS_FEATURES
]


def prepare_modeling_frame(source: pd.DataFrame) -> pd.DataFrame:
    """Create the tract-level analytic cohort and simple skew-reducing transforms."""
    required = {"total_population", "acs_matched", *ACS_FEATURES}
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"Modeling frame is missing required columns: {missing}")
    frame = source.loc[source["acs_matched"] & source["total_population"].gt(0)].copy()
    for original, transformed in LOG_FEATURES.items():
        frame[transformed] = np.log1p(frame[original].clip(lower=0))
    return frame.reset_index(drop=True)
