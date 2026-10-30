import pandas as pd

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Single production entry point for feature engineering.

    Add temporal, spatial, agronomic, soil, climate and risk-index
    transformations here. The same function should eventually be used
    by both training and inference.
    """
    return df.copy()
