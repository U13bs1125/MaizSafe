import pandas as pd
from ews.features.pipeline import build_features

def test_feature_pipeline_preserves_rows():
    df = pd.DataFrame({"temperature":[20,21,22], "rainfall":[10,20,30]})
    result = build_features(df)
    assert len(result) == len(df)
    assert list(result.columns) == list(df.columns)
