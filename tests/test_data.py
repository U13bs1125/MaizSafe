import pandas as pd
import pytest
from ews.data.validation import validate_dataframe, validate_targets

def test_dataframe_validation():
    validate_dataframe(pd.DataFrame({"Afla":[0,1], "Fum":[0,1]}))

def test_missing_target():
    with pytest.raises(ValueError):
        validate_targets(pd.DataFrame({"Afla":[0,1]}), ["Afla","Fum"])
