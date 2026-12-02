import pandas as pd
from pathlib import Path


def get_dataframe(input: str | pd.DataFrame) -> pd.DataFrame:
    # input could be 2 diff type, a dataframe or a str
    if isinstance(input, str):
        return pd.read_csv(Path(input))

    assert isinstance(input, pd.DataFrame)
    return input