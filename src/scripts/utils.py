from pathlib import Path

import pandas as pd


def get_dataframe(input: str | Path|pd.DataFrame) -> pd.DataFrame:
    # input could be 2 diff type, a dataframe or a str
    if isinstance(input, str):
        return pd.read_csv(Path(input))

    assert isinstance(input, pd.DataFrame)
    return input