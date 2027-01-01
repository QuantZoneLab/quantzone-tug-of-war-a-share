from pathlib import Path


def market():
    import pandas as pd
    d = pd.read_csv(Path(__file__).with_name("market.csv"),index_col="month",float_precision="round_trip")
    assert list(d.index)==list(pd.period_range("201001","202612",freq="M").astype(str))
    return d
