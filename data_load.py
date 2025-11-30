import pandas as pd
import os

def load_data():
    """
    Load CSV dataset from data/raw.
    Assumes a 'date' column and 'sales' as target.
    """
    path = os.path.join("data", "raw", "synthetic_sales.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df.rename(columns={"sales": "target"}, inplace=True)
    return df
