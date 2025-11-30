import pandas as pd
import numpy as np

def build_features_from_raw(df):
    """
    Build lag, rolling, and calendar features.
    """
    df_feat = df.copy()

    # Calendar features
    df_feat["day_of_week"] = df_feat["date"].dt.dayofweek
    df_feat["week_of_year"] = df_feat["date"].dt.isocalendar().week
    df_feat["month"] = df_feat["date"].dt.month
    df_feat["is_weekend"] = df_feat["day_of_week"].isin([5,6]).astype(int)

    # Lag features
    df_feat["lag_1"] = df_feat["target"].shift(1)
    df_feat["lag_7"] = df_feat["target"].shift(7)

    # Rolling stats
    df_feat["roll_7_mean"] = df_feat["target"].shift(1).rolling(7).mean()
    df_feat["roll_7_std"] = df_feat["target"].shift(1).rolling(7).std()

    # Drop rows with NaN (from shift/rolling)
    df_feat = df_feat.dropna().reset_index(drop=True)

    return df_feat
