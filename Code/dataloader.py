import os
import pandas as pd
import numpy as np

def load_and_scale_data(data_file, var_in, depths):
    df = pd.read_csv(data_file)
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date']).dt.date
    df_scaled = df[var_in].copy()
    if 'site_id' in df.columns:
        df_scaled['site_id'] = df['site_id']
    if 'date' in df.columns:
        df_scaled['date'] = df['date']
    target_names = [f"soildepth{i}" for i in range(1, depths+1)]
    if all(col in df.columns for col in target_names):
        for col in target_names:
            df_scaled[col] = df[col]
        df_scaled.dropna(inplace=True)
        return df_scaled
    res_cols = sorted([c for c in df.columns if c.startswith("res")])
    if len(res_cols) >= depths:
        for i, col in enumerate(res_cols[:depths], start=1):
            df_scaled[f"soildepth{i}"] = df[col]
        df_scaled.dropna(inplace=True)
        return df_scaled
    exclude = set(var_in + ['site_id', 'date'])
    candidate_cols = [c for c in df.columns if c not in exclude]
    if len(candidate_cols) >= depths:
        for i, col in enumerate(candidate_cols[-depths:], start=1):
            df_scaled[f"soildepth{i}"] = df[col]
        df_scaled.dropna(inplace=True)
        return df_scaled
    raise ValueError(f"Could not find target columns for depths={depths}. Expected soildepth1..N or res* columns in raw data.")