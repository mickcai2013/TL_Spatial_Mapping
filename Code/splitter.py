import os
import numpy as np
import pandas as pd
from option import args
from dataloader import load_and_scale_data

def make_region_split(df_transfer, seed, df_pred=None):
    df_transfer = df_transfer.copy()
    df_transfer['region'] = df_transfer['site_id'].astype(str).str.replace('[0-9]+$', '', regex=True).str.lower()

    rng = np.random.RandomState(seed)
    train_parts, test_parts = [], []

    for region in sorted(df_transfer['region'].unique()):
        df_r = df_transfer[df_transfer['region'] == region]
        idx = df_r.index.values
        if len(idx) < 2:
            continue
        perm = rng.permutation(idx)
        n_train = min(len(perm), 50)
        train_idx = perm[:n_train]
        test_idx = perm[n_train:]
        train_parts.append(df_r.loc[train_idx])
        test_parts.append(df_r.loc[test_idx])

    df_train = pd.concat(train_parts, ignore_index=True)

    if args.prediction_file.lower() != "none":
        df_pred = load_and_scale_data(
            os.path.join(args.dir_data, args.prediction_file),
            args.var_in, depths=args.depths
        )
        df_pred['region'] = df_pred['site_id'].astype(str).str.replace('[0-9]+$', '', regex=True).str.lower()
        df_test = df_pred
    else:
        df_test = pd.concat(test_parts, ignore_index=True)

    return df_train, df_test