import numpy as np
from sklearn.ensemble import RandomForestRegressor

def run_random_forest(args, df_train, df_test, depth, region):
    tr = df_train[df_train.region == region]
    te = df_test[df_test.region == region]

    y_train = tr[f"soildepth{depth}"].values
    X_train = tr[args.var_in].values
    X_test = te[args.var_in].values

    rf = RandomForestRegressor(
        n_estimators=500,
        random_state=args.seed,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf.predict(X_test)