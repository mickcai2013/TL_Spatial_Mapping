import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model, clone_model
from tensorflow.keras.optimizers import Adam
from model.common import ccc
from randomforest import run_random_forest
from splitter import make_region_split
import random

def r2_score(y, p):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0

def ccc_np(y, p):
    uy, up = np.mean(y), np.mean(p)
    sxy = np.mean((y - uy) * (p - up))
    sy = np.mean((y - uy)**2)
    sp = np.mean((p - up)**2)
    return (2 * sxy) / (sy + sp + (uy - up)**2 + 1e-12)

def ccc_mean(y_true, y_pred):
    vals = []
    for i in range(y_true.shape[-1]):
        vals.append(ccc(y_true[:, i], y_pred[:, i]))
    return tf.reduce_mean(vals)

def mse_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

def hybrid_loss(y_true, y_pred, alpha=0.8):
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    return alpha * mse + (1.0 - alpha) * (1.0 - ccc(y_true, y_pred))

def ccc_loss(y_true, y_pred):
    return 1.0 - ccc(y_true, y_pred)

def parse_freeze(s, n):
    if s == "none":
        return 1, 0
    a, b = map(int, s.split(":"))
    if a < 0:
        a = n + a
    if b < 0:
        b = n + b
    return a, b

def apply_transfer(args, df2):
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    tf.random.set_seed(args.seed)

    df2 = df2.copy()
    df2['region'] = df2['site_id'].astype(str).str.replace('[0-9]+$', '', regex=True).str.lower()
    region = args.transfer_region.lower()
    df2 = df2[df2.region == region]

    out_dir = os.path.dirname(args.save_model)
    os.makedirs(out_dir, exist_ok=True)

    base = load_model(args.save_model, custom_objects={'ccc': ccc}, safe_mode=False, compile=False)
    template = load_model(args.save_model, custom_objects={'ccc': ccc}, safe_mode=False, compile=False)

    weights_path = os.path.splitext(args.save_model)[0] + "_weights.h5"
    if os.path.exists(weights_path):
        try:
            base.load_weights(weights_path)
            template.load_weights(weights_path)
        except Exception:
            pass

    df_train, df_test = make_region_split(df2, seed=args.seed)
    tr = df_train[df_train.region == region]
    te = df_test[df_test.region == region]

    if tr.empty or te.empty:
        return None, pd.DataFrame()

    x_train = tr[args.var_in].values.astype('float32')
    x_test = te[args.var_in].values.astype('float32')

    targets = [f"soildepth{d}" for d in range(1, args.depths + 1)]
    y_train = tr[targets].values.astype('float32')

    model = clone_model(template)
    model.set_weights(template.get_weights())

    s, e = parse_freeze(args.transfer_freeze_layers, len(model.layers))
    for i, layer in enumerate(model.layers):
        layer.trainable = not (s <= i <= e)

    model.compile(
        loss=lambda y_true, y_pred: hybrid_loss(y_true, y_pred, alpha=0.0),
        optimizer=Adam(args.transfer_lr1),
        metrics=[ccc_mean]
    )

    es = tf.keras.callbacks.EarlyStopping(
        monitor='loss',
        mode='min',
        patience=args.transfer_patience,
        min_delta=1e-4,
        restore_best_weights=True
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=args.transfer_epochs1,
        batch_size=args.transfer_batch_size,
        shuffle=True,
        verbose=0,
        callbacks=[es]
    )

    ccc_train = np.array(history.history['ccc_mean'])

    plt.figure(figsize=(6,4))
    plt.plot(ccc_train, label='train CCC', color='purple')
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("CCC")
    plt.title(f"Transfer CCC Learning Curve ({region})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "transfer_ccc.png"), dpi=300)
    plt.close()

    base_predict = base.predict
    trans_predict = model.predict

    base_pred_all = base_predict(x_test, verbose=0)
    trans_pred_all = trans_predict(x_test, verbose=0)

    mc_passes = 50
    mc_preds = []
    for _ in range(mc_passes):
        mc_preds.append(model(x_test, training=True).numpy())
    mc_preds = np.stack(mc_preds, axis=0)

    trans_pred_mean_all = np.mean(mc_preds, axis=0)
    trans_std_all = np.std(mc_preds, axis=0)
    trans_low_all = trans_pred_mean_all - 1.96 * trans_std_all
    trans_high_all = trans_pred_mean_all + 1.96 * trans_std_all

    rows = []
    for d in range(1, args.depths + 1):
        base_pred = base_pred_all[:, d - 1]
        trans_pred = trans_pred_all[:, d - 1]
        trans_pred_mean = trans_pred_mean_all[:, d - 1]
        trans_std = trans_std_all[:, d - 1]
        trans_low = trans_low_all[:, d - 1]
        trans_high = trans_high_all[:, d - 1]

        rf_pred = run_random_forest(args, tr, te, depth=d, region=region)
        if rf_pred is None:
            rf_pred = np.zeros_like(trans_pred)
        elif np.isscalar(rf_pred):
            rf_pred = np.full_like(trans_pred, rf_pred)
        else:
            rf_pred = np.asarray(rf_pred)
            if rf_pred.shape != trans_pred.shape:
                rf_pred = np.resize(rf_pred, trans_pred.shape)

        sub = te[['site_id', f"soildepth{d}"]].copy()
        sub = sub.rename(columns={f"soildepth{d}": "true"})
        sub['backbone_pred'] = base_pred
        sub['transfer_pred'] = trans_pred
        sub['transfer_pred_mean'] = trans_pred_mean
        sub['transfer_std'] = trans_std
        sub['transfer_low'] = trans_low
        sub['transfer_high'] = trans_high
        sub['rf_pred'] = rf_pred
        sub['depth'] = d
        rows.append(sub)

    run_df = pd.concat(rows, ignore_index=True)
    run_df[['site_id','true','backbone_pred','transfer_pred','transfer_pred_mean','transfer_std','transfer_low','transfer_high','rf_pred']].to_csv(
        os.path.join(out_dir, "run_01.csv"), index=False
    )

    fig, axes = plt.subplots(1, args.depths, figsize=(15,4))
    if args.depths == 1:
        axes = [axes]

    for d, ax in enumerate(axes, start=1):
        sub = run_df[run_df.depth == d]
        y = sub['true'].values
        pb = sub['backbone_pred'].values
        pt = sub['transfer_pred'].values
        pr = sub['rf_pred'].values

        r2b = r2_score(y, pb)
        r2t = r2_score(y, pt)
        r2r = r2_score(y, pr)
        cccb = ccc_np(y, pb)
        ccct = ccc_np(y, pt)
        cccr = ccc_np(y, pr)

        ax.scatter(y, pt, s=10, alpha=0.7, color='blue', label='Transfer')
        ax.scatter(y, pr, s=10, alpha=0.7, color='green', label='RF')
        ax.set_title(
            f"Depth {d}\n"
            f"B={r2b:.3f}/{cccb:.3f}  "
            f"T={r2t:.3f}/{ccct:.3f}  "
            f"RF={r2r:.3f}/{cccr:.3f}"
        )
        ax.plot([0,1],[0,1],'k--',linewidth=1)
        ax.set_xlim(0,1)
        ax.set_ylim(0,1)

    axes[0].legend(['Transfer','RF'])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "transfer_scatter.png"), dpi=300)
    plt.close()

    return r2t, run_df

def apply_transfer_multi(args, df2):
    results = []
    all_runs = []
    base_seed = args.seed

    for i in range(args.transfer_runs):
        args.seed = base_seed + i
        r2t, run_df = apply_transfer(args, df2)
        if r2t is not None:
            results.append(r2t)
            run_df["run"] = i + 1
            all_runs.append(run_df)

    if len(results) == 0:
        return None, None

    out_dir = os.path.dirname(args.save_model)
    pd.concat(all_runs, ignore_index=True).to_csv(
        os.path.join(out_dir, "transfer_all_runs.csv"), index=False
    )

    return None, pd.concat(all_runs, ignore_index=True)