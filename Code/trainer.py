import os
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from utility import get_loss, ccc
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

class Trainer:
    def __init__(self, args, df, build_model):
        self.args = args
        self.df = df.copy()
        self.build_model = build_model
        self.model = None
        self.x_vali = None
        self.history = None
        self.hist1 = None
        self.hist2 = None

    def train(self):
        df_train, df_vali = train_test_split(self.df, test_size=0.2, random_state=self.args.seed)
        x_train = df_train[self.args.var_in].values.astype("float32")
        x_vali = df_vali[self.args.var_in].values.astype("float32")
        targets = [f"soildepth{d}" for d in range(1, self.args.depths + 1)]
        y_train = df_train[targets].values.astype("float32")
        y_vali = df_vali[targets].values.astype("float32")

        self.model = self.build_model(self.args, list(range(x_train.shape[1])))
        self.model.compile(optimizer=Adam(self.args.lr1, epsilon=self.args.epsilon),
                           loss=get_loss(),
                           metrics=[ccc])

        es = EarlyStopping(monitor="val_loss", patience=self.args.patience,
                           min_delta=1e-4, restore_best_weights=True)
        rlrop = ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                  patience=self.args.patience, min_lr=1e-6, verbose=0)

        self.hist1 = self.model.fit(
            x_train, y_train,
            epochs=self.args.epochs1,
            verbose=2,
            batch_size=self.args.batch_size,
            validation_data=(x_vali, y_vali),
            callbacks=[es, rlrop]
        ).history

        lr2 = self.args.lr2
        epochs_stage2 = self.args.epochs2

        self.model.compile(optimizer=Adam(lr2, epsilon=self.args.epsilon),
                           loss=get_loss(),
                           metrics=[ccc])

        self.hist2 = self.model.fit(
            x_train, y_train,
            epochs=epochs_stage2,
            verbose=2,
            batch_size=self.args.batch_size,
            validation_data=(x_vali, y_vali),
            callbacks=[es]
        ).history

        self.x_vali = x_vali

    def save(self):
        out_dir = os.path.dirname(self.args.save_model)
        os.makedirs(out_dir, exist_ok=True)

        self.model.save(self.args.save_model)

        plt.figure()
        plt.plot(self.hist1["ccc"], label="train")
        plt.plot(self.hist1["val_ccc"], label="val")
        plt.legend()
        plt.savefig(os.path.join(out_dir, "lr1.png"))
        plt.close()

        plt.figure()
        plt.plot(self.hist2["ccc"], label="train")
        plt.plot(self.hist2["val_ccc"], label="val")
        plt.legend()
        plt.savefig(os.path.join(out_dir, "lr2.png"))
        plt.close()