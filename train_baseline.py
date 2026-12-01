"""Standalone honest baseline: 5-fold LightGBM on the 24 raw features.

This is the number the branch `01-honest-moe-realmlp` is built on top of, and it runs on the raw
competition CSVs with no other artifacts. Expect ~0.946–0.951 OOF; the shipped blend reached
0.95182 OOF / 0.95197 public on Kaggle.

    python train_baseline.py            # writes oof.npy, test_pred.npy, submission.csv
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = "data"
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
TARGET = "is_fraud"

tr = pd.read_csv(f"{DATA}/train.csv")
te = pd.read_csv(f"{DATA}/test.csv")
y = tr[TARGET].to_numpy()
FEATS = [c for c in tr.columns if c not in ("id", TARGET)]

for c in CATS:
    tr[c] = tr[c].astype("category")
    te[c] = te[c].astype("category").cat.set_categories(tr[c].cat.categories)

params = dict(
    objective="binary", metric="auc", learning_rate=0.03, num_leaves=31,
    min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    lambda_l2=1.0, verbose=-1, seed=42,
)

oof = np.zeros(len(tr))
test_pred = np.zeros(len(te))
skf = StratifiedKFold(5, shuffle=True, random_state=42)

for fold, (itr, iva) in enumerate(skf.split(tr[FEATS], y)):
    dtr = lgb.Dataset(tr.iloc[itr][FEATS], y[itr])
    dva = lgb.Dataset(tr.iloc[iva][FEATS], y[iva])
    model = lgb.train(params, dtr, num_boost_round=4000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[iva] = model.predict(tr.iloc[iva][FEATS], num_iteration=model.best_iteration)
    test_pred += model.predict(te[FEATS], num_iteration=model.best_iteration) / 5
    print(f"fold {fold} AUC {roc_auc_score(y[iva], oof[iva]):.6f}  best_iter {model.best_iteration}")

pooled = roc_auc_score(y, oof)
print(f"\npooled OOF AUC {pooled:.6f}")

np.save("oof.npy", oof)
np.save("test_pred.npy", test_pred)
sub = pd.read_csv(f"{DATA}/sample_submission.csv")
sub[TARGET] = test_pred
sub.to_csv("submission.csv", index=False)
print("wrote submission.csv")
