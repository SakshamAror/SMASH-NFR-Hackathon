#!/usr/bin/env python3
"""
Participant code-submission baseline.
Usage (called by ingestion):
python -m model --train_hourly <csv> --test_hourly <csv> --test_index <csv> --predictions_out <csv>
"""
import argparse, pandas as pd, numpy as np
from pathlib import Path

try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except Exception:
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier
    _HAS_XGB = False

def daily_aggregate(df):
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.floor("D")
    daily = (df.groupby(["station_name","date"])
               .agg(sea_level=("sea_level","mean"),
                    sea_level_max=("sea_level","max"),
                    latitude=("latitude","first"),
                    longitude=("longitude","first"))
               .reset_index())
    daily = daily.sort_values(["station_name","date"]).reset_index(drop=True)
    daily['sea_level_3d_mean'] = daily.groupby('station_name')['sea_level'].transform(
    lambda x: x.rolling(3, min_periods=1).mean())
    daily['sea_level_7d_mean'] = daily.groupby('station_name')['sea_level'].transform(
        lambda x: x.rolling(7, min_periods=1).mean())

    daily['sea_level_3d_std'] = daily.groupby('station_name')['sea_level'].transform(
        lambda x: x.rolling(3, min_periods=1).std())
    daily['sea_level_3d_std']=daily['sea_level_3d_std'].fillna(daily['sea_level_3d_std'].mean())

    daily['sea_level_lag_7d'] = daily.groupby('station_name')['sea_level'].shift(7)
    daily['sea_level_lag_7d']=daily['sea_level_lag_7d'].fillna(daily['sea_level_lag_7d'].mean())

    daily['sea_level_lag_3d'] = daily.groupby('station_name')['sea_level'].shift(3)
    daily['sea_level_lag_3d']=daily['sea_level_lag_3d'].fillna(daily['sea_level_lag_3d'].mean())

    daily['sea_level_7d_trend'] = (
        (daily['sea_level'] - daily['sea_level_lag_7d']) / 7
    )
    daily['sea_level_3d_trend'] = (
        (daily['sea_level'] - daily['sea_level_lag_3d']) / 3
    )
    daily['sea_level_7d_range'] = daily.groupby('station_name')['sea_level'].transform(
        lambda x: x.rolling(7, min_periods=1).apply(lambda y: y.max() - y.min())
    )
    daily['sea_level_3d_range'] = daily.groupby('station_name')['sea_level'].transform(
        lambda x: x.rolling(3, min_periods=1).apply(lambda y: y.max() - y.min())
    )
    daily['sea_level_weighted_mean'] = daily['sea_level_7d_mean'] * daily['sea_level_7d_trend']
    return daily

HIST_DAYS=7; FUTURE_DAYS=14
FEATURES = ['sea_level', 'sea_level_3d_mean', 'sea_level_7d_mean', 'sea_level_3d_trend', 'sea_level_weighted_mean']
THRESHOLDS = pd.DataFrame({
    "station_name": [
        "Annapolis", "Atlantic_City", "Charleston",
        "Washington", "Wilmington", "Eastport",
        "Portland", "Sewells_Point", "Sandy_Hook"
    ],
    "flood_threshold": [
        2.104, 3.344, 2.980,
        8.071, 6.267, 2.809,
        2.706, 2.673, 2.423
    ]
})

def build_windows(daily, stations, use_labels=False, thresholds=None):
    X, y, meta = [], [], []
    if use_labels:
        if thresholds is None:
            thr = (daily.groupby("station_name")["sea_level"]
                        .agg(["mean","std"]).assign(flood_threshold=lambda x: x["mean"] + 1.5*x["std"])
                        [["flood_threshold"]].reset_index())
        else:
            thr = thresholds
        daily = daily.merge(thr, on="station_name", how="left")
        daily["flood"] = (daily["sea_level_max"] > daily["flood_threshold"]).astype(int)

    for stn, grp in daily[daily["station_name"].isin(stations)].groupby("station_name"):
        grp = grp.sort_values("date").reset_index(drop=True)
        for i in range(len(grp) - HIST_DAYS - FUTURE_DAYS + 1):
            hist_block = grp.loc[i:i+HIST_DAYS-1, FEATURES]
            if hist_block.isna().any().any():
                continue
            X.append(hist_block.values.flatten())
            meta.append({"station": stn,
                         "hist_start": grp.loc[i, "date"],
                         "future_start": grp.loc[i+HIST_DAYS, "date"]})
            if use_labels:
                fut = grp.loc[i+HIST_DAYS:i+HIST_DAYS+FUTURE_DAYS-1, "flood"]
                y.append(fut)
    return np.array(X), (np.array(y) if use_labels else None), pd.DataFrame(meta)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_hourly", required=True)
    ap.add_argument("--test_hourly", required=True)
    ap.add_argument("--test_index", required=True)
    ap.add_argument("--predictions_out", required=True)
    args = ap.parse_args()

    train = pd.read_csv(args.train_hourly)
    test  = pd.read_csv(args.test_hourly)
    index = pd.read_csv(args.test_index)

    daily_tr = daily_aggregate(train)
    daily_te = daily_aggregate(test)

    # thresholds from TRAIN only
    thr = train.groupby('station_name')['sea_level'].agg(['mean','std']).reset_index()
    thr['flood_threshold'] = thr['mean'] + 1.5 * thr['std']

    stn_tr = daily_tr["station_name"].unique().tolist()
    X_tr, y_tr, _ = build_windows(daily_tr, stn_tr, use_labels=True, thresholds=THRESHOLDS)

    pos = int((y_tr==1).sum()); neg = int((y_tr==0).sum())
    # spw = float(neg/max(pos,1))


    # clf = XGBClassifier(random_state=42, **({"n_estimators":110} if _HAS_XGB else {}))
    # if _HAS_XGB:
    #     clf.set_params(max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
    #                    reg_lambda=1.0, reg_alpha=0.0, objective="binary:logistic", eval_metric="auc",
    #                    n_jobs=-1, scale_pos_weight=spw)
    # clf.fit(X_tr, y_tr)

    models = []
    for d in range(14):
        model = XGBRegressor(
            colsample_bytree = 0.99,
            n_estimators=296,
            max_depth=6,
            learning_rate=0.0516,
            objective='reg:squarederror',
            random_state=42
        )
        model.fit(X_tr, y_tr[:, d])
        models.append(model)
    

    # Build test windows and align to index by key
    X_te, _, meta_te = build_windows(daily_te, daily_te["station_name"].unique().tolist(), use_labels=False)
    meta_te["key"] = meta_te["station"].astype(str) + "|" + meta_te["hist_start"].astype(str) + "|" + meta_te["future_start"].astype(str)

    index["hist_start"] = pd.to_datetime(index["hist_start"])
    index["future_start"] = pd.to_datetime(index["future_start"])
    index["key"] = index["station_name"].astype(str) + "|" + index["hist_start"].astype(str) + "|" + index["future_start"].astype(str)

    if len(X_te)==0:
        raise RuntimeError("No test windows could be built from provided test_hourly/test_index. Check dates.")

    # probs = clf.predict_proba(X_te)[:,1] if hasattr(clf,"predict_proba") else clf.predict(X_te)
    y_pred = np.array([m.predict(X_te) for m in models]).T

    # y_pred is (num_test_windows, 14), each entry is probability of flood on that day
    any_flood_prob = 1 - np.prod(1 - y_pred, axis=1)

    pred_df = pd.DataFrame({"key": meta_te["key"], "y_prob": any_flood_prob})

    out = index.merge(pred_df, on="key", how="left")[["id","y_prob"]]
    out["y_prob"] = out["y_prob"].fillna(0.5)
    out.to_csv(args.predictions_out, index=False)
    print(f"Wrote {args.predictions_out}")

if __name__ == "__main__":
    main()
