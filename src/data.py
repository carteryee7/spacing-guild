import pandas as pd

df = pd.read_csv("data/train_data.csv")
df = df.sort_values(["event_id", "time_to_tca"], ascending=[True, False]) # already sorted pretty sure

final = df.groupby("event_id").tail(1)[["event_id", "risk", "time_to_tca"]]
inputs = df[df["time_to_tca"] >= 2]
latest = inputs.groupby("event_id").tail(1)
data = latest.merge(final, on="event_id", suffixes=("", "_final"))
data["baseline_pred"] = data["risk"]



import lightgbm as lgb
from sklearn.model_selection import GroupKFold

drop = ["event_id", "risk_final", "time_to_tca_final", "baseline_pred"] # unwanted columns irrelevant to training
X = data.drop(columns=drop).astype({"c_object_type": "category"})

y = data["risk_final"] # labeled answers (target)
oof = pd.Series(index=data.index, dtype=float) # out-of-fold predictions

for tr, va in GroupKFold(5).split(X, y, groups=data["event_id"]):
    model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05)
    model.fit(X.iloc[tr], y.iloc[tr])
    oof.iloc[va] = model.predict(X.iloc[va])


import numpy as np
from sklearn.metrics import fbeta_score

def score(y_true, y_pred, threshold=-6.0):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    hr = y_true >= threshold

    mse_hr = np.mean((y_true[hr] - y_pred[hr]) ** 2)
    f2 = fbeta_score(y_true >= threshold, y_pred >= threshold, beta=2)
    return float(mse_hr / f2), float(mse_hr), f2


baseline = data["baseline_pred"]
model_score = score(y, oof)
baseline_score = score(y, baseline)

print(model_score)
print(f"\n{baseline_score}")