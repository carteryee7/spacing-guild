import pandas as pd

import lightgbm as lgb
from sklearn.model_selection import GroupKFold

import numpy as np
from sklearn.metrics import fbeta_score

import matplotlib.pyplot as plt



def load_data(path="data/train_data.csv"):
    df = pd.read_csv(path)
    df = df.sort_values(["event_id", "time_to_tca"], ascending=[True, False]) # already sorted pretty sure

    final = df.groupby("event_id").tail(1)[["event_id", "risk", "time_to_tca"]]
    inputs = df[df["time_to_tca"] >= 2]
    latest = inputs.groupby("event_id").tail(1)
    data = latest.merge(final, on="event_id", suffixes=("", "_final"))
    data["baseline_pred"] = data["risk"]

    return data


def train_oof_gbm(data):
    drop = ["event_id", "risk_final", "time_to_tca_final", "baseline_pred"] # unwanted columns irrelevant to training
    X = data.drop(columns=drop).astype({"c_object_type": "category"})

    y = data["risk_final"] # labeled answers (target)
    oof = pd.Series(index=data.index, dtype=float) # out-of-fold predictions

    i = 0
    x_val = []
    y_val = []
    for tr, va in GroupKFold(5).split(X, y, groups=data["event_id"]):
        model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05)
        model.fit(X.iloc[tr], y.iloc[tr])
        oof.iloc[va] = model.predict(X.iloc[va])
        #x_val.append(i)
        #y_val.append(score(y, oof))

    #print(y_val)
    #plt.plot(x_val, y_val)
    #plt.show()

    return y, oof




def score_hr(y_true, y_pred, threshold=-6.0):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    hr = y_true >= threshold # high risk

    mse_hr = np.mean((y_true[hr] - y_pred[hr]) ** 2)
    f2 = fbeta_score(y_true >= threshold, y_pred >= threshold, beta=2)

    if f2 == 0:
        f2 = 1

    return float(mse_hr / f2), float(mse_hr), f2


def score_lr(y_true, y_pred, threshold=-6.0):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    lr = y_true < threshold # low risk

    mse_lr = np.mean((y_true[lr] - y_pred[lr]) ** 2)
    
    f2 = fbeta_score(y_true < threshold, y_pred < threshold, beta=2)

    if f2 == 0:
        f2 = 1

    return float(mse_lr / f2), float(mse_lr), f2
    

def pred_stats(y_true, y_pred, threshold=-6.0):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    #lr_right = len(y_pred[y_pred[y_true < threshold] < threshold])
    #hr_right = len(y_pred[y_pred[y_true >= threshold] >= threshold])

    lr_right = len(y_pred[(y_true < threshold) & (y_pred < threshold)]) / len(y_true[(y_true < threshold)])
    hr_right = len(y_pred[(y_true >= threshold) & (y_pred >= threshold)]) / len(y_true[(y_true >= threshold)])
    

    return f"Low Risk Correct: {lr_right}\nHigh Risk Correct: {hr_right}"


if __name__ == "__main__":
    data = load_data()
    y, oof = train_oof_gbm(data)

    baseline = data["baseline_pred"]
    risk_final = data["risk_final"]
    model_score = score_hr(risk_final, oof)
    baseline_score = score_hr(risk_final, baseline)

    m_score_lr = score_lr(risk_final, oof)
    base_score_lr = score_lr(risk_final, baseline)

    print(f"\nGBM Score: {model_score}")
    print(f"\nPersistent Baseline Score: {baseline_score}")

    print(f"\nGBM Score: {m_score_lr}")
    print(f"\nPersistent Baseline Score: {base_score_lr}")

    print(pred_stats(risk_final, oof))
    print(pred_stats(risk_final, baseline))