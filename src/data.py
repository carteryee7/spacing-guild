import pandas as pd

import lightgbm as lgb
from sklearn.model_selection import GroupKFold

import numpy as np
from sklearn.metrics import fbeta_score, confusion_matrix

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


SLOPE_COLS = ["risk", "miss_distance", "mahalanobis_distance", "t_sigma_r", "c_sigma_r"]


def _slopes(recent, cols):
    """Per-event least-squares slope of each col against elapsed time.

    Vectorized: one pass over the frame instead of a groupby-apply per column.
    Slope is taken against -time_to_tca, so positive means the value was rising
    as the conjunction approached. Events with <2 CDMs, or whose CDMs all share
    a time_to_tca, get 0.0 rather than NaN.
    """
    event = recent["event_id"]
    grouped = recent.groupby("event_id")

    x = -recent["time_to_tca"]
    x_centered = x - x.groupby(event).transform("mean")
    x_var = (x_centered ** 2).groupby(event).sum()

    out = {}
    for col in cols:
        y_centered = recent[col] - grouped[col].transform("mean")
        cov = (x_centered * y_centered).groupby(event).sum()
        out[f"{col}_slope"] = (cov / x_var).where(x_var != 0, 0.0)

    return pd.DataFrame(out).fillna(0.0)


def add_features(path="data/train_data.csv", n_cdms=3, slope_cols=SLOPE_COLS):
    """load_data() plus per-event history features.

    Everything here is built from CDMs with time_to_tca >= 2 -- the same cutoff
    load_data() uses -- so none of it leaks information from after prediction
    time.

    Added columns:
      <col>_slope         trend in col across the last n_cdms CDMs
      cdm_count           how many CDMs the event has so far
      time_since_prev_cdm gap in days between the last two CDMs
      event_span          days between the event's first and last CDM
    """
    df = pd.read_csv(path)
    df = df.sort_values(["event_id", "time_to_tca"], ascending=[True, False]) # already sorted pretty sure

    inputs = df[df["time_to_tca"] >= 2] # same cutoff as load_data, so no leakage
    grouped = inputs.groupby("event_id")

    recent = grouped.tail(n_cdms)
    feats = _slopes(recent, slope_cols)

    feats["cdm_count"] = grouped.size()

    # time_to_tca counts down, so the previous CDM has the larger value
    last_two = grouped["time_to_tca"].nth([-2, -1]).groupby(inputs["event_id"])
    feats["time_since_prev_cdm"] = (last_two.first() - last_two.last()).fillna(0.0)

    feats["event_span"] = grouped["time_to_tca"].first() - grouped["time_to_tca"].last()

    data = load_data(path)
    data.loc[data['risk_final'] < -7.0, 'risk_final'] = -7.0
    return data.merge(feats.reset_index(), on="event_id", how="left")


def train_oof_gbm(data):
    drop = ["event_id", "risk_final", "time_to_tca_final", "baseline_pred"] # unwanted columns irrelevant to training
    X = data.drop(columns=drop).astype({"c_object_type": "category"})

    y = data["risk_final"] # labeled answers (target)
    oof = pd.Series(index=data.index, dtype=float) # out-of-fold predictions

    row_weights = np.where(y >= -6.0, 10000.0, 1.0)

    for tr, va in GroupKFold(5).split(X, y, groups=data["event_id"]):
        model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05)
        model.fit(X.iloc[tr], y.iloc[tr], sample_weight=row_weights[tr])
        oof.iloc[va] = model.predict(X.iloc[va])

    """
    # we don't have binary classification as we can see after running this

    values, counts = np.unique(y, return_counts=True)
    print(dict(zip(values, counts)))
    """

    return y, oof, model


def train_classifier(data):

    drop = ["event_id", "risk_final", "time_to_tca_final", "baseline_pred"] # unwanted columns irrelevant to training
    X = data.drop(columns=drop).astype({"c_object_type": "category"})

    y = data["risk_final"] # labeled answers (target)
    oof = pd.Series(index=data.index, dtype=float) # out-of-fold predictions

    y_binned = pd.cut(y, bins=[-np.inf, -6.0, np.inf], labels=[0, 1]).astype(int) # lgb rejects category labels
    
    for tr, va in GroupKFold(5).split(X, y_binned, groups=data["event_id"]):
        model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            class_weight='balanced')
        model.fit(X.iloc[tr], y_binned.iloc[tr])
        oof.iloc[va] = model.predict(X.iloc[va])


    return y_binned, oof


#def train_regressor(data):



def score_hr(y_true, y_pred, threshold=-6.0):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    hr = y_true >= threshold # high risk

    mse_hr = np.mean((y_true[hr] - y_pred[hr]) ** 2)
    f2 = fbeta_score(y_true >= threshold, y_pred >= threshold, beta=2)

    if f2 == 0:
        return np.inf, float(mse_hr), f2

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
    

    return f"Low Risk Correct: {lr_right} ({len(y_true[(y_true < threshold)])})\nHigh Risk Correct: {hr_right} ({len(y_true[(y_true >= threshold)])})"


def test_model(model):
    data = add_features(path="data/test_data.csv")
    labels = data["risk_final"]

    drop = ["event_id", "risk_final", "time_to_tca_final", "baseline_pred"] # unwanted columns irrelevant to training
    input = data.drop(columns=drop).astype({"c_object_type": "category"})
    
    #oof = pd.Series(index=data.index, dtype=float) # out-of-fold predictions
    preds = model.predict(input)
    print(score_hr(labels, preds))
    print(pred_stats(labels, preds))
    print(confusion_matrix(labels >= -6, preds >= -6))



if __name__ == "__main__":
    data = add_features()
    y, oof, model = train_oof_gbm(data)

    baseline = data["baseline_pred"]
    risk_final = data["risk_final"]
    model_score = score_hr(risk_final, oof)
    baseline_score = score_hr(risk_final, baseline)

    m_score_lr = score_lr(risk_final, oof)
    base_score_lr = score_lr(risk_final, baseline)

    print(f"\nGBM Score: {model_score}")
    print(f"\nPersistent Baseline Score: {baseline_score}")

    """
    y_binned, preds = train_classifier(data)
    bin_mod_hr = score_hr(y_binned, preds)
    bin_mod_lr = score_lr(y_binned, preds)
    print(f"\nGBM Score: {bin_mod_hr}")
    print(f"\nGBM Score: {bin_mod_lr}")
    """

    """
    print("Baseline")
    print(f"\nGBM Score: {m_score_lr}")
    print(f"\nPersistent Baseline Score: {base_score_lr}")
    """

    print(pred_stats(risk_final, oof))
    print(pred_stats(risk_final, baseline))
    #print(pred_stats(risk_final, preds))

    print(confusion_matrix(data["risk_final"] >= -6, data["baseline_pred"] >= -6))
    print(confusion_matrix(data["risk_final"] >= -6, oof >= -6))

    test_model(model)