"""
Prediction intervals (R1-5, R3-5, R4-4).

* Split conformal calibrated ONLY on the separate calibration block (5 %, between
  validation and test). That block is never used for training, early stopping,
  weights, lambda or tau, so model selection and calibration do not share data.
* Exchangeability does not hold for daily soil moisture, so split conformal is
  reported as approximate and compared with Adaptive Conformal Inference (ACI,
  Gibbs & Candes 2021), whose long-run coverage guarantee needs no exchangeability.
  The ACI level update is delayed by H days (a forecast is verified only at t + H).
* Uncalibrated MC-dropout Gaussian intervals are shown for comparison.
"""
import numpy as np
import pandas as pd

import config


def split_conformal_q(res_cal, alpha=config.ALPHA):
    n = len(res_cal); k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(np.abs(res_cal))[min(k, n) - 1])


def aci(pred, y, res_cal, H, alpha=config.ALPHA, gamma=config.ACI_GAMMA):
    scores = list(np.abs(res_cal)); a = alpha
    lo, hi, miss = np.empty(len(pred)), np.empty(len(pred)), np.zeros(len(pred))
    for t in range(len(pred)):
        if t - H >= 0:
            a = a + gamma * (alpha - miss[t - H])
            scores.append(abs(y[t - H] - pred[t - H]))
        q = np.quantile(scores, np.clip(1 - a, 0, 1))
        lo[t], hi[t] = pred[t] - q, pred[t] + q
        miss[t] = float(abs(y[t] - pred[t]) > q)
    return lo, hi


def intervals(pred, col="RAWSE"):
    """Adds <method>_lo/_hi columns on test rows for split-conformal, ACI and MC-dropout."""
    H = int(round((pred["target_date"] - pred["issue_date"]).dt.days.iloc[0]))
    cal = (pred["split"] == "cal").to_numpy(); te = (pred["split"] == "test").to_numpy()
    res = (pred.loc[cal, "y_obs"] - pred.loc[cal, col]).to_numpy()
    q = split_conformal_q(res)
    p = pred[col].to_numpy(); y = pred["y_obs"].to_numpy()
    out = pd.DataFrame(index=pred.index[te])
    out["SplitConformal_lo"], out["SplitConformal_hi"] = p[te] - q, p[te] + q
    lo, hi = aci(p[te], y[te], res, H)
    out["ACI_lo"], out["ACI_hi"] = lo, hi
    z = 1.959964
    u = pred[f"{col}_unc"].to_numpy()[te] if f"{col}_unc" in pred else np.zeros(te.sum())
    out["MCDropout_lo"], out["MCDropout_hi"] = p[te] - z * u, p[te] + z * u
    return out, q, len(res)


def coverage_table(y, lo, hi, groups):
    d = pd.DataFrame({"covered": (y >= lo) & (y <= hi), "width": hi - lo, "group": groups})
    return d.groupby("group").agg(coverage=("covered", "mean"), mean_width=("width", "mean"),
                                  n=("covered", "size")).reset_index()
