"""
Reference models (R1-3, R3-3, R4-2): Persistence, day-of-year Climatology,
AR(p) with p chosen by BIC on training rows, ARX (AR + lagged meteorology),
and classical ML (RandomForest, XGBoost). All are direct H-step forecasts
issued on day t for day t + H, fitted on TRAIN target dates only.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

import config
from rawse.data import EXOG, EXOG_ROLL, tabular_design


def _bic(model, X, y):
    n, k = len(y), X.shape[1] + 1
    rss = float(((y - model.predict(X)) ** 2).sum())
    return n * np.log(rss / n) + k * np.log(n)


def _fit_predict(X, y, tgt, b, model):
    tr = (tgt < b[1]).values
    model.fit(X[tr], y[tr])
    return pd.Series(model.predict(X), index=X.index)


def ar_order(feat, H, b):
    best, best_bic = 1, np.inf
    rows = []
    for p in range(1, config.AR_MAX_P + 1):
        X, y, tgt = tabular_design(feat, H, p)
        tr = (tgt < b[1]).values
        m = LinearRegression().fit(X[tr], y[tr])
        v = _bic(m, X[tr], y[tr]); rows.append((p, v))
        if v < best_bic:
            best, best_bic = p, v
    return best, rows


def reference_forecasts(feat, H, b):
    """Returns DataFrame indexed by ISSUE date with one column per reference model,
    plus the chosen AR order."""
    out = pd.DataFrame(index=feat.index)
    out["Persistence"] = feat["sm"]
    # day-of-year climatology of TRAIN years, evaluated at the target day
    tr = feat.index < b[1]
    clim = feat.loc[tr, "sm"].groupby(feat.index[tr].dayofyear).mean()
    clim = clim.reindex(range(1, 367)).interpolate().bfill().ffill()
    tdoy = (feat.index + pd.Timedelta(days=H)).dayofyear
    out["Climatology"] = clim.loc[tdoy].values

    p, _ = ar_order(feat, H, b)
    X, y, tgt = tabular_design(feat, H, p)
    out["AR"] = _fit_predict(X, y, tgt, b, LinearRegression())

    X, y, tgt = tabular_design(feat, H, p, exog=EXOG, extra=EXOG_ROLL)
    out["ARX"] = _fit_predict(X, y, tgt, b, LinearRegression())

    extra = EXOG_ROLL + ["sm_roll7", "sm_roll30", "doy_sin", "doy_cos"]
    X, y, tgt = tabular_design(feat, H, 7, exog=EXOG, extra=extra)
    if "RandomForest" in config.ML_MODELS:
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5,
                                   n_jobs=config.ML_THREADS, random_state=config.SEED)
        out["RandomForest"] = _fit_predict(X, y, tgt, b, rf)
    if "XGBoost" in config.ML_MODELS:
        from xgboost import XGBRegressor
        trm = (tgt < b[1]).values
        n_tr = int(trm.sum()); cut = int(n_tr * 0.85)
        idx = np.where(trm)[0]
        xgb = XGBRegressor(n_estimators=600, max_depth=4, learning_rate=0.03, subsample=0.8,
                           colsample_bytree=0.8, n_jobs=config.ML_THREADS, random_state=config.SEED,
                           early_stopping_rounds=40)
        xgb.fit(X.iloc[idx[:cut]], y.iloc[idx[:cut]],
                eval_set=[(X.iloc[idx[cut:]], y.iloc[idx[cut:]])], verbose=False)
        out["XGBoost"] = pd.Series(xgb.predict(X), index=X.index)
    return out, p
