"""
Additional classical machine-learning comparison models (reference models, NOT RAWSE base
learners). Every model is a direct H-step forecast issued on day t for day t + H and uses
the SAME tabular design as RandomForest / XGBoost (7 soil-moisture lags, 3 lags of rain,
ET0, T, RH, Rs, wind, rolling rain / API / water balance, rolling soil moisture, day-of-year),
so the comparison is like-for-like.

Leakage rules (same as the rest of the pipeline):
  * fitted on TRAIN target dates only;
  * feature scaling and target scaling are inside a Pipeline / TransformedTargetRegressor,
    so their statistics come from training rows only;
  * early stopping of LightGBM / CatBoost uses the LAST 15 % of the training block in time
    order; the MLP uses its internal 15 % hold-out of training rows. The validation,
    calibration and test blocks are never seen during fitting.
"""
import time

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

import config
from rawse.data import EXOG, EXOG_ROLL, tabular_design
from rawse.utils import get_logger

log = get_logger()
ML_EXTRA = EXOG_ROLL + ["sm_roll7", "sm_roll30", "doy_sin", "doy_cos"]


def ml_design(feat, H):
    """Same design matrix as RandomForest / XGBoost in models_ref.py."""
    return tabular_design(feat, H, 7, exog=EXOG, extra=ML_EXTRA)


def _scaled(est):
    """Standardise X and y on training rows (needed by distance / kernel / gradient models)."""
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), est),
                                      transformer=StandardScaler())


def _available(name):
    if name == "LightGBM":
        try:
            import lightgbm  # noqa: F401
            return True
        except ImportError:
            return False
    if name == "CatBoost":
        try:
            import catboost  # noqa: F401
            return True
        except ImportError:
            return False
    return True


def build(name):
    s = config.SEED
    tscv = TimeSeriesSplit(5)
    if name == "LinearRegression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 3, 30), cv=tscv))
    if name == "Lasso":
        return _scaled(LassoCV(alphas=np.logspace(-6, 0, 40), cv=tscv, max_iter=20000, random_state=s))
    if name == "ElasticNet":
        return _scaled(ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], alphas=np.logspace(-6, 0, 30), cv=tscv,
                                    max_iter=20000, random_state=s))
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15, weights="distance"))
    if name == "SVR":
        return _scaled(SVR(kernel="rbf", C=3.0, epsilon=0.02, gamma="scale", cache_size=500,
                           max_iter=2_000_000))
    if name == "DecisionTree":
        return DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=s)
    if name == "ExtraTrees":
        return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                                   n_jobs=config.ML_THREADS, random_state=s)
    if name == "GradientBoosting":
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                             min_samples_leaf=20, l2_regularization=1e-3,
                                             early_stopping=False, random_state=s)
    if name == "AdaBoost":
        return AdaBoostRegressor(DecisionTreeRegressor(max_depth=6, min_samples_leaf=10),
                                 n_estimators=200, learning_rate=0.05, random_state=s)
    if name == "MLP":
        return _scaled(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-4, learning_rate_init=1e-3,
                                    max_iter=400, early_stopping=True, validation_fraction=0.15,
                                    n_iter_no_change=15, shuffle=True, random_state=s))
    raise ValueError(name)


def _fit_es(name, X, y, tr_idx):
    """LightGBM / CatBoost with early stopping on the last 15 % of TRAINING rows (time order)."""
    cut = int(len(tr_idx) * 0.85)
    a, b = tr_idx[:cut], tr_idx[cut:]
    if name == "LightGBM":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=31, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                              random_state=config.SEED, n_jobs=config.ML_THREADS, verbose=-1)
        m.fit(X.iloc[a], y.iloc[a], eval_set=[(X.iloc[b], y.iloc[b])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        return m
    if name == "CatBoost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=6, loss_function="RMSE",
                              random_seed=config.SEED, verbose=False, thread_count=config.ML_THREADS)
        m.fit(X.iloc[a], y.iloc[a], eval_set=(X.iloc[b], y.iloc[b]), early_stopping_rounds=50)
        return m
    raise ValueError(name)


def importance(model, cols):
    """Native feature importance when the model has one (trees) or |standardised coef| (linear)."""
    est = model
    if isinstance(est, TransformedTargetRegressor):
        est = est.regressor_
    if hasattr(est, "steps"):
        est = est.steps[-1][1]
    if hasattr(est, "feature_importances_"):
        v = np.asarray(est.feature_importances_, float)
    elif hasattr(est, "coef_"):
        v = np.abs(np.ravel(est.coef_))
    else:
        return None
    if len(v) != len(cols) or v.sum() == 0:
        return None
    return pd.Series(v / v.sum(), index=cols)


def extra_ml_forecasts(feat, H, b, names):
    """Returns (DataFrame indexed by ISSUE date, {model: seconds}, importance DataFrame)."""
    X, y, tgt = ml_design(feat, H)
    trm = (tgt < b[1]).values
    tr_idx = np.where(trm)[0]
    out = pd.DataFrame(index=feat.index)
    times, imps = {}, []
    for name in names:
        if not _available(name):
            log.info(f"[ml] {name} not installed -> skipped (pip install {name.lower()})")
            continue
        t0 = time.time()
        try:
            if name in ("LightGBM", "CatBoost"):
                m = _fit_es(name, X, y, tr_idx)
            else:
                m = build(name)
                idx = tr_idx
                if name == "SVR" and len(idx) > config.SVR_MAX_TRAIN:
                    idx = idx[-config.SVR_MAX_TRAIN:]          # most recent training rows
                m.fit(X.iloc[idx], y.iloc[idx])
            out[name] = pd.Series(m.predict(X), index=X.index)
        except Exception as e:                                  # never stop the whole run
            log.warning(f"[ml] {name} H{H} failed: {e}")
            continue
        times[name] = time.time() - t0
        log.info(f"[ml] H{H} {name}: fitted in {times[name]:.0f}s")
        imp = importance(m, list(X.columns))
        if imp is not None:
            imps.append(imp.rename(name))
    I = pd.concat(imps, axis=1) if imps else pd.DataFrame()
    return out, times, I


def ref_tree_importance(feat, H, b):
    """Refits RandomForest and XGBoost exactly as in models_ref.py (same design, seed and
    settings) only to read their native feature importances (used in T60 / F50)."""
    from sklearn.ensemble import RandomForestRegressor
    X, y, tgt = ml_design(feat, H)
    trm = (tgt < b[1]).values
    tr_idx = np.where(trm)[0]
    imps = []
    if "RandomForest" in config.ML_MODELS:
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5,
                                   n_jobs=config.ML_THREADS, random_state=config.SEED).fit(X[trm], y[trm])
        imps.append(importance(rf, list(X.columns)).rename("RandomForest"))
    if "XGBoost" in config.ML_MODELS:
        from xgboost import XGBRegressor
        cut = int(len(tr_idx) * 0.85)
        xgb = XGBRegressor(n_estimators=600, max_depth=4, learning_rate=0.03, subsample=0.8,
                           colsample_bytree=0.8, n_jobs=config.ML_THREADS, random_state=config.SEED,
                           early_stopping_rounds=40)
        xgb.fit(X.iloc[tr_idx[:cut]], y.iloc[tr_idx[:cut]],
                eval_set=[(X.iloc[tr_idx[cut:]], y.iloc[tr_idx[cut:]])], verbose=False)
        imps.append(importance(xgb, list(X.columns)).rename("XGBoost"))
    return pd.concat(imps, axis=1) if imps else pd.DataFrame()
