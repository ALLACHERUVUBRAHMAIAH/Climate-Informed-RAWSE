"""
STEP 10 - Full machine-learning model comparison and diagnostic plots (NEW).

For EVERY model (statistical references, classical ML, deep learners, ensembles), EVERY
district and EVERY horizon, on the test block:

  Tables
    T54  full metric set per model x district x horizon (RMSE, MSE, MAE, MedAE, MaxAE, MAPE,
         sMAPE, NRMSE, R2/NSE, r, r^2, KGE, Willmott d, Bias, PBIAS, explained variance,
         skill vs persistence)
    T55  district-mean and pooled metrics per horizon with ranks (overall model ranking)
    T56  residual diagnostics (mean, SD, skewness, kurtosis, Jarque-Bera, Ljung-Box,
         Durbin-Watson, lag-1 autocorrelation)
    T57  validation vs test error (generalisation gap / over-fitting check)
    T58  computational cost (training seconds, trainable parameters)
    T59  hyper-parameters of every model
    T60  feature importance of tree / linear ML models (mean over districts)
    T61  RMSE of every model by season
    T62  Diebold-Mariano-HLN (HAC, Holm) of RAWSE vs every model

  Figures (sub-folders of outputs/figures/)
    F38  actual vs predicted time series, one panel per model     (each district x horizon)
    F39  observed vs predicted scatter + 1:1 + fit, one panel/model (each district x horizon)
    F40  residuals vs predicted, one panel per model              (each district x horizon)
    F41  residual time series, one panel per model                (each district x horizon)
    F42  residual histogram + normal curve, one panel per model   (each district x horizon)
    F43  residual Q-Q plot, one panel per model                   (each district x horizon)
    F44  residual autocorrelation (ACF), one panel per model      (each horizon)
    F45  radar charts: key models per horizon, per district, and every model
    F46  Taylor diagrams (each horizon: 7 districts + pooled)
    F47  metric heat-maps model x district (each horizon) and model x horizon
    F48  bar-chart comparison of RMSE / MAE / R2 / KGE (each horizon)
    F49  absolute-error box plots by model (each horizon)
    F50  CDF of absolute errors (each horizon)
    F51  feature importance of tree / linear ML models (each horizon)
    F52  learning curves (train / validation loss) of the deep models (each district x horizon)
    F53  observed vs predicted density for each model across all horizons
    F54  RMSE by season heat-map (each horizon)
    F55  RMSE / MAE / R2 / KGE versus lead time for every model

  Proposed model only (outputs/figures/RAWSE_proposed_model/), every district x every horizon:
    R01  actual vs predicted, full test period (grid: districts x horizons)
    R02  actual vs predicted, one-year zoom (grid)
    R03  observed vs predicted scatter (grid)
    R04  residuals vs predicted (grid)
    R05  residual time series (grid)
    R06  residual histograms (grid)
    R07  residual Q-Q plots (grid)
    R08  actual vs predicted, one file per district x horizon (full period + zoom)
    R09  RMSE / MAE / R2 / KGE versus lead time, one line per district
    R10  RMSE / MAE / R2 / KGE heat-maps, district x horizon (colour only)
    R11  radar per district: RAWSE profile at each horizon
    R12  RAWSE improvement over every other model, model x horizon heat-map (colour only)
  No performance numbers are written on any figure; all values are in the tables.
"""
import glob
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats as SS

import config
from rawse import common as C
from rawse.ensemble import ABLATION_ONLY, VARIANTS

CMP_VARIANTS = [v for v in VARIANTS if v not in ABLATION_ONLY]   # RAWSE = gated version
from rawse.plotstyle import plt, style
from rawse.utils import MANIFEST, get_logger, save_table, season_of

log = get_logger()

ORDER = (["Persistence", "Climatology", "AR", "ARX", "LinearRegression", "Ridge", "Lasso",
          "ElasticNet", "KNN", "SVR", "DecisionTree", "RandomForest", "ExtraTrees",
          "GradientBoosting", "AdaBoost", "XGBoost", "LightGBM", "CatBoost", "MLP",
          "GRU_SMonly"] + config.DEEP_MODELS + ["BiLSTM", "Attention_LSTM", "Transformer"]
         + CMP_VARIANTS)
FAMILY = {**{m: "Statistical reference" for m in ["Persistence", "Climatology", "AR", "ARX"]},
          **{m: "Classical ML" for m in ["LinearRegression", "Ridge", "Lasso", "ElasticNet", "KNN",
                                          "SVR", "DecisionTree", "RandomForest", "ExtraTrees",
                                          "GradientBoosting", "AdaBoost", "XGBoost", "LightGBM",
                                          "CatBoost", "MLP"]},
          **{m: "Deep learning" for m in ["GRU_SMonly"] + config.DEEP_MODELS
             + ["BiLSTM", "Attention_LSTM", "Transformer"]},
          **{m: "Ensemble" for m in VARIANTS}}
LOWER_BETTER = ["RMSE", "MAE", "MAPE", "abs_Bias"]
HIGHER_BETTER = ["R2", "KGE", "Willmott_d", "r"]
RADAR_METRICS = ["RMSE", "MAE", "MAPE", "abs_Bias", "R2", "KGE", "Willmott_d", "r"]
RADAR_LABELS = {"RMSE": "RMSE", "MAE": "MAE", "MAPE": "MAPE", "abs_Bias": "|Bias|", "R2": "R²/NSE",
                "KGE": "KGE", "Willmott_d": "Willmott d", "r": "Pearson r"}
SUB = {"F38": "F38_actual_vs_predicted", "F39": "F39_scatter_observed_vs_predicted",
       "F40": "F40_residuals_vs_predicted", "F41": "F41_residual_timeseries",
       "F42": "F42_residual_histograms", "F43": "F43_residual_QQ", "F44": "F44_residual_ACF",
       "F45": "F45_radar_charts", "F46": "F46_Taylor_diagrams", "F47": "F47_metric_heatmaps",
       "F48": "F48_metric_bar_charts", "F49": "F49_error_boxplots", "F50": "F50_error_CDF",
       "F51": "F51_feature_importance", "F52": "F52_learning_curves",
       "F53": "F53_scatter_by_model_all_horizons", "F54": "F54_RMSE_by_season",
       "F55": "F55_metrics_vs_horizon", "R": "RAWSE_proposed_model"}


# ============================================================== metrics
def ext_metrics(y, p, y_pers=None):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    e = p - y
    mse = float(np.mean(e ** 2)); rmse = np.sqrt(mse)
    mo, so, mp_, sp = y.mean(), y.std(), p.mean(), p.std()
    r = float(np.corrcoef(y, p)[0, 1]) if so > 0 and sp > 0 else np.nan
    kge = 1 - np.sqrt((r - 1) ** 2 + (sp / so - 1) ** 2 + (mp_ / mo - 1) ** 2)
    d = 1 - np.sum(e ** 2) / np.sum((np.abs(p - mo) + np.abs(y - mo)) ** 2)
    out = dict(n=int(len(y)), RMSE=rmse, MSE=mse, MAE=float(np.mean(np.abs(e))),
               MedAE=float(np.median(np.abs(e))), MaxAE=float(np.max(np.abs(e))),
               MAPE=float(100 * np.mean(np.abs(e / y))),
               sMAPE=float(100 * np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(p)))),
               NRMSE_pct=float(100 * rmse / mo), R2=float(1 - np.sum(e ** 2) / np.sum((y - mo) ** 2)),
               r=r, r2=r ** 2, KGE=float(kge), Willmott_d=float(d), Bias=float(e.mean()),
               abs_Bias=float(abs(e.mean())), PBIAS_pct=float(100 * e.sum() / y.sum()),
               ExplainedVar=float(1 - np.var(e) / np.var(y)), sd_ratio=float(sp / so))
    if y_pers is not None:
        yp = np.asarray(y_pers, float)[ok]
        out["SS_vs_persistence"] = float(1 - mse / np.mean((yp - y) ** 2))
    return out


ACTIVE = set(["Persistence", "Climatology", "AR", "ARX", "GRU_SMonly"] + config.ML_MODELS
             + config.EXTRA_ML_MODELS + config.DEEP_MODELS + config.EXTRA_DEEP_MODELS + CMP_VARIANTS)


def models_in(frame):
    """Models shown in step 10-12: only those configured in config.py. Columns left in the
    prediction files by an earlier version (e.g. LightGBM, MLP) are ignored."""
    cols = set(frame.columns)
    return [m for m in ORDER if m in cols and m in ACTIVE and frame[m].notna().sum() > 10]


# ============================================================== figure helpers
def _save(fig, fid, sub, name, caption, refs="new ML comparison"):
    d = os.path.join(config.FIG_DIR, sub); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{fid}_{name}.png")
    fig.savefig(path, dpi=config.DIAG_DPI, bbox_inches="tight")
    plt.close(fig)
    return dict(kind="figure", id=f"{fid}_{name}", file=os.path.relpath(path, config.OUT_DIR),
                caption=caption, answers_reviewer_comments=refs)


def _register_many(rows):
    if not rows:
        return
    new = pd.DataFrame(rows)
    old = pd.read_csv(MANIFEST) if os.path.exists(MANIFEST) else pd.DataFrame(columns=new.columns)
    old = old[~old["id"].isin(new["id"])]
    pd.concat([old, new], ignore_index=True).sort_values(["kind", "id"]).to_csv(MANIFEST, index=False)


def _grid(n, w=3.6, h=2.9):
    nc = 5 if n > 12 else 4 if n > 6 else 3
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(w * nc, h * nr), squeeze=False)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    return fig, list(axs.flat)


def _c(m):
    return style(m)["color"] if m != "Observed" else "#000000"


def acf(x, nlags=30):
    x = np.asarray(x, float) - np.nanmean(x); x = x[np.isfinite(x)]
    den = np.sum(x ** 2)
    return np.array([1.0] + [np.sum(x[k:] * x[:-k]) / den for k in range(1, nlags + 1)])


# ============================================================== per district x horizon grids
def _district_horizon_figs(args):
    """Runs in a worker process: all per-(district, horizon) grids for one file."""
    d, H, path, hist = args
    import matplotlib
    matplotlib.use("Agg")
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
    f = pd.read_csv(path, parse_dates=["issue_date", "target_date"])
    f = f[f["split"] == config.DIAG_SPLIT].reset_index(drop=True)
    ms = models_in(f); y = f["y_obs"].to_numpy(); t = f["target_date"]
    tag = f"{d}_H{H}"; rows = []
    lo, hi = np.nanmin(y), np.nanmax(y); pad = 0.03 * (hi - lo)

    # F38 actual vs predicted (time series)
    fig, axs = _grid(len(ms), 4.6, 2.6)
    for ax, m in zip(axs, ms):
        ax.plot(t, y, color="k", lw=0.8, label="Observed")
        ax.plot(t, f[m], color=_c(m), lw=0.8, alpha=0.85, label=m)
        ax.set_title(m)
        ax.tick_params(axis="x", labelrotation=30)
    fig.suptitle(f"Actual vs predicted, {d}, H{H} (test period; black = observed)", y=1.0)
    fig.tight_layout()
    rows.append(_save(fig, f"F38_{tag}", SUB["F38"], "actual_vs_predicted",
                      f"Observed vs forecast root-zone wetness for every model, {d}, H{H}, test"))

    # F38z one-year zoom (monsoon to post-monsoon of a middle test year)
    yrs = sorted(set(t.dt.year)); yz = yrs[len(yrs) // 2]
    z = (t >= f"{yz}-05-01") & (t <= f"{yz}-12-31")
    if z.sum() > 30:
        fig, axs = _grid(len(ms), 4.6, 2.6)
        for ax, m in zip(axs, ms):
            ax.plot(t[z], y[z], color="k", lw=1.2, label="Observed")
            ax.plot(t[z], f.loc[z, m], color=_c(m), lw=1.1, ls="--", label=m)
            ax.set_title(m); ax.tick_params(axis="x", labelrotation=30)
        fig.suptitle(f"Actual vs predicted, zoom May-Dec {yz}, {d}, H{H} (black = observed, dashed = model)", y=1.0)
        fig.tight_layout()
        rows.append(_save(fig, f"F38z_{tag}", SUB["F38"], f"actual_vs_predicted_zoom_{yz}",
                          f"Observed vs forecast, May-Dec {yz} zoom, every model, {d}, H{H}"))

    # F39 scatter
    fig, axs = _grid(len(ms), 3.2, 3.2)
    for ax, m in zip(axs, ms):
        p = f[m].to_numpy(); ok = np.isfinite(p)
        ax.scatter(y[ok], p[ok], s=3, alpha=0.35, color=_c(m), edgecolors="none")
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1)
        if ok.sum() > 2:
            sl, ic = np.polyfit(y[ok], p[ok], 1)
            xx = np.array([lo, hi]); ax.plot(xx, sl * xx + ic, color="#D55E00", lw=1.2)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(m); ax.set_xlabel("Observed"); ax.set_ylabel("Predicted")
    fig.suptitle(f"Observed vs predicted, {d}, H{H} (dashed = 1:1, red = least-squares fit)", y=1.0)
    fig.tight_layout()
    rows.append(_save(fig, f"F39_{tag}", SUB["F39"], "scatter",
                      f"Scatter of observed vs predicted with 1:1 line and fit, {d}, H{H}"))

    # F40 residual vs predicted
    fig, axs = _grid(len(ms), 3.4, 2.8)
    for ax, m in zip(axs, ms):
        p = f[m].to_numpy(); e = p - y
        ax.scatter(p, e, s=3, alpha=0.35, color=_c(m), edgecolors="none"); ax.axhline(0, color="k", lw=1)
        ax.set_title(m); ax.set_xlabel("Predicted"); ax.set_ylabel("Residual (pred - obs)")
    fig.suptitle(f"Residuals vs predicted, {d}, H{H}", y=1.0); fig.tight_layout()
    rows.append(_save(fig, f"F40_{tag}", SUB["F40"], "residuals_vs_predicted",
                      f"Residual vs predicted value (heteroscedasticity check), {d}, H{H}"))

    # F41 residual time series
    fig, axs = _grid(len(ms), 4.6, 2.4)
    for ax, m in zip(axs, ms):
        e = f[m].to_numpy() - y
        ax.plot(t, e, color=_c(m), lw=0.6); ax.axhline(0, color="k", lw=0.8)
        ax.set_title(m); ax.tick_params(axis="x", labelrotation=30)
    fig.suptitle(f"Residual time series (pred - obs), {d}, H{H}", y=1.0); fig.tight_layout()
    rows.append(_save(fig, f"F41_{tag}", SUB["F41"], "residual_timeseries",
                      f"Residuals over the test period, {d}, H{H}"))

    # F42 residual histograms
    fig, axs = _grid(len(ms), 3.2, 2.6)
    for ax, m in zip(axs, ms):
        e = f[m].to_numpy() - y; e = e[np.isfinite(e)]
        ax.hist(e, bins=50, density=True, color=_c(m), alpha=0.7, edgecolor="none")
        xs = np.linspace(e.min(), e.max(), 200)
        if e.std() > 0:
            ax.plot(xs, SS.norm.pdf(xs, e.mean(), e.std()), "k-", lw=1)
        ax.axvline(0, color="0.4", lw=0.8, ls="--")
        ax.set_title(m)
    fig.suptitle(f"Residual distributions with fitted normal, {d}, H{H}", y=1.0); fig.tight_layout()
    rows.append(_save(fig, f"F42_{tag}", SUB["F42"], "residual_histograms",
                      f"Residual histograms with normal density, {d}, H{H}"))

    # F43 Q-Q
    fig, axs = _grid(len(ms), 3.0, 3.0)
    for ax, m in zip(axs, ms):
        e = f[m].to_numpy() - y; e = np.sort(e[np.isfinite(e)])
        q = SS.norm.ppf((np.arange(1, len(e) + 1) - 0.5) / len(e))
        ax.scatter(q, (e - e.mean()) / (e.std() or 1), s=3, color=_c(m), edgecolors="none")
        ax.plot([-4, 4], [-4, 4], "k--", lw=1); ax.set_title(m)
        ax.set_xlabel("Normal quantile"); ax.set_ylabel("Std. residual")
    fig.suptitle(f"Normal Q-Q plots of residuals, {d}, H{H}", y=1.0); fig.tight_layout()
    rows.append(_save(fig, f"F43_{tag}", SUB["F43"], "residual_QQ",
                      f"Q-Q plots of standardised residuals, {d}, H{H}"))

    # F52 learning curves
    if hist:
        names = [m for m in ORDER if m in hist]
        fig, axs = _grid(len(names), 3.4, 2.7)
        for ax, m in zip(axs, names):
            h = np.asarray(hist[m], float)
            ax.plot(h[:, 0], h[:, 1], "-o", ms=2.5, color="#0072B2", label="train")
            ax.plot(h[:, 0], h[:, 2], "-s", ms=2.5, color="#D55E00", label="validation")
            ax.axvline(h[np.argmin(h[:, 2]), 0], color="0.5", ls=":", lw=1)
            ax.set_yscale("log"); ax.set_title(m); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (scaled)")
        axs[0].legend()
        fig.suptitle(f"Learning curves (dotted = early-stopping epoch), {d}, H{H}", y=1.0); fig.tight_layout()
        rows.append(_save(fig, f"F52_{tag}", SUB["F52"], "learning_curves",
                          f"Training and validation loss per epoch, {d}, H{H}"))
    return rows


# ============================================================== main
def _extra_json(d, H):
    p = os.path.join(config.CACHE_DIR, f"extra_{d}_H{H}.json")
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return {}


def run():
    P = C.load_all("test")
    if not P:
        log.warning("[diagnostics] no ensemble files found; run steps 2-3 first"); return
    PV = C.load_all("val")
    dists = sorted({d for d, _ in P}); Hs = sorted({h for _, h in P})
    allm = [m for m in ORDER if any(m in models_in(f) for f in P.values())]
    log.info(f"[diagnostics] {len(allm)} models: {', '.join(allm)}")

    # ---------------------------------------------------------------- T54 full metrics
    rows = []
    for (d, H), f in P.items():
        for m in models_in(f):
            rows.append(dict(district=d, H=H, model=m, family=FAMILY.get(m, ""),
                             **ext_metrics(f["y_obs"], f[m], f["Persistence"])))
    M = pd.DataFrame(rows)
    save_table(M, "T54", "all_models_full_metrics_by_district_horizon",
               "Every model x district x horizon on the test block: RMSE, MSE, MAE, MedAE, MaxAE, "
               "MAPE, sMAPE, NRMSE, R2 (=NSE), Pearson r and r2, KGE, Willmott d, Bias, PBIAS, "
               "explained variance, SD ratio and MSE skill vs persistence", "new ML comparison")

    # ---------------------------------------------------------------- T55 ranking
    keys = ["RMSE", "MAE", "MAPE", "R2", "r", "KGE", "Willmott_d", "Bias", "abs_Bias",
            "NRMSE_pct", "SS_vs_persistence"]
    DMn = M.groupby(["H", "model", "family"])[keys].mean().reset_index()
    rows = []
    for H in Hs:
        g = DMn[DMn.H == H].copy()
        ys, ps = {}, {}
        for m in g.model:
            yy, pp = [], []
            for d in dists:
                f = P.get((d, H))
                if f is not None and m in f:
                    yy.append(f["y_obs"].to_numpy()); pp.append(f[m].to_numpy())
            pm = ext_metrics(np.concatenate(yy), np.concatenate(pp))
            ys[m] = pm["RMSE"]; ps[m] = pm["R2"]
        g["pooled_RMSE"] = g.model.map(ys); g["pooled_R2"] = g.model.map(ps)
        rk = pd.DataFrame({k: g[k].rank(ascending=k in LOWER_BETTER) for k in RADAR_METRICS})
        g["rank_RMSE"] = g["RMSE"].rank().astype(int)
        g["mean_rank_8_metrics"] = rk.mean(1)
        g["overall_rank"] = g["mean_rank_8_metrics"].rank(method="min").astype(int)
        rows.append(g.sort_values("overall_rank"))
    T55 = pd.concat(rows)
    save_table(T55, "T55", "all_models_ranking_by_horizon",
               "District-mean metrics per horizon, pooled RMSE/R2, rank by RMSE, and the overall "
               "rank = mean rank over RMSE, MAE, MAPE, |Bias|, R2, KGE, Willmott d and r",
               "new ML comparison")

    # ---------------------------------------------------------------- T56 residual diagnostics
    rows = []
    for (d, H), f in P.items():
        for m in models_in(f):
            e = (f[m] - f["y_obs"]).to_numpy(); e = e[np.isfinite(e)]
            jb = SS.jarque_bera(e)
            r = acf(e, 10)
            n = len(e)
            q = n * (n + 2) * np.sum(r[1:] ** 2 / (n - np.arange(1, 11)))
            rows.append(dict(district=d, H=H, model=m, mean=e.mean(), sd=e.std(ddof=1),
                             skewness=SS.skew(e), excess_kurtosis=SS.kurtosis(e),
                             JarqueBera=jb[0], JarqueBera_p=jb[1], acf_lag1=r[1],
                             LjungBox_Q10=q, LjungBox_p=float(SS.chi2.sf(q, 10)),
                             DurbinWatson=float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))))
    RD = pd.DataFrame(rows)
    save_table(RD, "T56", "residual_diagnostics_all_models",
               "Residual mean, SD, skewness, excess kurtosis, Jarque-Bera normality test, lag-1 "
               "autocorrelation, Ljung-Box Q(10) and Durbin-Watson for every model, district and "
               "horizon (test). Direct H-step forecasts with H > 1 overlap, so residual "
               "autocorrelation is expected for H > 1.", "new ML comparison")

    # ---------------------------------------------------------------- T57 val vs test
    rows = []
    for (d, H), f in P.items():
        fv = PV.get((d, H))
        if fv is None:
            continue
        for m in models_in(f):
            if m not in fv or fv[m].notna().sum() < 10:
                continue
            rv = ext_metrics(fv["y_obs"], fv[m]); rt = ext_metrics(f["y_obs"], f[m])
            rows.append(dict(district=d, H=H, model=m, val_RMSE=rv["RMSE"], test_RMSE=rt["RMSE"],
                             val_R2=rv["R2"], test_R2=rt["R2"]))
    VT = pd.DataFrame(rows)
    if len(VT):
        VT = VT.groupby(["H", "model"])[["val_RMSE", "test_RMSE", "val_R2", "test_R2"]].mean().reset_index()
        VT["test_over_val_RMSE"] = VT.test_RMSE / VT.val_RMSE
        save_table(VT, "T57", "validation_vs_test_generalisation",
                   "District-mean RMSE and R2 on the validation and test blocks. Ratios near 1 "
                   "indicate no over-fitting to the validation block (ensemble weights and early "
                   "stopping use validation).", "new ML comparison")

    # ---------------------------------------------------------------- T58 cost
    rows = []
    for (d, H) in P:
        ex = _extra_json(d, H)
        for m, s in ex.get("fit_seconds", {}).items():
            rows.append(dict(district=d, H=H, model=m, fit_seconds=s,
                             n_params=ex.get("n_params", {}).get(m, np.nan)))
    if rows:
        CT = pd.DataFrame(rows).groupby(["H", "model"]).agg(
            mean_fit_seconds=("fit_seconds", "mean"), n_params=("n_params", "max")).reset_index()
        save_table(CT, "T58", "computational_cost",
                   "Mean training time per district (seconds, hardware of this run) and trainable "
                   "parameters of the deep models. Models whose forecasts were reused from an "
                   "earlier run have no timing.", "new ML comparison")

    # ---------------------------------------------------------------- T59 hyper-parameters
    tr = config.TRAIN
    hp = [("Persistence", "y(t+H) = y(t)"), ("Climatology", "day-of-year mean of training years"),
          ("AR", f"OLS on sm lags, order p by BIC (1..{config.AR_MAX_P}) on training rows"),
          ("ARX", f"AR(p) + {config.ARX_EXOG_LAGS} lags of rain, ET0, T, RH, Rs, wind + rolling rain/API/water balance"),
          ("LinearRegression", "OLS, standardised inputs (ML design: 7 sm lags + 3 lags x 6 met + 8 extras)"),
          ("Ridge", "RidgeCV, alpha in 10^-4..10^3 (30), 5-fold time-series CV on training rows"),
          ("Lasso", "LassoCV, 40 alphas, 5-fold time-series CV, standardised X and y"),
          ("ElasticNet", "ElasticNetCV, l1_ratio {0.2,0.5,0.8}, 30 alphas, 5-fold time-series CV"),
          ("KNN", "k = 15, distance weights, standardised inputs"),
          ("SVR", f"RBF kernel, C = 3, epsilon = 0.02 (standardised y), gamma = scale, last {config.SVR_MAX_TRAIN} training rows"),
          ("DecisionTree", "max_depth 10, min_samples_leaf 10"),
          ("RandomForest", "200 trees, min_samples_leaf 5, max_features 0.5"),
          ("ExtraTrees", "300 trees, min_samples_leaf 5, max_features 0.5"),
          ("GradientBoosting", "HistGradientBoosting, 400 iterations, lr 0.05, 31 leaves, min leaf 20, L2 1e-3"),
          ("AdaBoost", "200 x depth-6 trees, lr 0.05"),
          ("XGBoost", "600 trees, depth 4, lr 0.03, subsample 0.8, colsample 0.8, early stop 40 (last 15% of train)"),
          ("LightGBM", "<=1500 trees, 31 leaves, lr 0.03, subsample 0.8, colsample 0.8, early stop 50 (last 15% of train)"),
          ("CatBoost", "<=1500 iterations, depth 6, lr 0.03, early stop 50 (last 15% of train)"),
          ("MLP", "64-32 ReLU, Adam lr 1e-3, alpha 1e-4, early stopping (15% of train), standardised X and y"),
          ("GRU_SMonly", f"GRU, inputs = soil moisture + day-of-year only, hidden {tr['hidden']}"),
          ("LSTM", f"1 layer, hidden {tr['hidden']}"), ("GRU", f"1 layer, hidden {tr['hidden']}"),
          ("TCN", f"4 causal dilated conv blocks (1,2,4,8), {tr['filters']} filters, kernel {tr['kernel']}"),
          ("CNN", f"2 conv layers, {tr['filters']} filters, kernel {tr['kernel']}"),
          ("CNN_LSTM", f"conv ({tr['filters']} filters) + LSTM (hidden {tr['hidden']})"),
          ("BiLSTM", f"bidirectional LSTM, hidden {tr['hidden']} per direction"),
          ("Attention_LSTM", f"LSTM hidden {tr['hidden']} + additive temporal attention"),
          ("Transformer", "2 encoder layers, d_model 32, 4 heads, FF 64, learned positions"),
          ("Ens_Mean", "equal weights over the 5 base learners"),
          ("Ens_InvRMSE", "weights proportional to 1 / validation RMSE"),
          ("Ens_StackOnly", "convex least-squares stacking on validation (lambda = 1)"),
          ("Ens_RelOnly", "reliability softmax weights (lambda = 0)"),
          ("RAWSE", "lambda*stack + (1-lambda)*reliability, (lambda, tau) by blocked OOF on validation, validation gate"),
          ("RAWSE_Rolling", f"RAWSE weights re-estimated every 7 days from last {config.ROLLING_WINDOW_DAYS} verified forecasts")]
    deep_common = (f"deep nets: window {config.WINDOW} d, AdamW lr {tr['lr']}, weight decay {tr['weight_decay']}, "
                   f"batch {tr['batch_size']}, <= {tr['epochs']} epochs, early stopping patience {tr['patience']} "
                   f"on validation, dropout {tr['dropout']}, target = {config.TARGET_MODE}, {config.MC_PASSES} MC-dropout passes")
    if config.USE_BAYESIAN_OPT:
        deep_common = ("deep nets: hidden units, layers, dropout, learning rate, batch size (and kernel / TCN "
                       "blocks) tuned per district and horizon by Bayesian optimisation (Optuna TPE, "
                       f"{config.HPO_TRIALS} trials; best values in T71/T72; the sizes above are the untuned "
                       f"defaults); window {config.WINDOW} d, AdamW weight decay {tr['weight_decay']}, "
                       f"<= {tr['epochs']} epochs, early stopping patience {tr['patience']}, "
                       f"target = {config.TARGET_MODE}, {config.MC_PASSES} MC-dropout passes")
        from rawse import hpo; hpo.report()
    HP = pd.DataFrame([dict(model=m, family=FAMILY.get(m, ""), settings=s,
                            shared=deep_common if FAMILY.get(m) == "Deep learning" else "")
                       for m, s in hp if m in allm])
    save_table(HP, "T59", "hyperparameters_all_models", "Settings of every model in the comparison",
               "new ML comparison, reproducibility")

    # ---------------------------------------------------------------- T60 feature importance
    FI = []
    for (d, H) in P:
        p = os.path.join(config.CACHE_DIR, f"featimp_{d}_H{H}.csv")
        if os.path.exists(p):
            t = pd.read_csv(p, index_col=0).stack().rename("importance").reset_index()
            t.columns = ["feature", "model", "importance"]; t["district"] = d; t["H"] = H
            FI.append(t)
    if FI:
        FI = pd.concat(FI).groupby(["H", "model", "feature"]).importance.mean().reset_index()
        save_table(FI, "T60", "feature_importance_ML_models",
                   "Native importance (trees: impurity/gain; linear: |standardised coefficient|), "
                   "normalised to sum 1, mean over districts", "new ML comparison, R1m8")
    else:
        FI = None

    # ---------------------------------------------------------------- T61 seasons
    rows = []
    for (d, H), f in P.items():
        s = season_of(f["target_date"])
        for m in models_in(f):
            for se in sorted(set(s)):
                k = s == se
                rows.append(dict(district=d, H=H, season=se, model=m,
                                 RMSE=float(np.sqrt(np.nanmean((f.loc[k, m] - f.loc[k, "y_obs"]) ** 2)))))
    SE = pd.DataFrame(rows).groupby(["H", "season", "model"]).RMSE.mean().reset_index()
    save_table(SE, "T61", "RMSE_by_season_all_models", "District-mean test RMSE by season, every model",
               "new ML comparison")

    # ---------------------------------------------------------------- T62 DM vs RAWSE
    from rawse.stats import dm_hln, holm
    rows = []
    for (d, H), f in P.items():
        e1 = (f.RAWSE - f.y_obs).to_numpy()
        for m in models_in(f):
            if m == "RAWSE":
                continue
            e2 = (f[m] - f.y_obs).to_numpy(); ok = np.isfinite(e2)
            if np.allclose(e1[ok], e2[ok]):
                continue
            st, pv, L = dm_hln(e1[ok], e2[ok], H)
            rows.append(dict(district=d, H=H, comparator=m, DM_HLN=st, p_value=pv,
                             pct_RMSE_reduction=100 * (1 - np.sqrt(np.mean(e1[ok] ** 2)) / np.sqrt(np.mean(e2[ok] ** 2)))))
    DM = pd.DataFrame(rows)
    DM["p_holm"] = np.nan
    for H in Hs:
        k = DM.H == H
        DM.loc[k, "p_holm"] = holm(DM.loc[k, "p_value"].to_numpy())
    DM["RAWSE_sig_better"] = (DM.DM_HLN < 0) & (DM.p_holm < 0.05)
    DM["RAWSE_sig_worse"] = (DM.DM_HLN > 0) & (DM.p_holm < 0.05)
    DMs = DM.groupby(["H", "comparator"]).agg(mean_pct_RMSE_reduction=("pct_RMSE_reduction", "mean"),
                                              districts_RAWSE_sig_better=("RAWSE_sig_better", "sum"),
                                              districts_RAWSE_sig_worse=("RAWSE_sig_worse", "sum"),
                                              n=("district", "count")).reset_index()
    save_table(DM, "T62", "Diebold_Mariano_RAWSE_vs_all_models",
               "DM-HLN (HAC) of RAWSE vs every model; Holm over all tests within a horizon "
               "(a larger family than T42, so p-values differ from T42)", "new ML comparison")
    save_table(DMs, "T62b", "Diebold_Mariano_RAWSE_vs_all_models_summary",
               "Mean % RMSE reduction of RAWSE and number of districts significantly better/worse",
               "new ML comparison")

    # ---------------------------------------------------------------- per district x horizon grids
    tasks = []
    for (d, H) in P:
        tasks.append((d, H, C.ens_path(d, H), _extra_json(d, H).get("history", {})))
    workers = int(os.environ.get("PLOT_WORKERS", min(8, os.cpu_count() or 2)))
    from rawse.runner import limit_threads
    limit_threads(workers)
    reg = []
    log.info(f"[diagnostics] {len(tasks)} district x horizon grid sets on {workers} worker(s)")
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_district_horizon_figs, tasks):
                reg += r
    else:
        for t in tasks:
            reg += _district_horizon_figs(t)
    _register_many(reg)
    log.info(f"[diagnostics] {len(reg)} per-district figures written")

    # ---------------------------------------------------------------- summary figures
    reg = _summary_figs(P, M, DMn, T55, SE, FI, dists, Hs, allm)
    reg += _rawse_figs(P, M, dists, Hs)
    _register_many(reg)
    log.info(f"[diagnostics] done ({len(reg)} summary figures)")


# ============================================================== summary figures
def _radar(ax, vals, labels, color, label, lw=1.6, fill=True):
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    v = list(vals) + [vals[0]]; a = ang + [ang[0]]
    ax.plot(a, v, color=color, lw=lw, label=label)
    if fill:
        ax.fill(a, v, color=color, alpha=0.08)
    ax.set_xticks(ang); ax.set_xticklabels(labels); ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["", "0.5", "", "1"], fontsize=8)


def _scores(tab, among=None):
    """Min-max scores (1 = best, 0 = worst) with bounds taken from the models in `among`
    (default: every model except Climatology, which is far worse than all others and would
    squeeze every other model to ~1). Values outside the bounds are clipped to [0, 1]."""
    among = [m for m in (among or [m for m in tab.index if m != "Climatology"]) if m in tab.index]
    S = pd.DataFrame(index=tab.index)
    for k in RADAR_METRICS:
        v = tab[k].astype(float); b = v.loc[among]
        rng = b.max() - b.min()
        if rng == 0 or not np.isfinite(rng):
            S[k] = 1.0
        elif k in LOWER_BETTER:
            S[k] = (b.max() - v) / rng
        else:
            S[k] = (v - b.min()) / rng
    return S.clip(0, 1)


def _taylor(ax_fig, pos, stats_, title):
    """Normalised Taylor diagram drawn in Cartesian form (x = s*r, y = s*sqrt(1-r^2), with
    s = SD/SD_obs) so it can be ZOOMED: correlations here are 0.99+, which a full quarter
    circle cannot resolve. Grey rays = correlation, dashed arc = SD of observations,
    dotted arcs = centred RMS difference around the observation star at (1, 0)."""
    ax = ax_fig.add_subplot(pos)
    s = stats_.sd_ratio.to_numpy(float); r = np.clip(stats_["r"].to_numpy(float), -1, 1)
    x, y = s * r, s * np.sqrt(1 - r ** 2)
    x0, x1 = min(x.min(), 1.0), max(x.max(), 1.0); px = 0.15 * (x1 - x0) + 1e-4
    y1 = max(y.max(), 1e-4) * 1.35
    X0, X1 = x0 - px, x1 + px
    for rr in [0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995]:
        th = np.arccos(rr); L = np.linspace(0, 2, 20001)
        xs, ys = L * np.cos(th), L * np.sin(th)
        k = (xs >= X0) & (xs <= X1) & (ys <= y1)
        if k.sum() > 1:
            ax.plot(xs, ys, color="0.75", lw=0.8)
            j = np.where(k)[0][-1]; ax.text(xs[j], ys[j], f"r={rr:g}", fontsize=7, color="0.35",
                                             ha="right", va="bottom")
    a = np.linspace(0, np.pi / 2, 2000)
    ax.plot(np.cos(a), np.sin(a), "k--", lw=1)
    span = max(X1 - X0, y1)
    for c in np.linspace(span / 4, span, 4):
        ax.plot(1 + c * np.cos(a * 2), c * np.sin(a * 2), color="0.6", lw=0.7, ls=":")
    ax.plot([1], [0], "k*", ms=13, clip_on=False, zorder=5)
    for m, xi, yi in zip(stats_.index, x, y):
        st = style(m)
        ax.plot(xi, yi, marker=st["marker"] or "o", color=st["color"], ms=8, ls="", label=m,
                mec="k", mew=0.4, zorder=4)
    ax.set_xlim(X0, X1); ax.set_ylim(0, y1)
    ax.set_xlabel("SD ratio x correlation"); ax.set_ylabel("SD ratio x sqrt(1 - r²)")
    ax.set_title(title)
    return ax


def _summary_figs(P, M, DMn, T55, SE, FI, dists, Hs, allm):
    reg = []
    key = [m for m in config.RADAR_MODELS if m in allm]

    for H in Hs:
        g = DMn[DMn.H == H].set_index("model")
        labels = [RADAR_LABELS[k] for k in RADAR_METRICS]

        # F45a key models overlay
        k = [m for m in key if m in g.index]
        S = _scores(g)
        Sk = _scores(g, k)
        fig = plt.figure(figsize=(10, 9)); ax = fig.add_subplot(111, projection="polar")
        for m in k:
            st = style(m); _radar(ax, Sk.loc[m, RADAR_METRICS].values, labels, st["color"], m,
                                  lw=2.8 if m == "RAWSE" else 1.5, fill=m == "RAWSE")
        ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0))
        ax.set_title(f"Radar comparison of key models, H{H}\n(each metric min-max scaled over these models: "
                     "1 = best, 0 = worst)", pad=20)
        reg.append(_save(fig, f"F45a_H{H}", SUB["F45"], "radar_key_models",
                         f"Radar chart of 8 metrics (district mean), key models, H{H}"))

        # F45b every model as small multiples
        n = len(S); nc = 6; nr = int(np.ceil(n / nc))
        fig = plt.figure(figsize=(3.3 * nc, 3.4 * nr))
        for i, m in enumerate(S.index):
            ax = fig.add_subplot(nr, nc, i + 1, projection="polar")
            st = style(m); _radar(ax, S.loc[m, RADAR_METRICS].values, labels, st["color"], m)
            ax.tick_params(labelsize=7); ax.set_title(m, fontsize=9, pad=10)
        fig.suptitle(f"Radar profile of every model, H{H} (min-max scaled over all models except "
                     "Climatology; 1 = best)", y=1.0); fig.tight_layout()
        reg.append(_save(fig, f"F45b_H{H}", SUB["F45"], "radar_all_models",
                         f"Radar chart for every model (small multiples), H{H}"))

        # F45c per district
        fig = plt.figure(figsize=(4.6 * 4, 4.8 * 2))
        for i, d in enumerate(dists):
            gd = M[(M.H == H) & (M.district == d)].set_index("model")
            Sd = _scores(gd, k)
            ax = fig.add_subplot(2, 4, i + 1, projection="polar")
            for m in k:
                if m in Sd.index:
                    st = style(m); _radar(ax, Sd.loc[m, RADAR_METRICS].values, labels, st["color"], m,
                                          lw=2.2 if m == "RAWSE" else 1.1, fill=False)
            ax.tick_params(labelsize=7); ax.set_title(d, pad=12)
        h_, l_ = ax.get_legend_handles_labels()
        fig.legend(h_, l_, loc="lower right", bbox_to_anchor=(0.98, 0.08), ncol=2)
        fig.suptitle(f"Radar comparison per district, H{H}", y=1.0); fig.tight_layout()
        reg.append(_save(fig, f"F45c_H{H}", SUB["F45"], "radar_by_district",
                         f"Radar chart per district for key models, H{H}"))

        # F46 Taylor diagrams
        fig = plt.figure(figsize=(5 * 4, 5 * 2))
        for i, d in enumerate(dists + ["All districts (mean)"]):
            if i >= 8:
                break
            gd = (M[(M.H == H) & (M.district == d)] if d in dists else M[M.H == H].groupby("model")[["sd_ratio", "r"]].mean().reset_index())
            ts = gd.set_index("model")[["sd_ratio", "r"]]
            _taylor(fig, 241 + i, ts.drop(index="Climatology", errors="ignore"), d)
        h_, l_ = fig.axes[-1].get_legend_handles_labels()
        fig.legend(h_, l_, loc="center left", bbox_to_anchor=(1.0, 0.5), ncol=1)
        fig.suptitle(f"Taylor diagrams, zoomed (SD normalised by observed SD; star = observed; grey rays = "
                     f"correlation; dotted = centred RMS difference; Climatology omitted, see T54), H{H}", y=1.02)
        fig.tight_layout()
        reg.append(_save(fig, f"F46_H{H}", SUB["F46"], "Taylor_diagrams",
                         f"Normalised Taylor diagrams per district and pooled, H{H}"))

        # F47 heatmaps model x district
        fig, axs = plt.subplots(1, 3, figsize=(20, 0.36 * len(allm) + 2.5))
        for ax, (k_, cm) in zip(axs, [("RMSE", "viridis_r"), ("R2", "viridis"), ("KGE", "viridis")]):
            hm = M[M.H == H].pivot(index="model", columns="district", values=k_).reindex([m for m in allm])
            im = ax.imshow(hm.values, aspect="auto", cmap=cm)
            ax.set_xticks(range(len(hm.columns))); ax.set_xticklabels(hm.columns, rotation=35, ha="right")
            ax.set_yticks(range(len(hm.index))); ax.set_yticklabels(hm.index, fontsize=9)
            ax.set_title(k_); ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.04)
        fig.suptitle(f"Metric heat-maps, model x district, H{H}"); fig.tight_layout()
        reg.append(_save(fig, f"F47_H{H}", SUB["F47"], "heatmap_model_x_district",
                         f"RMSE, R2 and KGE heat-maps for every model and district, H{H}"))

        # F48 bar charts
        fig, axs = plt.subplots(2, 2, figsize=(18, 0.28 * len(allm) * 2 + 3))
        for ax, k_ in zip(axs.flat, ["RMSE", "MAE", "R2", "KGE"]):
            gg = M[M.H == H].groupby("model")[k_].agg(["mean", "std"])
            gg = gg.sort_values("mean", ascending=k_ in LOWER_BETTER)
            ax.barh(gg.index, gg["mean"], xerr=gg["std"], color=[style(m)["color"] for m in gg.index],
                    edgecolor="k", capsize=2)
            ax.invert_yaxis(); ax.set_title(f"{k_} (district mean ± SD across districts)")
            ax.tick_params(axis="y", labelsize=9)
            if k_ in ("R2", "KGE"):
                lo_ = gg["mean"].min(); ax.set_xlim(max(lo_ - 0.05, -1), 1.0)
        fig.suptitle(f"Model comparison, H{H} (best at top)"); fig.tight_layout()
        reg.append(_save(fig, f"F48_H{H}", SUB["F48"], "metric_bars",
                         f"Bar charts of RMSE, MAE, R2 and KGE for every model, H{H}"))

        # F49 box plots of absolute error
        data, names = [], []
        for m in allm:
            v = np.concatenate([np.abs((P[(d, H)][m] - P[(d, H)].y_obs).to_numpy()) for d in dists if m in P[(d, H)]])
            data.append(v[np.isfinite(v)]); names.append(m)
        o = np.argsort([np.median(v) for v in data])
        fig, ax = plt.subplots(figsize=(max(12, 0.55 * len(names)), 6.5))
        bp = ax.boxplot([data[i] for i in o], showfliers=False, patch_artist=True, whis=(5, 95))
        for patch, i in zip(bp["boxes"], o):
            patch.set_facecolor(style(names[i])["color"]); patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(o) + 1)); ax.set_xticklabels([names[i] for i in o], rotation=60, ha="right")
        ax.set_ylabel("|forecast - observed|"); ax.set_yscale("log")
        ax.set_title(f"Absolute-error distribution, all districts, H{H} (whiskers 5-95 %, sorted by median)")
        reg.append(_save(fig, f"F49_H{H}", SUB["F49"], "abs_error_boxplots",
                         f"Box plots of absolute error for every model, H{H}"))

        # F50 CDF
        fig, ax = plt.subplots(figsize=(10, 6.5))
        for m in key:
            if m in names:
                v = np.sort(data[names.index(m)]); st = style(m)
                ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=st["color"], ls=st["ls"],
                        lw=2.6 if m == "RAWSE" else 1.6, label=m)
        ax.set_xscale("log"); ax.set_xlabel("|forecast - observed|"); ax.set_ylabel("Cumulative fraction")
        ax.legend(ncol=2); ax.set_title(f"CDF of absolute errors, H{H}")
        reg.append(_save(fig, f"F50_H{H}", SUB["F50"], "abs_error_CDF", f"Absolute-error CDF, key models, H{H}"))

        # F44 residual ACF (mean over districts)
        fig, axs = _grid(len(allm), 3.2, 2.5)
        for ax, m in zip(axs, allm):
            A = np.array([acf((P[(d, H)][m] - P[(d, H)].y_obs).to_numpy(), 30) for d in dists if m in P[(d, H)]])
            ax.bar(range(31), A.mean(0), color=style(m)["color"], width=0.8)
            ci = 1.96 / np.sqrt(len(P[(dists[0], H)]))
            ax.axhspan(-ci, ci, color="0.7", alpha=0.4); ax.axvline(H, color="r", ls=":", lw=1)
            ax.set_title(m, fontsize=10); ax.set_ylim(-0.3, 1.05)
        fig.suptitle(f"Residual autocorrelation (mean over districts), H{H}; red = lag H", y=1.0)
        fig.tight_layout()
        reg.append(_save(fig, f"F44_H{H}", SUB["F44"], "residual_ACF",
                         f"Residual ACF up to lag 30 for every model, H{H}"))

        # F51 feature importance
        if FI is not None and (FI.H == H).any():
            fh = FI[FI.H == H]; mods = list(fh.model.unique())
            fig, axs = _grid(len(mods), 4.6, 4.6)
            for ax, m in zip(axs, mods):
                t = fh[fh.model == m].sort_values("importance").tail(15)
                ax.barh(t.feature, t.importance, color=style(m)["color"], edgecolor="k")
                ax.set_title(m); ax.tick_params(axis="y", labelsize=8)
            fig.suptitle(f"Top-15 feature importance (mean over districts), H{H}", y=1.0); fig.tight_layout()
            reg.append(_save(fig, f"F51_H{H}", SUB["F51"], "feature_importance",
                             f"Native feature importance of the ML models, H{H}"))

        # F54 season heatmap
        hm = SE[SE.H == H].pivot(index="model", columns="season", values="RMSE").reindex(allm)
        fig, ax = plt.subplots(figsize=(9, 0.36 * len(allm) + 2))
        im = ax.imshow(hm.values, aspect="auto", cmap="viridis_r")
        ax.set_xticks(range(len(hm.columns))); ax.set_xticklabels(hm.columns, rotation=25, ha="right")
        ax.set_yticks(range(len(hm.index))); ax.set_yticklabels(hm.index, fontsize=9)
        ax.grid(False); fig.colorbar(im, ax=ax); ax.set_title(f"RMSE by season, H{H}")
        reg.append(_save(fig, f"F54_H{H}", SUB["F54"], "RMSE_by_season", f"Seasonal RMSE of every model, H{H}"))

    # F47b model x horizon heat-maps
    fig, axs = plt.subplots(1, 4, figsize=(22, 0.36 * len(allm) + 2.5))
    for ax, (k_, cm) in zip(axs, [("RMSE", "viridis_r"), ("MAE", "viridis_r"), ("R2", "viridis"), ("KGE", "viridis")]):
        hm = DMn.pivot(index="model", columns="H", values=k_).reindex(allm)
        im = ax.imshow(hm.values, aspect="auto", cmap=cm)
        ax.set_xticks(range(len(hm.columns))); ax.set_xticklabels([f"H{h}" for h in hm.columns])
        ax.set_yticks(range(len(hm.index))); ax.set_yticklabels(hm.index, fontsize=9)
        ax.set_title(f"{k_} (district mean)"); ax.grid(False)
    fig.tight_layout()
    reg.append(_save(fig, "F47_all_horizons", SUB["F47"], "heatmap_model_x_horizon",
                     "District-mean RMSE, MAE, R2 and KGE of every model at every horizon"))

    # F55 metrics vs horizon
    fig, axs = plt.subplots(2, 2, figsize=(17, 12))
    for ax, k_ in zip(axs.flat, ["RMSE", "MAE", "R2", "KGE"]):
        for m in allm:
            g = DMn[DMn.model == m]; st = style(m)
            ax.plot(g.H, g[k_], color=st["color"], ls=st["ls"], marker=st["marker"],
                    lw=2.6 if m == "RAWSE" else 1.2, label=m)
        ax.set_xticks(Hs); ax.set_xlabel("Lead time H (days)"); ax.set_title(k_)
    h_, l_ = axs.flat[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Every model versus lead time (district mean)"); fig.tight_layout()
    reg.append(_save(fig, "F55_all_models", SUB["F55"], "metrics_vs_horizon",
                     "RMSE, MAE, R2 and KGE versus lead time for every model"))

    # F53 per model across horizons (pooled districts)
    for m in allm:
        fig, axs = plt.subplots(1, len(Hs), figsize=(4.2 * len(Hs), 4.4), squeeze=False)
        for ax, H in zip(axs[0], Hs):
            fs = [P[(d, H)] for d in dists if m in P[(d, H)]]
            if not fs:
                ax.set_visible(False); continue
            y = np.concatenate([f.y_obs.to_numpy() for f in fs]); p = np.concatenate([f[m].to_numpy() for f in fs])
            ok = np.isfinite(p); y, p = y[ok], p[ok]
            ax.hexbin(y, p, gridsize=45, mincnt=1, cmap="viridis", bins="log")
            lim = [min(y.min(), p.min()), max(y.max(), p.max())]; ax.plot(lim, lim, "r--", lw=1)
            ax.set_title(f"H{H}", fontsize=10)
            ax.set_xlabel("Observed"); ax.set_ylabel("Predicted")
        fig.suptitle(f"{m}: observed vs predicted, all districts", y=1.02); fig.tight_layout()
        reg.append(_save(fig, f"F53_{m}", SUB["F53"], "scatter_all_horizons",
                         f"Observed vs predicted density for {m} at every horizon (all districts)"))
    return reg


# ============================================================== proposed model (RAWSE) only
def _rawse_figs(P, M, dists, Hs, m="RAWSE"):
    reg = []; sub = SUB["R"]; col = style(m)["color"]
    nr, nc = len(dists), len(Hs)

    def grid(w=3.6, h=2.6):
        fig, axs = plt.subplots(nr, nc, figsize=(w * nc, h * nr), squeeze=False)
        for i, d in enumerate(dists):
            axs[i, 0].set_ylabel(d, fontsize=11, fontweight="bold")
        for j, H in enumerate(Hs):
            axs[0, j].set_title(f"H{H} (lead {H} d)", fontsize=11, fontweight="bold")
        return fig, axs

    def each(fn):
        for i, d in enumerate(dists):
            for j, H in enumerate(Hs):
                f = P.get((d, H))
                if f is not None and m in f:
                    fn(AX[i, j], f, d, H)

    # R01 full period
    fig, AX = grid(4.4, 2.4)
    each(lambda ax, f, d, H: (ax.plot(f.target_date, f.y_obs, "k-", lw=0.7),
                              ax.plot(f.target_date, f[m], color=col, lw=0.7, alpha=0.85),
                              ax.tick_params(axis="x", labelrotation=30, labelsize=7)))
    fig.suptitle("RAWSE: actual (black) vs predicted (orange), test period, every district and horizon", y=1.0)
    fig.tight_layout()
    reg.append(_save(fig, "R01", sub, "RAWSE_actual_vs_predicted_all_districts_horizons",
                     "RAWSE observed vs forecast, test period, districts x horizons"))

    # R02 zoom
    def _zoom(f):
        yrs = sorted(set(f.target_date.dt.year)); yz = yrs[len(yrs) // 2]
        return (f.target_date >= f"{yz}-05-01") & (f.target_date <= f"{yz}-12-31"), yz
    fig, AX = grid(4.0, 2.4)
    def z(ax, f, d, H):
        k, yz = _zoom(f)
        ax.plot(f.target_date[k], f.y_obs[k], "k-", lw=1.1)
        ax.plot(f.target_date[k], f.loc[k, m], color=col, lw=1.1, ls="--")
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    each(z)
    fig.suptitle("RAWSE: actual (black) vs predicted (dashed), May-Dec zoom of a middle test year", y=1.0)
    fig.tight_layout()
    reg.append(_save(fig, "R02", sub, "RAWSE_actual_vs_predicted_zoom_all_districts_horizons",
                     "RAWSE observed vs forecast, one-season zoom, districts x horizons"))

    # R03 scatter
    fig, AX = grid(3.0, 3.0)
    def sc(ax, f, d, H):
        y, p = f.y_obs.to_numpy(), f[m].to_numpy()
        ax.scatter(y, p, s=2, alpha=0.3, color=col, edgecolors="none")
        lo_, hi_ = min(y.min(), p.min()), max(y.max(), p.max())
        ax.plot([lo_, hi_], [lo_, hi_], "k--", lw=1)
        sl, ic = np.polyfit(y, p, 1); ax.plot([lo_, hi_], [sl * lo_ + ic, sl * hi_ + ic], color="#0072B2", lw=1)
    each(sc)
    for ax in AX[-1]:
        ax.set_xlabel("Observed")
    fig.suptitle("RAWSE: observed vs predicted (dashed = 1:1, blue = fit)", y=1.0); fig.tight_layout()
    reg.append(_save(fig, "R03", sub, "RAWSE_scatter_all_districts_horizons",
                     "RAWSE observed vs predicted scatter, districts x horizons"))

    # R04 residual vs predicted
    fig, AX = grid(3.2, 2.5)
    each(lambda ax, f, d, H: (ax.scatter(f[m], f[m] - f.y_obs, s=2, alpha=0.3, color=col, edgecolors="none"),
                              ax.axhline(0, color="k", lw=0.8)))
    for ax in AX[-1]:
        ax.set_xlabel("Predicted")
    fig.suptitle("RAWSE: residual (pred - obs) vs predicted", y=1.0); fig.tight_layout()
    reg.append(_save(fig, "R04", sub, "RAWSE_residuals_vs_predicted_all_districts_horizons",
                     "RAWSE residuals vs predicted, districts x horizons"))

    # R05 residual time series
    fig, AX = grid(4.2, 2.2)
    each(lambda ax, f, d, H: (ax.plot(f.target_date, f[m] - f.y_obs, color=col, lw=0.5),
                              ax.axhline(0, color="k", lw=0.8),
                              ax.tick_params(axis="x", labelrotation=30, labelsize=7)))
    fig.suptitle("RAWSE: residual time series (pred - obs)", y=1.0); fig.tight_layout()
    reg.append(_save(fig, "R05", sub, "RAWSE_residual_timeseries_all_districts_horizons",
                     "RAWSE residual time series, districts x horizons"))

    # R06 histograms
    fig, AX = grid(3.0, 2.4)
    def hi(ax, f, d, H):
        e = (f[m] - f.y_obs).to_numpy()
        ax.hist(e, bins=50, density=True, color=col, alpha=0.7)
        xs = np.linspace(e.min(), e.max(), 200)
        ax.plot(xs, SS.norm.pdf(xs, e.mean(), e.std()), "k-", lw=1); ax.axvline(0, color="0.4", ls="--", lw=0.8)
    each(hi)
    fig.suptitle("RAWSE: residual distribution with fitted normal", y=1.0); fig.tight_layout()
    reg.append(_save(fig, "R06", sub, "RAWSE_residual_histograms_all_districts_horizons",
                     "RAWSE residual histograms, districts x horizons"))

    # R07 Q-Q
    fig, AX = grid(2.8, 2.8)
    def qq(ax, f, d, H):
        e = np.sort((f[m] - f.y_obs).to_numpy())
        q = SS.norm.ppf((np.arange(1, len(e) + 1) - 0.5) / len(e))
        ax.scatter(q, (e - e.mean()) / e.std(), s=2, color=col, edgecolors="none"); ax.plot([-4, 4], [-4, 4], "k--", lw=1)
    each(qq)
    fig.suptitle("RAWSE: normal Q-Q plots of standardised residuals", y=1.0); fig.tight_layout()
    reg.append(_save(fig, "R07", sub, "RAWSE_residual_QQ_all_districts_horizons",
                     "RAWSE residual Q-Q plots, districts x horizons"))

    # R08 one file per district x horizon
    for d in dists:
        for H in Hs:
            f = P.get((d, H))
            if f is None or m not in f:
                continue
            k, yz = _zoom(f)
            fig, axs = plt.subplots(2, 1, figsize=(14, 8))
            axs[0].plot(f.target_date, f.y_obs, "k-", lw=1, label="Observed")
            axs[0].plot(f.target_date, f[m], color=col, lw=1, label="RAWSE")
            axs[0].set_title(f"{d}, H{H}: full test period"); axs[0].legend(ncol=2)
            axs[1].plot(f.target_date[k], f.y_obs[k], "k-", lw=1.6, label="Observed")
            axs[1].plot(f.target_date[k], f.loc[k, m], color=col, lw=1.6, ls="--", label="RAWSE")
            axs[1].set_title(f"Zoom: May-Dec {yz}")
            for ax in axs:
                ax.set_ylabel("Root-zone wetness (-)")
            fig.tight_layout()
            reg.append(_save(fig, f"R08_{d}_H{H}", sub, "RAWSE_actual_vs_predicted",
                             f"RAWSE observed vs forecast, {d}, H{H}"))

    R = M[M.model == m]
    from rawse.plotstyle import _EXTRA, _LS, _MK
    # R09 metrics vs lead time per district
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    for ax, k_ in zip(axs.flat, ["RMSE", "MAE", "R2", "KGE"]):
        for i, d in enumerate(dists):
            g = R[R.district == d].sort_values("H")
            ax.plot(g.H, g[k_], color=_EXTRA[i % 7], ls=_LS[i % 7], marker=_MK[i % 7], lw=1.8, label=d)
        ax.set_xticks(Hs); ax.set_xlabel("Lead time H (days)"); ax.set_title(k_)
    axs.flat[0].legend(ncol=2)
    fig.suptitle("RAWSE performance versus lead time, by district"); fig.tight_layout()
    reg.append(_save(fig, "R09", sub, "RAWSE_metrics_vs_horizon_by_district",
                     "RAWSE RMSE, MAE, R2, KGE vs lead time per district"))

    # R10 heat-maps (colour only)
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.5))
    for ax, (k_, cm) in zip(axs, [("RMSE", "viridis_r"), ("MAE", "viridis_r"), ("R2", "viridis"), ("KGE", "viridis")]):
        hm = R.pivot(index="district", columns="H", values=k_).reindex(index=dists, columns=Hs)
        im = ax.imshow(hm.values, aspect="auto", cmap=cm)
        ax.set_xticks(range(len(Hs))); ax.set_xticklabels([f"H{h}" for h in Hs])
        ax.set_yticks(range(len(dists))); ax.set_yticklabels(dists); ax.grid(False)
        ax.set_title(k_); fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("RAWSE performance, district x horizon (values in Table T54)"); fig.tight_layout()
    reg.append(_save(fig, "R10", sub, "RAWSE_metric_heatmaps_district_x_horizon",
                     "RAWSE metric heat-maps, district x horizon"))

    # R11 radar per district: one polygon per horizon
    labels = [RADAR_LABELS[k] for k in RADAR_METRICS]
    fig = plt.figure(figsize=(4.6 * 4, 4.8 * 2))
    hc = ["#0072B2", "#009E73", "#E69F00", "#CC79A7", "#D55E00", "#56B4E9", "#000000"]
    S_all = _scores(R.assign(abs_Bias=R.abs_Bias).set_index(["district", "H"])[RADAR_METRICS], among=None)
    for i, d in enumerate(dists):
        ax = fig.add_subplot(2, 4, i + 1, projection="polar")
        for j, H in enumerate(Hs):
            if (d, H) in S_all.index:
                _radar(ax, S_all.loc[(d, H), RADAR_METRICS].values, labels, hc[j % 7], f"H{H}", lw=1.6, fill=False)
        ax.tick_params(labelsize=7); ax.set_title(d, pad=12)
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower right", bbox_to_anchor=(0.95, 0.12))
    fig.suptitle("RAWSE radar profile per district at every lead time (scaled over all districts and horizons; 1 = best)", y=1.0)
    fig.tight_layout()
    reg.append(_save(fig, "R11", sub, "RAWSE_radar_by_district_all_horizons",
                     "RAWSE radar per district, one polygon per horizon"))

    # R12 improvement of RAWSE over every model (colour only)
    rows = []
    for H in Hs:
        g = M[M.H == H].groupby("model").RMSE.mean()
        for o in g.index:
            if o != m:
                rows.append(dict(H=H, model=o, pct=100 * (1 - g[m] / g[o])))
    I = pd.DataFrame(rows).pivot(index="model", columns="H", values="pct")
    I = I.reindex([o for o in ORDER if o in I.index])
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(I) + 2))
    lim = float(np.nanpercentile(np.abs(I.values), 90)) or 1.0
    im = ax.imshow(I.values.clip(-lim, lim), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(I.columns))); ax.set_xticklabels([f"H{h}" for h in I.columns])
    ax.set_yticks(range(len(I.index))); ax.set_yticklabels(I.index, fontsize=9); ax.grid(False)
    fig.colorbar(im, ax=ax, label="% RMSE reduction by RAWSE (blue = RAWSE better)")
    ax.set_title("RAWSE versus every other model (district-mean RMSE; values in Table T62b)")
    reg.append(_save(fig, "R12", sub, "RAWSE_improvement_over_every_model",
                     "Percent RMSE reduction of RAWSE over every model and horizon (colour only)"))
    return reg
