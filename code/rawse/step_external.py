"""
STEP 7 - Independent validation (R1-2, R3-1, R4-3) and rolling-origin evaluation (R4-6).

Independent data are NOT bundled (they require your Earth Engine / CDS account). Put
daily CSVs in data/external/ with columns  Date, District, value, source
(e.g. source = ERA5Land_swvl_0_100cm, SMAP_L4_sm_rootzone, InSitu_<station>).
tools/gee_export_independent.py produces exactly this format. Comparisons are on
standardized day-of-year ANOMALIES because units differ (wetness fraction vs m3/m3).
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import config
from rawse import common as C
from rawse import data as D
from rawse.drought import annual_classes
from rawse.plotstyle import plt, style
from rawse.utils import get_logger, save_fig, save_table

log = get_logger()


def _anom(s):
    clim = s.groupby(s.index.dayofyear).transform("mean"); sd = s.groupby(s.index.dayofyear).transform("std")
    return (s - clim) / sd


def _compare(a, b):
    m = a.notna() & b.notna()
    if m.sum() < 30:
        return dict(n=int(m.sum()))
    a, b = a[m], b[m]
    return dict(n=int(m.sum()), anomaly_r=float(np.corrcoef(a, b)[0, 1]),
                ubRMSE_std_anomaly=float(np.sqrt(np.mean(((a - a.mean()) - (b - b.mean())) ** 2))))


def independent():
    files = glob.glob(os.path.join(config.EXTERNAL_DIR, "*.csv"))
    if not files:
        save_table(pd.DataFrame([dict(
            status="NOT RUN - no independent soil-moisture files found in data/external/",
            how_to="Run tools/gee_export_independent.py (ERA5-Land 0-100 cm, SMAP L4 root zone) or add "
                   "in-situ series as CSV (Date, District, value, source); then re-run step 7.",
            manuscript_text="State as a limitation: skill is measured against the MERRA-2 GWETROOT "
                            "product; agreement with observed root-zone moisture is not established.")]),
            "T49", "independent_validation_status", "Independent validation status", "R1-2, R3-1, R4-3")
        log.info("[external] no independent data - status table written"); return
    ext = pd.concat([pd.read_csv(f) for f in files]); ext["Date"] = pd.to_datetime(ext["Date"])
    raw = D.load_raw(); P = C.load_all("test"); rows = []
    for (src, d), g in ext.groupby(["source", "District"]):
        e = _anom(g.set_index("Date")["value"].sort_index())
        sm = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)[config.TARGET]
        rows.append(dict(source=src, district=d, compared="GWETROOT (reference target)", **_compare(_anom(sm), e)))
        clim = sm.groupby(sm.index.dayofyear); mu, sd = clim.transform("mean"), clim.transform("std")
        for H in config.HORIZONS:
            if (d, H) not in P:
                continue
            f = P[(d, H)].set_index("target_date")
            for mdl in ["RAWSE", "Persistence", "AR"]:
                fa = (f[mdl] - mu.reindex(f.index)) / sd.reindex(f.index)
                rows.append(dict(source=src, district=d, compared=f"{mdl} forecast H{H}", **_compare(fa, e)))
    R = pd.DataFrame(rows)
    save_table(R, "T49", "independent_validation_anomaly_agreement",
               "Anomaly correlation and ubRMSE of standardized anomalies vs independent products",
               "R1-2, R3-1, R4-3")
    g = R[R.compared.str.startswith("RAWSE")].copy()
    g["H"] = g.compared.str.extract(r"H(\d+)").astype(int)
    fig, ax = plt.subplots(figsize=(10, 6))
    for src, q in g.groupby("source"):
        q = q.groupby("H").anomaly_r.mean(); ax.plot(q.index, q.values, marker="o", lw=2, label=src)
    ax.set_xlabel("Lead time H (days)"); ax.set_ylabel("Anomaly correlation"); ax.legend()
    ax.set_title("RAWSE forecasts vs independent soil-moisture anomalies")
    save_fig(fig, "F36", "independent_validation_anomaly_r", "Independent validation", "R1-2, R3-1, R4-3")


def rolling_origin():
    """Expanding-window, one-year-ahead re-fits for persistence-type models across
    contrasting years (dry / normal / wet)."""
    raw = D.load_raw(); b = D.split_boundaries(raw[config.DATE_COL])
    years = list(range(b[1].year + 1, b[4].year + 1))
    rows = []
    for d in D.districts(raw):
        sub = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)
        feat = D.build_features(sub, d)
        ac = annual_classes(feat["sm"], b[1]).set_index("year")["class"]
        for H in config.HORIZONS:
            from rawse.models_ref import ar_order
            p, _ = ar_order(feat, H, b)
            Xa, ya, ta = D.tabular_design(feat, H, p)
            Xx, yx, tx = D.tabular_design(feat, H, p, exog=D.EXOG, extra=D.EXOG_ROLL)
            for Y in years:
                start = pd.Timestamp(f"{Y}-01-01")
                for name, X, y, t in [("AR", Xa, ya, ta), ("ARX", Xx, yx, tx)]:
                    tr = (t < start).values; te = (t.dt.year == Y).values
                    if te.sum() < 100:
                        continue
                    pr = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
                    pers = X.loc[te, "sm_l0"].values
                    rmse = float(np.sqrt(np.mean((pr - y[te]) ** 2)))
                    rp = float(np.sqrt(np.mean((pers - y[te]) ** 2)))
                    rows.append(dict(district=d, H=H, origin_year=Y, year_class=ac.get(Y, "n/a"),
                                     model=name, RMSE=rmse, RMSE_persistence=rp,
                                     SS_vs_persistence=1 - rmse ** 2 / rp ** 2))
    for r in rows:
        r["scheme"] = "expanding-window yearly re-fit"
    rows += _fixed_origin_rows(years)
    R = pd.DataFrame(rows)
    save_table(R, "T50", "rolling_origin_by_year",
               "Expanding-window yearly re-fits (origins = 1 Jan of each year after the training block)",
               "R4-6, R3-8")
    T = (R.groupby(["H", "model", "scheme", "year_class"]).SS_vs_persistence
         .agg(["mean", "std", "count"]).reset_index())
    save_table(T, "T51", "rolling_origin_skill_by_year_class",
               "Skill vs persistence in drought, normal and wet years", "R4-6")
    fig, ax = plt.subplots(figsize=(12, 6))
    for H, ls in zip(config.HORIZONS, ["-", "--", "-.", ":", (0, (5, 1))]):
        q = R[(R.H == H) & (R.model == "ARX")].groupby("origin_year").SS_vs_persistence.mean()
        ax.plot(q.index, q.values, ls=ls, marker="o", lw=2, label=f"ARX, H{H}")
    cls = R.groupby("origin_year").year_class.agg(lambda s: s.mode().iloc[0])
    for yr, c in cls.items():
        if c != "Normal year":
            ax.axvspan(yr - 0.5, yr + 0.5, color="#E69F00" if c == "Drought year" else "#56B4E9", alpha=0.2)
    ax.axhline(0, color="k"); ax.set_xlabel("Origin year (orange = drought year, blue = wet year)")
    ax.set_ylabel("Skill vs persistence"); ax.legend(ncol=3); ax.set_title("Rolling-origin skill across contrasting years")
    save_fig(fig, "F37", "rolling_origin_skill_by_year", "Rolling-origin", "R4-6")
    _rawse_by_origin(R, cls)


ORIGIN_MODELS = (["RAWSE", "RAWSE_NoGate", "RAWSE_Rolling", "Ens_Mean", "Ens_InvRMSE"] + list(config.DEEP_MODELS)
                 + ["RandomForest", "XGBoost", "ExtraTrees", "SVR"])


def _fixed_origin_rows(years):
    """Per-origin-year scores of the stored RAWSE / deep / ML forecasts (trained once on the
    training block; RAWSE weights from validation). Same years, same persistence reference."""
    from rawse.utils import load_preds
    rows = []
    raw = D.load_raw()
    for d in D.districts(raw):
        sub = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)
        ac = annual_classes(D.build_features(sub, d)["sm"],
                            D.split_boundaries(raw[config.DATE_COL])[1]).set_index("year")["class"]
        for H in config.HORIZONS:
            ep = C.ens_path(d, H)
            if not os.path.exists(ep):
                continue
            f = pd.read_csv(ep, parse_dates=["issue_date", "target_date"])
            pr = load_preds(d, H)
            if pr is not None:   # extra ML columns (ExtraTrees, SVR) live in the pred file
                add = [c for c in pr.columns if c in ORIGIN_MODELS and c not in f.columns]
                if add:
                    f = f.merge(pr[["issue_date"] + add], on="issue_date", how="left")
            for Y in years:
                q = f[f.issue_date.dt.year == Y]
                if len(q) < 100:
                    continue
                rp = float(np.sqrt(np.mean((q["Persistence"] - q["y_obs"]) ** 2)))
                for m in ORIGIN_MODELS:
                    if m not in q.columns or q[m].isna().all():
                        continue
                    ok = q[m].notna()
                    rmse = float(np.sqrt(np.mean((q.loc[ok, m] - q.loc[ok, "y_obs"]) ** 2)))
                    rows.append(dict(district=d, H=H, origin_year=Y, year_class=ac.get(Y, "n/a"),
                                     model=m, RMSE=rmse, RMSE_persistence=rp,
                                     SS_vs_persistence=1 - rmse ** 2 / rp ** 2,
                                     scheme="fixed origin (stored forecasts)", split=q.split.mode().iloc[0]))
    return rows


def GATE_LABEL(H):
    g = C.gate_decisions()
    return "n/a" if H not in g else ("learned" if g[H] else "equal (gate closed)")


def _rawse_by_origin(R, cls):
    """RAWSE vs equal-weight mean and ARX for every origin year and horizon."""
    F = R[R.scheme.str.startswith("fixed")]
    if F.empty:
        log.warning("[external] no stored forecasts for the fixed-origin rows"); return
    P = F.pivot_table(index=["district", "H", "origin_year", "year_class"], columns="model",
                      values="RMSE").reset_index()
    out = []
    for (H, Y), g in P.groupby(["H", "origin_year"]):
        row = dict(H=H, origin_year=Y, year_class=g.year_class.mode().iloc[0], n_districts=len(g))
        for m in ["RAWSE", "RAWSE_NoGate", "Ens_Mean", "RAWSE_Rolling"]:
            if m in g:
                row[f"RMSE_{m}"] = float(g[m].mean())
        if "Ens_Mean" in g:
            row["pct_RAWSE_vs_Ens_Mean"] = float(100 * (1 - g["RAWSE"].mean() / g["Ens_Mean"].mean()))
            if "RAWSE_NoGate" in g:
                row["pct_RAWSE_NoGate_vs_Ens_Mean"] = float(100 * (1 - g["RAWSE_NoGate"].mean() / g["Ens_Mean"].mean()))
            row["RAWSE_weights"] = GATE_LABEL(H)
        out.append(row)
    T = pd.DataFrame(out)
    A = R[(R.model == "ARX")].groupby(["H", "origin_year"]).RMSE.mean().rename("RMSE_ARX_refit").reset_index()
    T = T.merge(A, on=["H", "origin_year"], how="left")
    T["pct_RAWSE_vs_ARX_refit"] = 100 * (1 - T["RMSE_RAWSE"] / T["RMSE_ARX_refit"])
    save_table(T, "T51b", "rolling_origin_RAWSE_vs_mean_and_ARX_by_year",
               "RAWSE by origin year: RMSE and % gain vs equal-weight mean and re-fitted ARX", "R4-6, R3-8")
    S = (F.groupby(["H", "model", "year_class"]).SS_vs_persistence.mean().unstack("year_class"))
    save_table(S.reset_index(), "T51c", "rolling_origin_skill_all_models_by_year_class",
               "Mean skill vs persistence by year class for every model (fixed origin)", "R4-6")
    fig, axs = plt.subplots(len(config.HORIZONS), 1, figsize=(12, 2.6 * len(config.HORIZONS)), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, H in zip(axs, config.HORIZONS):
        for m, c, ls in [("RAWSE", "#D55E00", "-"), ("Ens_Mean", "#0072B2", "--"), ("ARX", "#009E73", ":")]:
            q = R[(R.H == H) & (R.model == m)].groupby("origin_year").SS_vs_persistence.mean()
            if len(q):
                ax.plot(q.index, q.values, ls=ls, marker="o", lw=2, color=c,
                        label={"ARX": "ARX (yearly re-fit)", "Ens_Mean": "Equal-weight mean"}.get(m, m))
        for yr, c in cls.items():
            if c != "Normal year":
                ax.axvspan(yr - 0.5, yr + 0.5, color="#E69F00" if c == "Drought year" else "#56B4E9", alpha=0.2)
        ax.axhline(0, color="k", lw=0.8); ax.set_ylabel(f"H{H}\nskill vs pers.")
    axs[0].legend(ncol=3, loc="lower left"); axs[-1].set_xlabel("Origin year (orange = drought year, blue = wet year)")
    axs[0].set_title("Rolling-origin skill: RAWSE vs equal-weight mean and ARX")
    save_fig(fig, "F37b", "rolling_origin_RAWSE_skill_by_year", "Rolling-origin", "R4-6")


def run():
    independent()
    rolling_origin()
    log.info("[external] done")
