"""
STEP 5 - Drought early warning: SSMI definition, confusion matrices, class metrics,
persistence comparison, event-level onset detection and lead time.
Answers R1-4, R2m4, R3-6, R4-5, R4m4.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import config
from rawse import common as C
from rawse import data as D
from rawse.drought import SSMI, class_metrics, classify, event_scores, sm_threshold_for_class
from rawse.plotstyle import plt, style
from rawse.utils import hfid, get_logger, save_fig, save_table

log = get_logger()
L = config.EW_LABELS
FORECASTERS = ["RAWSE", "RAWSE_NoGate", "Ens_Mean", "GRU", "AR", "ARX", "Persistence-SSMI"]


def run():
    P = C.load_all("test")
    raw = D.load_raw(); b = D.split_boundaries(raw[config.DATE_COL])
    dists = sorted({d for d, _ in P}); Hs = sorted({h for _, h in P})
    thr, dist_rows, cms, cls_rows, sum_rows, ev_rows, ts_example = [], [], {}, [], [], [], None
    TS, FULL = {}, {}
    for d in dists:
        sm = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)[config.TARGET]
        ss = SSMI(sm, b[1])
        FULL[d] = (sm.index, ss(sm.values, sm.index))
        for mo, doy in zip(["Jan", "Apr", "Jul", "Oct"], [15, 105, 196, 288]):
            thr.append(dict(district=d, day_of_year=doy, month=mo,
                            **{f"sm_at_SSMI_{z}": sm_threshold_for_class(ss, doy, z) for z in (-1.5, -1.0, -0.5)}))
        for H in Hs:
            f = P[(d, H)]
            obs = classify(ss(f.y_obs, f.target_date))
            rnd = lambda x: np.round(np.asarray(x) / config.SM_RESOLUTION) * config.SM_RESOLUTION
            fc = {m: classify(ss(rnd(f[m]), f.target_date)) for m in FORECASTERS if m in f}
            fc["Persistence-SSMI"] = classify(ss(f.y_issue, f.issue_date))
            TS[(d, H)] = (f.target_date, ss(f.y_obs, f.target_date), ss(rnd(f.RAWSE), f.target_date),
                          obs, fc["RAWSE"])
            if H == Hs[0]:
                vc = pd.Series(obs).value_counts(normalize=True).reindex(L).fillna(0)
                dist_rows.append(dict(district=d, **{f"share_{k}": v for k, v in vc.items()}, n=len(obs)))
                if ts_example is None:
                    ts_example = (d, f.target_date, ss(f.y_obs, f.target_date), ss(rnd(f.RAWSE), f.target_date))
            for m, c in fc.items():
                cms.setdefault((H, m), np.zeros((4, 4), int))
                cms[(H, m)] += confusion_matrix(obs, c, labels=L)
                rws, summ = class_metrics(obs, c)
                for r in rws:
                    cls_rows.append(dict(district=d, H=H, forecaster=m, **r))
                sum_rows.append(dict(district=d, H=H, forecaster=m, **summ))
                ev_rows.append(dict(district=d, H=H, forecaster=m, **event_scores(obs, c, H)))

    save_table(pd.DataFrame(thr), "T36", "SSMI_thresholds_in_soil_wetness_units",
               "SSMI definition: empirical day-of-year percentile (+/-15 d) of TRAINING years -> "
               "standard normal quantile. Severe <= -1.5 < Warning <= -1.0 < Watch <= -0.5 < Normal. "
               "Columns give the equivalent GWETROOT value on sample days.", "R2m4, R3-6, R4-5")
    save_table(pd.DataFrame(dist_rows), "T37", "warning_class_frequencies_test",
               "Share of each daily class in the test period", "R3-6, R4-5")
    rows = []
    for (H, m), cm in cms.items():
        for i, o in enumerate(L):
            rows.append(dict(H=H, forecaster=m, observed=o, **{f"pred_{p}": int(cm[i, j]) for j, p in enumerate(L)}))
    save_table(pd.DataFrame(rows), "T38", "confusion_matrices_pooled",
               "Pooled confusion matrices for every forecaster and horizon", "R3-6, R4-5, R1-4")
    CR = pd.DataFrame(cls_rows)
    save_table(CR.groupby(["H", "forecaster", "cls"])[["precision", "recall_POD", "F1", "false_alarm_ratio", "support"]]
               .agg({"precision": "mean", "recall_POD": "mean", "F1": "mean", "false_alarm_ratio": "mean",
                     "support": "sum"}).reset_index(),
               "T39", "per_class_precision_recall_FAR",
               "Class-specific precision, recall (POD), F1 and false-alarm ratio (district mean)", "R3-6")
    SM_ = pd.DataFrame(sum_rows)
    T40 = SM_.groupby(["H", "forecaster"]).mean(numeric_only=True).reset_index()
    save_table(T40, "T40", "warning_skill_vs_persistence_by_horizon",
               "Accuracy, balanced accuracy, macro-F1, Heidke skill, drought POD/FAR vs persistence-SSMI. "
               "Accuracy alone is misleading because 'Normal' dominates.", "R1-4, R3-6, R4-5")
    EV = pd.DataFrame(ev_rows)
    T41 = EV.groupby(["H", "forecaster"]).agg(
        obs_onsets=("obs_onsets", "sum"), hits=("hits", "sum"), misses=("misses", "sum"),
        false_alarms=("false_alarms", "sum"), mean_lead_days=("mean_lead_days", "mean")).reset_index()
    T41["POD"] = T41.hits / T41.obs_onsets.clip(lower=1)
    T41["FAR"] = T41.false_alarms / (T41.hits + T41.false_alarms).clip(lower=1)
    T41["CSI"] = T41.hits / (T41.hits + T41.misses + T41.false_alarms).clip(lower=1)
    save_table(T41, "T41", "drought_onset_event_scores",
               f"Onset = entry into Warning/Severe lasting >= {config.EVENT_MIN_DAYS} d; hit if forecast "
               f"onset within +/-{config.EVENT_TOLERANCE} d; lead = days from issue to observed onset",
               "R4-5, R3-6, R1-4")

    H1 = Hs[0]
    for fid, m, H_ in [(f, m_, h) for h in Hs for f, m_ in [("F27", "RAWSE"), ("F28", "Persistence-SSMI")]]:
        if (H_, m) not in cms:
            continue
        cm = cms[(H_, m)]; cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=11)
        ax.set_xticks(range(4)); ax.set_xticklabels(L); ax.set_yticks(range(4)); ax.set_yticklabels(L)
        ax.set_xlabel("Forecast class"); ax.set_ylabel("Reference class"); ax.grid(False)
        ax.set_title(f"{m}, H{H_} (counts; colour = row share)"); fig.colorbar(im, ax=ax, shrink=0.8)
        save_fig(fig, hfid(fid, H_, H1), f"confusion_matrix_{m}_H{H_}", "Pooled confusion matrix", "R3-6, R4-5")

    for fid, col, lab in [("F29", "balanced_accuracy", "Balanced accuracy"), ("F30", "drought_POD", "Drought (Warning+Severe) POD")]:
        fig, ax = plt.subplots(figsize=(10, 6))
        for m in FORECASTERS:
            g = T40[T40.forecaster == m]; st = style(m if m != "Persistence-SSMI" else "Persistence")
            ax.plot(g.H, g[col], label=m, color=st["color"], ls=st["ls"], marker=st["marker"], lw=2)
        ax.set_xticks(Hs); ax.set_xlabel("Lead time H (days)"); ax.set_ylabel(lab); ax.legend()
        ax.set_title(f"{lab} of daily warning classes vs lead time")
        save_fig(fig, fid, f"{col}_vs_horizon", lab, "R3-6, R4-5")

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for m in ["RAWSE", "Persistence-SSMI", "AR"]:
        g = T41[T41.forecaster == m]; st = style(m if m != "Persistence-SSMI" else "Persistence")
        axs[0].plot(g.H, g.POD, label=m, color=st["color"], ls=st["ls"], marker=st["marker"], lw=2)
        axs[1].plot(g.H, g.FAR, label=m, color=st["color"], ls=st["ls"], marker=st["marker"], lw=2)
    for ax, t in zip(axs, ["Onset POD", "Onset false-alarm ratio"]):
        ax.set_xticks(Hs); ax.set_xlabel("Lead time H (days)"); ax.set_title(t); ax.legend()
    save_fig(fig, "F31", "onset_POD_FAR_vs_horizon", "Event-level skill", "R4-5")

    d, td, so, sf = ts_example
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(td, so, "k-", lw=1.6, label="SSMI of reference"); ax.plot(td, sf, color="#D55E00", ls="--", lw=1.4, label=f"SSMI of RAWSE H{H1}")
    for (lo, hi, n), c in zip(config.SSMI_BINS[:3], ["#B2182B", "#EF8A62", "#FDDBC7"]):
        ax.axhspan(max(lo, -3.5), hi, color=c, alpha=0.35, label=n)
    ax.set_ylim(-3.5, 3); ax.set_ylabel("SSMI"); ax.legend(ncol=5); ax.set_title(f"SSMI and warning bands, {d}, test period")
    save_fig(fig, "F32", "SSMI_timeseries_with_classes", "SSMI example", "R2m4, R3-6")
    _ssmi_all(TS, FULL, dists, Hs, b)
    log.info("[drought] done")


BANDS = list(zip(config.SSMI_BINS[:3], ["#B2182B", "#EF8A62", "#FDDBC7"]))
CLS_COL = {"Severe": "#B2182B", "Warning": "#EF8A62", "Watch": "#FDDBC7", "Normal": "#FFFFFF"}


def _bands(ax):
    for (lo, hi, n), c in BANDS:
        ax.axhspan(max(lo, -3.5), hi, color=c, alpha=0.35, label=n)
    ax.axhline(0, color="0.5", lw=0.6); ax.set_ylim(-3.5, 3)


def _legend_handles(with_rawse=True):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color="k", lw=1.6, label="Observed SSMI")]
    if with_rawse:
        h.append(Line2D([], [], color=style("RAWSE")["color"], lw=1.6, ls="--", label="RAWSE forecast SSMI"))
    for (lo, hi, n), c in BANDS:
        h.append(Patch(facecolor=c, alpha=0.5, edgecolor="0.4",
                       label=f"{n} ({'SSMI <= ' + str(hi) if lo <= -99 else str(lo) + ' < SSMI <= ' + str(hi)})"))
    h.append(Patch(facecolor="white", edgecolor="0.4", label="Normal (SSMI > -0.5)"))
    return h


def _years(ax, every=1, size=10):
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(every))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", labelrotation=0, labelsize=size)


def _strip(ax, dates, cls, y0, h=0.8):
    """Daily class as a coloured strip (Severe / Warning / Watch; Normal left white)."""
    cls = np.asarray(cls); d = pd.DatetimeIndex(dates)
    for k, c in CLS_COL.items():
        if k == "Normal":
            continue
        m = cls == k
        if m.any():
            ax.vlines(d[m], y0, y0 + h, color=c, lw=1.2)


def _ssmi_all(TS, FULL, dists, Hs, b):
    """SSMI figures for EVERY district (and every horizon), folder figures/F32_SSMI_all_districts/."""
    from rawse.step_diagnostics import _register_many, _save
    sub = "F32_SSMI_all_districts"; reg = []
    ccol = style("RAWSE")["color"]

    # F32a: observed SSMI over the full record, one file per district + one grid
    for d in dists:
        t, v = FULL[d]
        fig, ax = plt.subplots(figsize=(16, 5))
        _bands(ax); ax.plot(t, v, "k-", lw=0.6, label="SSMI (observed)")
        for x, lab in [(b[1], "validation"), (b[2], "calibration"), (b[3], "test")]:
            ax.axvline(x, color="#0072B2", ls="--", lw=1); ax.text(x, 2.6, f" {lab}", color="#0072B2", fontsize=10)
        ax.set_ylabel("SSMI (-)"); ax.set_xlabel("Year"); _years(ax, 5, 11)
        ax.legend(handles=_legend_handles(False), ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=10)
        ax.set_title(f"SSMI and drought classes, {d}, full record {t.min().year}-{t.max().year}")
        reg.append(_save(fig, f"F32a_{d}", sub, "SSMI_full_record", f"Observed SSMI with drought classes, {d}, full record"))
    fig, axs = plt.subplots(len(dists), 1, figsize=(16, 2.6 * len(dists)), sharex=True)
    for ax, d in zip(np.atleast_1d(axs), dists):
        t, v = FULL[d]; _bands(ax); ax.plot(t, v, "k-", lw=0.5)
        ax.set_ylabel(f"{d}\nSSMI (-)", fontweight="bold"); _years(ax, 5, 11)
    np.atleast_1d(axs)[-1].set_xlabel("Year")
    fig.suptitle("SSMI and drought classes, every district, full record", y=1.0); fig.tight_layout()
    fig.legend(handles=_legend_handles(False), ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=11)
    reg.append(_save(fig, "F32a_all_districts", sub, "SSMI_full_record_all_districts",
                     "Observed SSMI, all districts, full record"))

    # F32b: one file per district x horizon: observed vs RAWSE SSMI + class strips
    for (d, H), (t, so, sf, co, cf) in sorted(TS.items()):
        fig, axs = plt.subplots(2, 1, figsize=(16, 7.5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        _bands(axs[0])
        axs[0].plot(t, so, "k-", lw=1.1, label="SSMI observed")
        axs[0].plot(t, sf, color=ccol, ls="--", lw=1.1, label=f"SSMI from RAWSE, H{H}")
        axs[0].set_ylabel("SSMI (-)")
        axs[0].legend(handles=_legend_handles(True), ncol=3, loc="lower left", fontsize=10)
        axs[0].set_title(f"SSMI and drought classes, {d}, H{H}, test period")
        _strip(axs[1], t, co, 1.1); _strip(axs[1], t, cf, 0.1)
        axs[1].set_yticks([0.5, 1.5]); axs[1].set_yticklabels([f"RAWSE H{H}", "Observed"])
        axs[1].set_ylim(0, 2); axs[1].grid(False)
        axs[1].set_title("Daily drought class (dark red = Severe, orange = Warning, light = Watch, white = Normal)")
        axs[1].set_xlabel("Target date (year)"); _years(axs[1], 1, 11)
        fig.tight_layout()
        reg.append(_save(fig, f"F32b_{d}_H{H}", sub, "SSMI_observed_vs_RAWSE",
                         f"Observed and RAWSE SSMI with classes, {d}, H{H}, test period"))

    # F32c: grid, every district x every horizon
    fig, axs = plt.subplots(len(dists), len(Hs), figsize=(4.8 * len(Hs), 2.7 * len(dists)), squeeze=False, sharey=True)
    for i, d in enumerate(dists):
        for j, H in enumerate(Hs):
            ax = axs[i, j]
            if (d, H) not in TS:
                ax.set_visible(False); continue
            t, so, sf, _, _ = TS[(d, H)]
            _bands(ax); ax.plot(t, so, "k-", lw=0.6); ax.plot(t, sf, color=ccol, lw=0.6, ls="--")
            _years(ax, 2, 10)
            if i == 0:
                ax.set_title(f"Lead time H = {H} d", fontweight="bold", fontsize=13)
            if j == 0:
                ax.set_ylabel(f"{d}\nSSMI (-)", fontweight="bold", fontsize=12)
            if i == len(dists) - 1:
                ax.set_xlabel("Target date (year)", fontsize=11)
    fig.suptitle("SSMI and drought classes: observed vs RAWSE forecast, every district x horizon, test period",
                 y=1.0, fontsize=15)
    fig.tight_layout()
    fig.legend(handles=_legend_handles(True), ncol=6, loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=12)
    reg.append(_save(fig, "F32c_all", sub, "SSMI_all_districts_horizons",
                     "Observed vs RAWSE SSMI, districts x horizons"))

    # F32d: one grid per horizon, all districts stacked
    for H in Hs:
        fig, axs = plt.subplots(len(dists), 1, figsize=(16, 2.6 * len(dists)), sharex=True)
        for ax, d in zip(np.atleast_1d(axs), dists):
            t, so, sf, _, _ = TS[(d, H)]
            _bands(ax); ax.plot(t, so, "k-", lw=0.8); ax.plot(t, sf, color=ccol, lw=0.8, ls="--")
            ax.set_ylabel(f"{d}\nSSMI (-)", fontweight="bold"); _years(ax, 1, 11)
        np.atleast_1d(axs)[-1].set_xlabel("Target date (year)")
        fig.suptitle(f"SSMI and drought classes: observed vs RAWSE forecast, H{H}, every district, test period", y=1.0)
        fig.tight_layout()
        fig.legend(handles=_legend_handles(True), ncol=6, loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=11)
        reg.append(_save(fig, f"F32d_H{H}", sub, "SSMI_all_districts",
                         f"Observed vs RAWSE SSMI, all districts, H{H}"))
    _register_many(reg)
