"""
STEP 4 - Prediction intervals: separate calibration block, ACI, stratified coverage.
Answers R1-5, R3-5, R4-4.
"""
import numpy as np
import pandas as pd

import config
from rawse import common as C
from rawse import data as D
from rawse.conformal import coverage_table, intervals
from rawse.drought import SSMI, classify
from rawse.plotstyle import plt
from rawse.utils import hfid, get_logger, save_fig, save_table, season_of

log = get_logger()
METHODS = ["SplitConformal", "ACI", "MCDropout"]


def run():
    Pall = C.load_all(None)
    raw = D.load_raw(); b = D.split_boundaries(raw[config.DATE_COL])
    rows, strat, qrows, examples = [], [], [], {}
    for (d, H), f in Pall.items():
        iv, q, ncal = intervals(f)
        te = f[f.split == "test"]
        y = te.y_obs.to_numpy()
        sm = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)[config.TARGET]
        tr = sm[sm.index < b[1]]
        ss = SSMI(sm, b[1])
        cls_t = classify(ss(te.y_obs, te.target_date)); cls_i = classify(ss(te.y_issue, te.issue_date))
        t1, t2 = np.quantile(tr, [1 / 3, 2 / 3])
        state = np.where(y <= t1, "Dry tercile", np.where(y >= t2, "Wet tercile", "Middle tercile"))
        cross = np.where((cls_t != cls_i), "Class-change (threshold crossing)", "No class change")
        qrows.append(dict(district=d, H=H, n_calibration=ncal, split_conformal_halfwidth=q,
                          calibration_period=f"{f[f.split=='cal'].target_date.min().date()} to "
                                             f"{f[f.split=='cal'].target_date.max().date()}"))
        if H == min(config.HORIZONS):
            examples[d] = (te, iv)
        for mth in METHODS:
            lo, hi = iv[f"{mth}_lo"].to_numpy(), iv[f"{mth}_hi"].to_numpy()
            cov = (y >= lo) & (y <= hi)
            rows.append(dict(district=d, H=H, method=mth, coverage=cov.mean(),
                             mean_width=np.mean(hi - lo), median_width=np.median(hi - lo),
                             width_over_RMSE=np.mean(hi - lo) / np.sqrt(np.mean((te.RAWSE - y) ** 2)),
                             interval_score=np.mean((hi - lo) + 2 / config.ALPHA * ((lo - y) * (y < lo) + (y - hi) * (y > hi)))))
            for gname, groups in [("season", season_of(te.target_date)),
                                  ("moisture_state", state), ("warning_class", cls_t),
                                  ("threshold_crossing", cross)]:
                t = coverage_table(y, lo, hi, groups); t.insert(0, "stratifier", gname)
                t.insert(0, "method", mth); t.insert(0, "H", H); t.insert(0, "district", d)
                strat.append(t)
    R = pd.DataFrame(rows); S = pd.concat(strat)
    save_table(pd.DataFrame(qrows), "T29", "conformal_calibration_block_and_quantile",
               "Conformal quantile estimated on the separate calibration block only", "R3-5, R4-4, R1-5")
    T30 = R.groupby(["H", "method"])[["coverage", "mean_width", "width_over_RMSE", "interval_score"]].mean().reset_index()
    save_table(T30, "T30", "interval_coverage_width_summary",
               "Nominal 95%: empirical test coverage, width and interval score (district mean)",
               "R1-5, R3-5, R4-4")
    save_table(R, "T31", "interval_coverage_width_by_district", "Per district and horizon", "R3-5")
    agg = S.groupby(["H", "method", "stratifier", "group"]).apply(
        lambda g: pd.Series({"coverage": np.average(g.coverage, weights=g.n),
                             "mean_width": np.average(g.mean_width, weights=g.n), "n": g.n.sum()})).reset_index()
    for i, st in enumerate(["season", "moisture_state", "warning_class", "threshold_crossing"]):
        save_table(agg[agg.stratifier == st].drop(columns="stratifier"), f"T3{2 + i}",
                   f"coverage_by_{st}", f"Coverage and width by {st.replace('_', ' ')}",
                   "R3-5, R4-4")

    H1 = min(config.HORIZONS)
    for i, st, H_ in [(i_, st_, h) for h in config.HORIZONS for i_, st_ in enumerate(["season", "warning_class"])]:
        g = agg[(agg.stratifier == st) & (agg.H == H_)]
        if not len(g):
            continue
        fig, ax = plt.subplots(figsize=(11, 6))
        groups = list(g.group.unique()); x = np.arange(len(groups)); w = 0.27
        for j, (m, col, hatch) in enumerate(zip(METHODS, ["#0072B2", "#009E73", "#999999"], ["", "//", ".."])):
            q = g[g.method == m].set_index("group").reindex(groups)
            ax.bar(x + (j - 1) * w, q.coverage, w, label=m, color=col, hatch=hatch, edgecolor="k")
        ax.axhline(1 - config.ALPHA, color="r", ls="--", label="nominal 95%")
        ax.set_xticks(x); ax.set_xticklabels(groups, rotation=15, ha="right"); ax.set_ylim(0.5, 1.02)
        ax.set_ylabel("Empirical coverage"); ax.legend(); ax.set_title(f"Coverage by {st.replace('_', ' ')}, H{H_}")
        save_fig(fig, hfid(f"F2{3 + i}", H_, H1), f"coverage_by_{st}_H{H_}", "Stratified coverage", "R3-5, R4-4")

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for m, col, ls, mk in zip(METHODS, ["#0072B2", "#009E73", "#999999"], ["-", "--", ":"], ["o", "s", "^"]):
        g = T30[T30.method == m]
        axs[0].plot(g.H, g.coverage, marker=mk, color=col, ls=ls, lw=2, label=m)
        axs[1].plot(g.H, g.mean_width, marker=mk, color=col, ls=ls, lw=2, label=m)
    axs[0].axhline(1 - config.ALPHA, color="r", ls="--", label="nominal 95%")
    axs[0].set_ylim(0, 1.02); axs[0].set_ylabel("Empirical test coverage"); axs[0].legend()
    axs[1].set_ylabel("Mean interval width (-)"); axs[1].legend()
    for ax in axs:
        ax.set_xticks(config.HORIZONS); ax.set_xlabel("Lead time H (days)")
    axs[0].set_title("Coverage by horizon"); axs[1].set_title("Width by horizon")
    save_fig(fig, "F25", "coverage_and_width_vs_horizon", "Coverage/width by horizon", "R3-5, R4-4")

    d0 = sorted(examples)[0]; te, iv = examples[d0]
    yr = te.target_date.dt.year; ysel = sorted(set(yr))[len(set(yr)) // 2]
    m = (te.target_date.dt.year == ysel).to_numpy()
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.fill_between(te.target_date[m], iv.ACI_lo[m], iv.ACI_hi[m], color="#56B4E9", alpha=0.4, label="ACI 95%")
    ax.plot(te.target_date[m], iv.SplitConformal_lo[m], "--", color="#009E73", label="Split conformal 95%")
    ax.plot(te.target_date[m], iv.SplitConformal_hi[m], "--", color="#009E73")
    ax.plot(te.target_date[m], te.y_obs[m], "k-", lw=1.8, label="Reference GWETROOT")
    ax.plot(te.target_date[m], te.RAWSE[m], color="#D55E00", lw=1.5, ls="-.", label="RAWSE")
    ax.legend(ncol=2); ax.set_ylabel("Root-zone wetness (-)"); ax.set_title(f"Prediction intervals, {d0}, {ysel}, H{H1}")
    save_fig(fig, "F26", "prediction_interval_example", "Interval example", "R3-5")
    log.info("[uncertainty] done")
