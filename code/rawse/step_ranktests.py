"""
STEP 11 - Non-parametric multiple-model comparison over ALL models (NEW).

  T63  Friedman test per horizon (blocks = 7 districts) and over all 35 district x horizon
       cases (blocks = 35): chi2, p, Iman-Davenport F and p, Kendall W, Nemenyi critical
       difference (CD, alpha = 0.05)
  T64  mean Friedman rank of every model (per horizon and overall)
  T65  Nemenyi post-hoc p-values for every pair of models (per horizon and overall)
  T66  Wilcoxon signed-rank test, RAWSE vs every model, Holm-adjusted (per horizon over the
       7 districts and overall over the 35 cases)
  F59  critical-difference (CD) diagrams (Demsar 2006), per horizon and overall
  F60  mean-rank heat-map, model x horizon (colour only)
  F61  Nemenyi pairwise significance matrix (overall)

Ranks are computed on RMSE (rank 1 = lowest RMSE). Districts are neighbouring and correlated,
so the per-horizon tests (n = 7) are reported as descriptive; the 35-case test has more blocks
but the cases are not independent either. T42-T44 (DM-HLN with HAC, block bootstrap) remain
the primary significance tests for RAWSE.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

import config
from rawse.plotstyle import plt, style
from rawse.step_diagnostics import ACTIVE, ORDER, SUB, _save, _register_many
from rawse.stats import holm
from rawse.utils import get_logger, save_table

log = get_logger()
METRIC = "RMSE"


def q_alpha(k, alpha=0.05):
    """Nemenyi critical value q_alpha = studentized range quantile / sqrt(2), any k."""
    return float(stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2))


def friedman_block(mat):
    """mat: blocks x models (lower = better). Returns dict of statistics and mean ranks."""
    mat = mat.dropna(axis=1)
    n, k = mat.shape
    R = mat.rank(axis=1, method="average")
    mr = R.mean()
    chi2, p = stats.friedmanchisquare(*[mat[c].values for c in mat.columns])
    Ff = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) - chi2 > 0 else np.inf
    pF = float(stats.f.sf(Ff, k - 1, (k - 1) * (n - 1))) if np.isfinite(Ff) else 0.0
    cd = q_alpha(k) * np.sqrt(k * (k + 1) / (6 * n))
    se = np.sqrt(k * (k + 1) / (6 * n))
    names = list(mat.columns)
    P = pd.DataFrame(np.ones((k, k)), index=names, columns=names)
    for i in range(k):
        for j in range(i + 1, k):
            z = abs(mr.iloc[i] - mr.iloc[j]) / se
            pv = float(stats.studentized_range.sf(z * np.sqrt(2), k, np.inf))
            P.iloc[i, j] = P.iloc[j, i] = pv
    return dict(n_blocks=n, k_models=k, friedman_chi2=float(chi2), friedman_p=float(p),
                ImanDavenport_F=float(Ff), ImanDavenport_p=pF, kendall_W=float(chi2 / (n * (k - 1))),
                nemenyi_q005=q_alpha(k), nemenyi_CD=float(cd)), mr.sort_values(), P


def cd_diagram(mr, cd, title):
    """Demsar-style critical-difference diagram. Models joined by a bar are not significantly
    different (Nemenyi, alpha = 0.05)."""
    mr = mr.sort_values(); k = len(mr)
    lo, hi = 1, k
    fig_h = 1.6 + 0.26 * k
    fig, ax = plt.subplots(figsize=(14, fig_h))
    ax.set_xlim(lo - 0.5, hi + 0.5); ax.set_ylim(0, 1.13); ax.axis("off")
    yax = 0.92
    ax.plot([lo, hi], [yax, yax], "k-", lw=1.2)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [yax, yax + 0.02], "k-", lw=1)
        ax.text(t, yax + 0.035, str(t), ha="center", va="bottom", fontsize=10)
    ax.plot([lo, lo + cd], [yax + 0.075, yax + 0.075], "r-", lw=2.5)
    ax.text(lo + cd / 2, yax + 0.09, "CD", ha="center", va="bottom", color="r", fontsize=10)
    half = int(np.ceil(k / 2))
    step = (yax - 0.08) / (half + 1)
    for i, (m, r) in enumerate(mr.items()):
        left = i < half
        row = i if left else k - 1 - i
        y = yax - (row + 1) * step
        x_txt = lo - 0.4 if left else hi + 0.4
        c = style(m)["color"]; fw = "bold" if m == "RAWSE" else "normal"
        ax.plot([r, r, x_txt], [yax, y, y], color=c, lw=1.2)
        ax.text(x_txt + (-0.05 if left else 0.05), y, m, ha="right" if left else "left", va="center",
                fontsize=10, color="k", fontweight=fw)
    # cliques: maximal groups whose rank span < CD
    vals = mr.values; cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for c_i, (a, b) in enumerate(cliques):
        y = yax - 0.03 - 0.022 * (c_i % 8)
        ax.plot([vals[a] - 0.05, vals[b] + 0.05], [y, y], "k-", lw=3.5, solid_capstyle="round")
    ax.set_title(title, fontsize=12, pad=12)
    return fig


def run():
    path = os.path.join(config.TAB_DIR, "T54_all_models_full_metrics_by_district_horizon.csv")
    if not os.path.exists(path):
        log.warning("[ranktests] T54 missing; run step 10 first"); return
    M = pd.read_csv(path)
    M = M[M.model.isin(ACTIVE)]
    Hs = sorted(M.H.unique())
    rows, ranks, pairs, reg = [], [], [], []

    def one(sub, label):
        mat = sub.pivot_table(index=["district", "H"], columns="model", values=METRIC)
        mat = mat[[m for m in ORDER if m in mat.columns]].dropna(axis=1)
        st, mr, P = friedman_block(mat)
        rows.append(dict(scope=label, **st))
        for m, r in mr.items():
            ranks.append(dict(scope=label, model=m, mean_rank=r))
        Pl = P.stack().rename("nemenyi_p").reset_index()
        Pl.columns = ["model_a", "model_b", "nemenyi_p"]; Pl.insert(0, "scope", label)
        pairs.append(Pl[Pl.model_a < Pl.model_b])
        return st, mr, P

    for H in Hs:
        st, mr, _ = one(M[M.H == H], f"H{H}")
        fig = cd_diagram(mr, st["nemenyi_CD"], f"Critical-difference diagram, H{H} (Friedman over 7 districts, "
                                               f"Nemenyi alpha = 0.05; bars join models not significantly different)")
        reg.append(_save(fig, f"F59_H{H}", "F59_Friedman_CD_diagrams", "critical_difference",
                         f"Friedman / Nemenyi critical-difference diagram on RMSE, H{H}"))
    st, mr, P = one(M, "all 35 district x horizon cases")
    fig = cd_diagram(mr, st["nemenyi_CD"], "Critical-difference diagram, all districts and horizons "
                                           "(Friedman over 35 cases, Nemenyi alpha = 0.05)")
    reg.append(_save(fig, "F59_all", "F59_Friedman_CD_diagrams", "critical_difference_all_cases",
                     "Friedman / Nemenyi CD diagram over all 35 district x horizon cases"))

    FT = pd.DataFrame(rows)
    save_table(FT, "T63", "Friedman_ImanDavenport_test_all_models",
               "Friedman test on RMSE ranks of every model: per horizon (blocks = 7 districts) and over "
               "all 35 district x horizon cases; Iman-Davenport F correction, Kendall W, Nemenyi CD "
               "(alpha 0.05). Districts are spatially correlated: treat as descriptive.",
               "R3-7, R1-1, new ML comparison")
    MR = pd.DataFrame(ranks)
    save_table(MR, "T64", "Friedman_mean_ranks_all_models", "Mean Friedman rank (1 = best RMSE)",
               "R3-7, new ML comparison")
    save_table(pd.concat(pairs), "T65", "Nemenyi_posthoc_pairwise_p",
               "Nemenyi post-hoc p-value for every pair of models (per horizon and overall)",
               "R3-7, new ML comparison")

    # Wilcoxon RAWSE vs every model
    rows = []
    for scope, sub in [(f"H{H}", M[M.H == H]) for H in Hs] + [("all 35 cases", M)]:
        mat = sub.pivot_table(index=["district", "H"], columns="model", values=METRIC)
        for m in [o for o in ORDER if o in mat.columns and o != "RAWSE"]:
            d = (mat["RAWSE"] - mat[m]).dropna()
            if (d == 0).all():
                rows.append(dict(scope=scope, comparator=m, n=len(d), W=np.nan, p_value=1.0,
                                 RAWSE_lower_RMSE_in=int((d < 0).sum()), median_RMSE_diff=0.0)); continue
            w, p = stats.wilcoxon(d, zero_method="zsplit", alternative="two-sided")
            rows.append(dict(scope=scope, comparator=m, n=len(d), W=float(w), p_value=float(p),
                             RAWSE_lower_RMSE_in=int((d < 0).sum()), median_RMSE_diff=float(d.median())))
    WX = pd.DataFrame(rows)
    WX["p_holm"] = np.nan
    for s in WX.scope.unique():
        k = WX.scope == s
        WX.loc[k, "p_holm"] = holm(WX.loc[k, "p_value"].to_numpy())
    WX["RAWSE_sig_better"] = (WX.median_RMSE_diff < 0) & (WX.p_holm < 0.05)
    save_table(WX, "T66", "Wilcoxon_RAWSE_vs_every_model",
               "Wilcoxon signed-rank test of RMSE(RAWSE) - RMSE(model) over districts (per horizon, n = 7: "
               "smallest attainable p = 0.016) and over all 35 cases; Holm within each scope",
               "R3-7, new ML comparison")

    # F60 mean-rank heat-map
    hm = MR[MR.scope.str.startswith("H")].pivot(index="model", columns="scope", values="mean_rank")
    hm = hm.reindex(index=[m for m in ORDER if m in hm.index], columns=[f"H{h}" for h in Hs])
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(hm) + 2))
    im = ax.imshow(hm.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(hm.columns))); ax.set_xticklabels(hm.columns)
    ax.set_yticks(range(len(hm.index))); ax.set_yticklabels(hm.index, fontsize=9); ax.grid(False)
    fig.colorbar(im, ax=ax, label="Mean Friedman rank (1 = best)")
    ax.set_title("Friedman mean rank of every model by horizon (values in T64)")
    reg.append(_save(fig, "F60", "F59_Friedman_CD_diagrams", "mean_rank_heatmap",
                     "Mean Friedman rank, model x horizon"))

    # F61 Nemenyi significance matrix (overall)
    order = list(mr.index)
    Pm = P.loc[order, order]
    fig, ax = plt.subplots(figsize=(0.38 * len(order) + 3, 0.38 * len(order) + 2))
    im = ax.imshow((Pm.values < 0.05).astype(float), cmap="Greys", vmin=0, vmax=1.6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=70, ha="right", fontsize=9)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=9); ax.grid(False)
    ax.set_title("Nemenyi pairwise test, all 35 cases (dark = significantly different, p < 0.05)\n"
                 "models ordered by mean rank; p-values in T65")
    reg.append(_save(fig, "F61", "F59_Friedman_CD_diagrams", "Nemenyi_significance_matrix",
                     "Pairwise Nemenyi significance over all 35 cases"))
    _register_many(reg)
    log.info("[ranktests] done")
