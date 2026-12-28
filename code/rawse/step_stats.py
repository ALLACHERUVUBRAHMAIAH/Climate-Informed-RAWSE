"""
STEP 6 - Significance and effect sizes under serial dependence and clustering.
Answers R3-7, R4m3, R1-1, R2-2.
"""
import os

import numpy as np
import pandas as pd

import config
from rawse import common as C
from rawse.plotstyle import plt
from rawse.stats import dm_hln, friedman, holm, mixed_model
from rawse.utils import hfid, get_logger, save_fig, save_table

log = get_logger()
COMPARATORS = ["Ens_Mean", "Ens_InvRMSE", "LSTM", "GRU", "TCN", "CNN", "CNN_LSTM", "AR", "ARX",
               "XGBoost", "GRU_SMonly", "Persistence"]
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
               10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426,
               17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544}


def run():
    P = C.load_all("test"); dists = sorted({d for d, _ in P}); Hs = sorted({h for _, h in P})
    rows = []
    for (d, H), f in P.items():
        e1 = (f.RAWSE - f.y_obs).to_numpy()
        for m in COMPARATORS:
            if m not in f:
                continue
            e2 = (f[m] - f.y_obs).to_numpy()
            st, p, L = dm_hln(e1, e2, H)
            rows.append(dict(district=d, H=H, comparator=m, DM_HLN=st, p_value=p, NW_lag=L,
                             pct_RMSE_reduction=100 * (1 - np.sqrt(np.mean(e1 ** 2)) / np.sqrt(np.mean(e2 ** 2)))))
    DM = pd.DataFrame(rows)
    DM["p_holm"] = np.nan
    for H in Hs:
        m = DM.H == H
        DM.loc[m, "p_holm"] = holm(DM.loc[m, "p_value"].to_numpy())
    DM["RAWSE_significantly_better"] = (DM.DM_HLN < 0) & (DM.p_holm < 0.05)
    DM["RAWSE_significantly_worse"] = (DM.DM_HLN > 0) & (DM.p_holm < 0.05)
    save_table(DM, "T42", "Diebold_Mariano_HLN_HAC_Holm",
               "Squared-error loss; Newey-West HAC variance (Bartlett, lag shown); HLN correction; "
               "Holm adjustment over all district x comparator tests within each horizon. "
               "Negative statistic = RAWSE more accurate.", "R3-7, R4m3")
    S = DM.groupby(["H", "comparator"]).agg(
        mean_pct_RMSE_reduction=("pct_RMSE_reduction", "mean"),
        districts_RAWSE_sig_better=("RAWSE_significantly_better", "sum"),
        districts_RAWSE_sig_worse=("RAWSE_significantly_worse", "sum"),
        n_districts=("district", "count")).reset_index()
    save_table(S, "T43", "Diebold_Mariano_summary",
               "Effect size first (mean % RMSE reduction), then count of districts with Holm-"
               "significant differences", "R3-7, R4m3, R2-2")

    rows = []
    for H in Hs:
        EA = C.error_matrix(P, H, "RAWSE", dists)
        for m in COMPARATORS:
            if m not in P[(dists[0], H)]:
                continue
            pct, lo, hi = C.pooled_mbb(EA, C.error_matrix(P, H, m, dists))
            rows.append(dict(H=H, comparator=m, pct_RMSE_reduction=pct, ci95_low=lo, ci95_high=hi,
                             practically_relevant=abs(pct) >= 2.0))
    save_table(pd.DataFrame(rows), "T44", "effect_sizes_block_bootstrap_CI",
               f"Pooled % RMSE reduction of RAWSE with moving-block bootstrap CI (block {config.BLOCK_LEN} d, "
               f"B={config.N_BOOT}); 'practically relevant' flag at >= 2 %", "R3-7, R4m3, R2-2, R1-1")

    # ---------------- seeds: clustered analysis
    srows = []
    for H in config.SEED_HORIZONS:
        for d in dists:
            p = os.path.join(config.PRED_DIR, f"seeds_{d}_H{H}.csv")
            if not os.path.exists(p):
                continue
            s = pd.read_csv(p); s = s[s.split == "test"]
            ens = pd.read_csv(C.ens_path(d, H)); ensv = ens[ens.split == "val"]
            for seed in config.SEEDS:
                cols = [f"{m}__seed{seed}" for m in config.DEEP_MODELS]
                # identical RAWSE recipe applied to this seed's base predictions
                from rawse.ensemble import fit_rawse
                sv = pd.read_csv(p); sv = sv[sv.split == "val"]
                fit = fit_rawse(sv[cols].to_numpy(), sv.y_obs.to_numpy(),
                                ensv[[f"{m}_unc" for m in config.DEEP_MODELS]].to_numpy().mean(0))
                ra = s[cols].to_numpy() @ fit["w"]; mean = s[cols].to_numpy().mean(1)
                y = s.y_obs.to_numpy(); r = lambda x: float(np.sqrt(np.mean((x - y) ** 2)))
                row = dict(district=d, H=H, seed=seed, RMSE_RAWSE=r(ra), RMSE_Ens_Mean=r(mean))
                for m, c in zip(config.DEEP_MODELS, cols):
                    row[f"RMSE_{m}"] = r(s[c].to_numpy())
                srows.append(row)
    if srows:
        SD = pd.DataFrame(srows)
        best_col = {m: f"RMSE_{m}" for m in ["Ens_Mean"] + config.DEEP_MODELS}
        T45 = []
        for (d, H), g in SD.groupby(["district", "H"]):
            for m, col in best_col.items():
                diff = g[col] - g.RMSE_RAWSE
                T45.append(dict(district=d, H=H, comparator=m, mean_RMSE_diff=diff.mean(),
                                sd_RMSE_diff=diff.std(ddof=1), n_seeds=len(g),
                                RAWSE_better_in_all_seeds=bool((diff > 0).all())))
        T45 = pd.DataFrame(T45)
        save_table(SD, "T45", "multiseed_RMSE_by_district_seed", "Raw seed results", "R3-7")
        save_table(T45, "T46", "multiseed_paired_difference_by_district",
                   "Per district mean +/- SD over seeds of RMSE(comparator) - RMSE(RAWSE). Seeds are "
                   "repeated fits on the same data, NOT independent samples.", "R3-7")
        mm = []
        for H in config.SEED_HORIZONS:
            for m, col in best_col.items():
                g = SD[SD.H == H].copy(); g["diff"] = 1e4 * (g[col] - g.RMSE_RAWSE)
                r = mixed_model(g); r = {k: (v / 1e4 if k in ("estimate", "ci_low", "ci_high") else v) for k, v in r.items()}
                mm.append(dict(H=H, comparator=m, **r))
        save_table(pd.DataFrame(mm), "T47", "multiseed_mixed_model_district_random_effect",
                   "RMSE(comparator) - RMSE(RAWSE) ~ 1 + (1 | district): seed runs nested in districts", "R3-7")
        fig, ax = plt.subplots(figsize=(11, 6))
        data = [1e3 * (SD[col] - SD.RMSE_RAWSE).values for col in best_col.values()]
        ax.boxplot(data, showmeans=True)
        ax.set_xticks(range(1, len(best_col) + 1)); ax.set_xticklabels(list(best_col))
        ax.axhline(0, color="r", ls="--"); ax.set_ylabel("RMSE(model) - RMSE(RAWSE)  (x 1e-3)")
        ax.set_title("Seed-to-seed spread of the RAWSE advantage (all districts, H1)")
        plt.setp(ax.get_xticklabels(), rotation=15)
        save_fig(fig, "F34", "multiseed_RMSE_difference_spread", "Seed variability", "R3-7")

    perf = pd.read_csv(os.path.join(config.CACHE_DIR, "perf_test.csv"))
    rows = []
    for H in Hs:
        mat = perf[(perf.H == H) & perf.model.isin(config.DEEP_MODELS + ["Ens_Mean", "RAWSE", "AR", "ARX"])]\
            .pivot(index="district", columns="model", values="RMSE")
        if len(mat) < 3:
            continue
        st, p, W, ranks, _ = friedman(mat)
        k = mat.shape[1]; cd = NEMENYI_Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * len(mat)))
        for mdl, r in ranks.items():
            rows.append(dict(H=H, model=mdl, mean_rank=r, friedman_chi2=st, friedman_p=p,
                             kendall_W=W, nemenyi_CD=cd))
    if rows:
        FR = pd.DataFrame(rows)
        save_table(FR, "T48", "Friedman_mean_ranks_descriptive",
                   "Descriptive only: 7 neighbouring districts are not independent replicates", "R3-7, R1-1")
        H1 = Hs[0]
        for H_ in sorted(FR.H.unique()):
            g = FR[FR.H == H_].sort_values("mean_rank")
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(g.model, g.mean_rank, color=["#D55E00" if m == "RAWSE" else "#0072B2" for m in g.model])
            cd = g.nemenyi_CD.iloc[0]
            ax.errorbar(g.mean_rank, g.model, xerr=cd / 2, fmt="none", ecolor="k", capsize=4)
            ax.invert_yaxis(); ax.set_xlabel("Mean rank across districts (error bars = Nemenyi CD/2)")
            ax.set_title(f"Friedman mean ranks, H{H_} (descriptive)")
            save_fig(fig, hfid("F35", H_, H1), f"Friedman_mean_ranks_H{H_}", "Rank plot with CD", "R3-7, R1-1")

    H1 = Hs[0]
    for H_ in Hs:
        g = DM[DM.H == H_].pivot(index="district", columns="comparator", values="pct_RMSE_reduction")
        sig = DM[DM.H == H_].pivot(index="district", columns="comparator", values="p_holm")
        g = g[[c for c in COMPARATORS if c in g]]; sig = sig[g.columns]
        fig, ax = plt.subplots(figsize=(14, 6))
        lim = np.nanmax(np.abs(g.values.clip(-30, 30)))
        im = ax.imshow(g.values.clip(-lim, lim), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                star = "*" if sig.values[i, j] < 0.05 else ""
                ax.text(j, i, star, ha="center", va="center", fontsize=14)
        ax.set_xticks(range(g.shape[1])); ax.set_xticklabels(g.columns, rotation=30, ha="right")
        ax.set_yticks(range(g.shape[0])); ax.set_yticklabels(g.index); ax.grid(False)
        fig.colorbar(im, ax=ax, label="% RMSE reduction by RAWSE")
        ax.set_title(f"RAWSE vs comparators, H{H_} (* Holm-adjusted DM-HLN p < 0.05)")
        save_fig(fig, hfid("F33", H_, H1), f"DM_effect_size_heatmap_H{H_}", "Effect sizes with significance", "R3-7, R4m3")
    log.info("[stats] done")
