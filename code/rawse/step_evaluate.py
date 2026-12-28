"""
STEP 3 - Accuracy, baselines, ensemble ablation, weights, multi-horizon, regimes.
Answers R1-1, R1-3, R1-4, R1m1-3, R1m6, R1m8, R2-2, R2m6, R3-3, R3-4, R3m1, R4-1, R4-2,
R4-6, R4m2.
"""
import os

import numpy as np
import pandas as pd

import config
from rawse import common as C
from rawse import data as D
from rawse.drought import SSMI, annual_classes, classify
from rawse.ensemble import VARIANTS
from rawse.plotstyle import plt, style
from rawse.utils import get_logger, hfid, metrics, save_fig, save_table, season_of

log = get_logger()
MET = ["RMSE", "MAE", "MAPE", "R2"]


def _perf(P, models):
    rows = []
    for (d, H), f in P.items():
        for m in C.available(models, f):
            rows.append(dict(district=d, H=H, model=m, **metrics(f["y_obs"], f[m])))
    return pd.DataFrame(rows)


def run():
    P = C.load_all("test")
    dists = sorted({d for d, _ in P}); Hs = sorted({h for _, h in P}); H1 = Hs[0]
    models = C.MAIN_MODELS
    perf = _perf(P, models)
    perf.to_csv(os.path.join(config.CACHE_DIR, "perf_test.csv"), index=False)

    # ---------------- T13 per-district, H1
    t = perf[perf.H == H1].drop(columns="H")
    save_table(t, "T13", f"test_performance_by_district_H{H1}",
               "Test-period metrics per district (original units; one metrics function)",
               "R1m1, R3m1, R4m2")

    # ---------------- T14 pooled vs district-mean, all horizons
    rows = []
    for H in Hs:
        for m in models:
            ys, ps = [], []
            for d in dists:
                f = P[(d, H)]
                if m in f:
                    ys.append(f["y_obs"].to_numpy()); ps.append(f[m].to_numpy())
            if not ys:
                continue
            pooled = metrics(np.concatenate(ys), np.concatenate(ps))
            dm = perf[(perf.H == H) & (perf.model == m)][MET + ["Bias"]].mean()
            rows.append(dict(H=H, model=m, **{f"districtMean_{k}": dm[k] for k in MET},
                             **{f"pooled_{k}": pooled[k] for k in MET}))
    T14 = pd.DataFrame(rows)
    save_table(T14, "T14", "test_performance_pooled_and_district_mean_all_horizons",
               "Both aggregations reported. The paper quotes DISTRICT MEAN. Pooled R2 includes "
               "between-district variance, so pooled R2 and RMSE rankings can differ (explains the "
               "old Table 8 TCN/GRU R2 vs RMSE mismatch).", "R1m1, R4m2, R1-1, R3-3, R2-2")

    # ---------------- T15 consistency check + T16 win counts
    rows = []
    for (d, H), g in perf.groupby(["district", "H"]):
        r_rmse = g.set_index("model")["RMSE"].rank(); r_r2 = (-g.set_index("model")["R2"]).rank()
        rows.append(dict(district=d, H=H, RMSE_and_R2_rankings_identical=bool((r_rmse == r_r2).all())))
    save_table(pd.DataFrame(rows), "T15", "consistency_check_RMSE_vs_R2_rankings",
               "Within a district (same y) RMSE and R2 rankings must agree; True everywhere",
               "R1m1")
    rows = []
    for H in Hs:
        for comp_name, comp in [("vs 5 deep base learners", config.DEEP_MODELS),
                                ("vs base learners + Ens_Mean", config.DEEP_MODELS + ["Ens_Mean"]),
                                ("vs all reference + deep + Ens_Mean",
                                 C.REF_MODELS + ["GRU_SMonly"] + config.DEEP_MODELS + ["Ens_Mean"])]:
            wins = 0; ties = 0; total = 0
            for d in dists:
                g = perf[(perf.H == H) & (perf.district == d)].set_index("model")
                cand = [m for m in comp + ["RAWSE"] if m in g.index]
                for k in MET:
                    v = g.loc[cand, k]
                    best = v.max() if k == "R2" else v.min()
                    tol = 1e-9 * max(1.0, abs(best))
                    if abs(v["RAWSE"] - best) <= tol:
                        # tied with an identical forecast counts as a tie
                        others = v.drop("RAWSE")
                        if (abs(others - best) <= tol).any():
                            ties += 1
                        else:
                            wins += 1
                    total += 1
            rows.append(dict(H=H, comparison=comp_name, RAWSE_wins=wins, RAWSE_ties=ties,
                             RAWSE_losses=total - wins - ties, comparisons=total,
                             text=f"{wins} wins, {ties} ties, {total - wins - ties} losses of {total}"))
    save_table(pd.DataFrame(rows), "T16", "RAWSE_win_counts",
               "District x metric win counts computed ONCE (use these numbers in Results, "
               "Conclusions and Abstract)", "R1m2, R3m1, R4m2")

    # ---------------- T17 skill scores vs persistence and AR
    rows = []
    for (d, H), f in P.items():
        y = f["y_obs"].to_numpy()
        mse = lambda m: np.mean((f[m].to_numpy() - y) ** 2)
        for m in C.available(models, f):
            rows.append(dict(district=d, H=H, model=m, SS_vs_persistence=1 - mse(m) / mse("Persistence"),
                             SS_vs_AR=1 - mse(m) / mse("AR"), SS_vs_climatology=1 - mse(m) / mse("Climatology")))
    SS = pd.DataFrame(rows)
    T17 = SS.groupby(["H", "model"])[["SS_vs_persistence", "SS_vs_AR", "SS_vs_climatology"]].mean().reset_index()
    save_table(T17, "T17", "skill_scores_vs_persistence_AR_climatology",
               "MSE skill score 1 - MSE/MSE_ref (district mean). Positive = better than reference.",
               "R1-3, R3-3, R4-2, R1 general")

    # ---------------- T18 ensemble ablation by horizon (pooled block bootstrap vs Ens_Mean)
    rows = []
    for H in Hs:
        EB = C.error_matrix(P, H, "Ens_Mean", dists)
        best_single = T14[(T14.H == H) & T14.model.isin(config.DEEP_MODELS)].sort_values(
            "districtMean_RMSE").model.iloc[0]
        for v in VARIANTS + [best_single]:
            EA = C.error_matrix(P, H, v, dists)
            pct, lo, hi = C.pooled_mbb(EA, EB)
            dm = T14[(T14.H == H) & (T14.model == v)].iloc[0]
            rows.append(dict(H=H, variant=v if v != best_single else f"{v} (best single)",
                             districtMean_RMSE=dm["districtMean_RMSE"], pooled_RMSE=dm["pooled_RMSE"],
                             pct_RMSE_reduction_vs_Ens_Mean=pct, ci95_low=lo, ci95_high=hi,
                             significant=(lo > 0) or (hi < 0)))
    T18 = pd.DataFrame(rows)
    gd = C.gate_decisions()
    T18["RAWSE_weights"] = T18.H.map(lambda h: "n/a" if h not in gd else
                                     ("learned" if gd[h] else "equal (gate closed)"))
    save_table(T18, "T18", "ensemble_ablation_by_horizon",
               "Equal mean / inverse-RMSE / stacking only / reliability only / learned weights without "
               "gate (RAWSE_NoGate) / gated RAWSE / rolling RAWSE on IDENTICAL base predictions. Where "
               "RAWSE_weights = equal (gate closed), RAWSE is the equal-weight mean by construction, so "
               "its difference is exactly 0; 95% CI from moving-block bootstrap "
               f"(block {config.BLOCK_LEN} d, dates resampled jointly across districts)",
               "R1-1, R3-4, R4-1, R2-2")

    rows = []
    for (d, H), f in P.items():
        for v in VARIANTS:
            e_m = (f["Ens_Mean"] - f["y_obs"]).to_numpy(); e_v = (f[v] - f["y_obs"]).to_numpy()
            from rawse.stats import mbb_rmse_diff
            pct, lo, hi = mbb_rmse_diff(e_v, e_m, B=max(200, config.N_BOOT // 2))
            rows.append(dict(district=d, H=H, variant=v, pct_RMSE_reduction_vs_Ens_Mean=pct,
                             ci95_low=lo, ci95_high=hi))
    save_table(pd.DataFrame(rows), "T19", "ensemble_ablation_paired_by_district",
               "Paired % RMSE difference vs equal-weight mean per district and horizon", "R4-1, R1-1")

    rows = []
    for (d, H), f in P.items():
        s = season_of(f["target_date"])
        for v in VARIANTS + ["GRU", "AR", "Persistence"]:
            for se in sorted(set(s)):
                m = s == se
                rows.append(dict(district=d, H=H, season=se, model=v,
                                 RMSE=float(np.sqrt(np.mean((f.loc[m, v] - f.loc[m, "y_obs"]) ** 2)))))
    S = pd.DataFrame(rows)
    T20 = S.groupby(["H", "season", "model"]).RMSE.mean().unstack("model").reset_index()
    for v in VARIANTS:
        T20[f"{v}_pct_vs_Mean"] = 100 * (1 - T20[v] / T20["Ens_Mean"])
    save_table(T20, "T20", "ablation_and_baselines_by_season",
               "District-mean RMSE by season and horizon; % change vs equal mean", "R4-1, R3-3")

    # ---------------- weights (single source for every weight figure)
    W = pd.read_csv(os.path.join(config.CACHE_DIR, "weights.csv"))
    save_table(W, "T21", "RAWSE_weights_all_districts_horizons",
               "w_stack, w_rel, lambda*, tau*, final weights and the ablation weights. "
               "Fig F14/F15 are drawn from THIS table (fixes Fig 7 vs Table 15).",
               "R1m3, R3-4, R4-1, R4m5")
    ES = pd.read_csv(os.path.join(config.CACHE_DIR, "ens_summary.csv"))
    T22 = ES.groupby("H").agg(mean_error_corr=("mean_pairwise_val_error_corr", "mean"),
                              mean_lambda=("lambda_star", "mean"), min_lambda=("lambda_star", "min"),
                              max_lambda=("lambda_star", "max")).reset_index()
    save_table(T22, "T22", "base_model_error_correlation_and_lambda_by_horizon",
               "Do base learners disagree more at longer leads, and does lambda* respond?", "R1-1, R4-1")
    old = os.path.join(config.TAB_DIR, "T22b_RAWSE_validation_OOF_gain_by_horizon.csv")
    if os.path.exists(old):
        os.remove(old)                        # v11 table, superseded by the gate table below
    gp = os.path.join(config.CACHE_DIR, "gate.csv")
    if os.path.exists(gp):
        G = pd.read_csv(gp)
        save_table(G, "T22b", "RAWSE_validation_gate_by_horizon",
                   "Validation gate: out-of-fold RMSE gain of the learned weights over the equal mean for "
                   "each district (validation block only), pooled gain, threshold, and whether RAWSE uses "
                   "learned or equal weights at that horizon", "R1-1, R3-4, R4-1")
        L = G.melt(id_vars=["H", "pooled_oof_gain_pct", "threshold_pct", "RAWSE_uses"],
                   value_vars=[c for c in G.columns if c.startswith("oof_gain_")],
                   var_name="district", value_name="district_oof_gain_pct")
        L["district"] = L["district"].str.replace("oof_gain_", "", regex=False)
        save_table(L.sort_values(["H", "district"]), "T22d", "RAWSE_gate_decision_by_district_and_horizon",
                   "Gate decision for every district and horizon (the decision is taken per horizon from the "
                   "pooled validation gain; the district gains are shown for transparency)", "R1-1, R4-1")
        S = pd.DataFrame([dict(H=int(r.H), pooled_oof_gain_pct=r.pooled_oof_gain_pct,
                               **{f"threshold_{t:g}pct": ("learned" if r.pooled_oof_gain_pct >= t else "equal")
                                  for t in config.GATE_SENSITIVITY}) for r in G.itertuples()])
        save_table(S, "T22c", "RAWSE_gate_threshold_sensitivity",
                   "Which weights RAWSE would use at each horizon for other gate thresholds "
                   "(validation information only)", "R1-1")
    curves = pd.read_csv(os.path.join(config.CACHE_DIR, "oof_curves.csv"))
    save_table(curves, "T23", "lambda_tau_OOF_selection_curves",
               "Full blocked-OOF RMSE surface used to choose (lambda, tau)", "R3-4")
    RW = pd.read_csv(os.path.join(config.CACHE_DIR, "rolling_weights.csv"), parse_dates=["issue_date"])
    T24 = RW.groupby(["district", "H"])[config.DEEP_MODELS].agg(["mean", "std", "min", "max"])
    T24.columns = [f"{a}_{b}" for a, b in T24.columns]
    save_table(T24, "T24", "rolling_RAWSE_weight_variability",
               "RAWSE_Rolling weights re-estimated every 7 days from the last 90 verified forecasts: "
               "how much the weights actually change over time", "R3-4, R4-1", index=True)

    # ---------------- persistence vs climate inputs: SM-only, AR, ARX, regimes
    raw = D.load_raw(); b = D.split_boundaries(raw[config.DATE_COL])
    rows = []
    for (d, H), f in P.items():
        sm = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)[config.TARGET]
        ss = SSMI(sm, b[1])
        c_t = classify(ss(f["y_obs"], f["target_date"])); c_i = classify(ss(f["y_issue"], f["issue_date"]))
        dy = (f["y_obs"] - f["y_issue"]).to_numpy()
        reg = np.where(dy > 0.005, "Wetting (rise > 0.005)",
                       np.where(dy < -0.005, "Dry-down (fall > 0.005)", "Stable"))
        trans = (c_t != c_i) & (np.isin(c_t, ["Warning", "Severe"]) | np.isin(c_i, ["Warning", "Severe"]))
        groups = {"All test days": np.ones(len(f), bool), "Drought transition": trans,
                  "Monsoon onset/wetting (JJAS & rise)": (season_of(f["target_date"]) == "Monsoon (JJAS)") & (dy > 0.005)}
        for r in np.unique(reg):
            groups[r] = reg == r
        for gname, m in groups.items():
            if m.sum() < 10:
                continue
            for mod in ["Persistence", "AR", "ARX", "GRU_SMonly", "GRU", "RAWSE"]:
                rows.append(dict(district=d, H=H, regime=gname, model=mod, n=int(m.sum()),
                                 RMSE=float(np.sqrt(np.mean((f.loc[m, mod] - f.loc[m, "y_obs"]) ** 2)))))
    RG = pd.DataFrame(rows)
    T25 = RG.groupby(["H", "regime", "model"]).agg(RMSE=("RMSE", "mean"), n=("n", "sum")).reset_index()
    T25w = T25.pivot_table(index=["H", "regime"], columns="model", values="RMSE").reset_index()
    T25w["pct_gain_meteorology_(GRU_vs_GRU_SMonly)"] = 100 * (1 - T25w["GRU"] / T25w["GRU_SMonly"])
    T25w["pct_gain_meteorology_(ARX_vs_AR)"] = 100 * (1 - T25w["ARX"] / T25w["AR"])
    T25w["pct_gain_RAWSE_vs_AR"] = 100 * (1 - T25w["RAWSE"] / T25w["AR"])
    save_table(T25w, "T25", "value_of_meteorological_inputs_by_regime",
               "Soil-moisture-only vs full models during wetting, dry-down, stable and drought-"
               "transition days (district mean RMSE)", "R4-2, R1m8, R3-3, R1-3")

    rows = []
    for (d, H) in P:
        inf = C.info(d, H).get("perm_importance", {})
        if inf:
            tot = sum(v for k, v in inf.items() if k != "base_mse_scaled")
            for k, v in inf.items():
                if k != "base_mse_scaled":
                    rows.append(dict(district=d, H=H, group=k, mse_increase=v,
                                     share_pct=100 * v / tot if tot > 0 else np.nan))
    PI = pd.DataFrame(rows)
    T26 = PI.groupby(["H", "group"])[["mse_increase", "share_pct"]].mean().reset_index()
    save_table(T26, "T26", "permutation_importance_by_predictor_group",
               "GRU permutation importance on test rows by predictor group. Because the network "
               "learns the CHANGE y(t+H)-y(t), persistence is already built in; this shows what "
               "drives departures from persistence.", "R1m8, R3-3, R4-2")

    if "GRU_withLandModelET" in P[(dists[0], H1)]:
        rows = []
        for d in dists:
            f = P[(d, H1)]
            rows.append(dict(district=d, RMSE_GRU_with_ET0=metrics(f.y_obs, f.GRU)["RMSE"],
                             RMSE_GRU_with_ET0_plus_landmodelET=metrics(f.y_obs, f.GRU_withLandModelET)["RMSE"]))
        LS = pd.DataFrame(rows)
        LS["pct_change_when_adding_landmodelET"] = 100 * (LS.iloc[:, 2] / LS.iloc[:, 1] - 1)
        save_table(LS, "T27", "sensitivity_land_model_ET_input",
                   "Effect of adding the land-model actual ET (circular input) at H1", "R1-2, R2-1, R4-3")

    rows = []
    for (d, H), f in P.items():
        sm = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)[config.TARGET]
        ac = annual_classes(sm, b[1]).set_index("year")["class"]
        for yr, g in f.groupby(f["target_date"].dt.year):
            for mod in ["Persistence", "AR", "ARX", "GRU", "Ens_Mean", "RAWSE"]:
                rows.append(dict(district=d, H=H, year=yr, year_class=ac.get(yr, "n/a"), model=mod,
                                 n=len(g), RMSE=float(np.sqrt(np.mean((g[mod] - g.y_obs) ** 2)))))
    YR = pd.DataFrame(rows)
    save_table(YR, "T28", "test_RMSE_by_year_and_year_class",
               "Performance in each test year, labelled drought / normal / wet year", "R4-6, R3-8")

    _figures(P, perf, T14, T17, T18, T22, W, curves, RW, T25w, T26, YR, dists, Hs, H1)
    log.info("[evaluate] done")


def _figures(P, perf, T14, T17, T18, T22, W, curves, RW, T25w, T26, YR, dists, Hs, H1):
    show = ["Persistence", "AR", "ARX", "XGBoost", "GRU_SMonly", "LSTM", "GRU", "TCN", "CNN",
            "CNN_LSTM", "Ens_Mean", "RAWSE", "RAWSE_Rolling"]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for m in show:
        g = T14[T14.model == m]
        if len(g):
            st = style(m); ax.plot(g.H, g.districtMean_RMSE, label=m, color=st["color"], ls=st["ls"],
                                   marker=st["marker"], lw=st["lw"])
    ax.set_xlabel("Lead time H (days)"); ax.set_ylabel("Test RMSE (district mean, -)")
    ax.set_xticks(Hs); ax.legend(ncol=2); ax.set_title("Forecast error versus lead time")
    save_fig(fig, "F09", "RMSE_vs_horizon_all_models", "Multi-horizon RMSE", "R1-1, R1-4, R4-6")

    for fid, col, ref in [("F10", "SS_vs_persistence", "persistence"), ("F11", "SS_vs_AR", "AR(p)")]:
        fig, ax = plt.subplots(figsize=(10, 6.5))
        for m in show:
            g = T17[T17.model == m]
            if len(g) and m not in ("Persistence",) and not (ref == "AR(p)" and m == "AR"):
                st = style(m); ax.plot(g.H, g[col], label=m, color=st["color"], ls=st["ls"],
                                       marker=st["marker"], lw=st["lw"])
        ax.axhline(0, color="k", lw=1); ax.set_xticks(Hs)
        ax.set_xlabel("Lead time H (days)"); ax.set_ylabel(f"MSE skill score vs {ref}")
        ax.legend(ncol=2); ax.set_title(f"Skill relative to {ref}")
        save_fig(fig, fid, f"skill_vs_{ref.split('(')[0]}_by_horizon", f"Skill vs {ref}",
                 "R1-3, R3-3, R4-2")

    fig, ax = plt.subplots(figsize=(11, 6.5))
    vs = [v for v in VARIANTS if v != "Ens_Mean"]
    width = 0.8 / len(vs)
    for i, v in enumerate(vs):
        g = T18[T18.variant == v]
        x = np.arange(len(g)) + i * width
        st = style(v)
        ax.bar(x, g.pct_RMSE_reduction_vs_Ens_Mean, width, color=st["color"], label=v,
               yerr=[g.pct_RMSE_reduction_vs_Ens_Mean - g.ci95_low, g.ci95_high - g.pct_RMSE_reduction_vs_Ens_Mean],
               capsize=3, edgecolor="k", hatch=["", "//", "..", "xx", "\\\\"][i % 5])
    ax.axhline(0, color="k"); ax.set_xticks(np.arange(len(Hs)) + 0.4 - width / 2)
    ax.set_xticklabels([f"H{h}" for h in Hs]); ax.set_ylabel("% RMSE reduction vs equal-weight mean")
    ax.legend(); ax.set_title("Ensemble ablation (95% block-bootstrap CI)")
    save_fig(fig, "F12", "ensemble_ablation_vs_equal_mean", "Ablation by horizon", "R1-1, R3-4, R4-1")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(T22.H, T22.mean_error_corr, "o-", color="#0072B2", lw=2, label="mean pairwise error correlation")
    ax.set_xlabel("Lead time H (days)"); ax.set_ylabel("Error correlation of base learners", color="#0072B2")
    ax2 = ax.twinx(); ax2.plot(T22.H, T22.mean_lambda, "s--", color="#D55E00", lw=2, label="mean lambda*")
    ax2.fill_between(T22.H, T22.min_lambda, T22.max_lambda, color="#D55E00", alpha=0.15)
    ax2.set_ylabel("lambda* (1 = pure stacking)", color="#D55E00"); ax2.set_ylim(-0.05, 1.05)
    ax.set_xticks(Hs); ax.set_title("Base-learner diversity and selected lambda by horizon")
    save_fig(fig, "F13", "error_correlation_and_lambda_vs_horizon", "Diversity vs lambda", "R1-1, R4-1")

    for H_ in Hs:
        w1 = W[W.H == H_].pivot(index="district", columns="model", values="w_RAWSE")[config.DEEP_MODELS]
        fig, ax = plt.subplots(figsize=(11, 6))
        bottom = np.zeros(len(w1))
        for i, m in enumerate(config.DEEP_MODELS):
            st = style(m)
            ax.bar(w1.index, w1[m], bottom=bottom, label=m, color=st["color"], edgecolor="k",
                   hatch=["", "//", "..", "xx", "\\\\"][i % 5]); bottom += w1[m].values
        ax.set_ylabel("Final RAWSE weight"); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        ax.set_title(f"RAWSE weights per district, H{H_} ")
        plt.setp(ax.get_xticklabels(), rotation=20)
        save_fig(fig, hfid("F14", H_, H1), f"RAWSE_weights_by_district_H{H_}", "Weights from T21", "R1m3, R3-4")

    wm = W.groupby(["H", "model"]).w_RAWSE.mean().unstack()[config.DEEP_MODELS]
    fig, ax = plt.subplots(figsize=(10, 6))
    for m in config.DEEP_MODELS:
        st = style(m); ax.plot(wm.index, wm[m], label=m, color=st["color"], ls=st["ls"], marker=st["marker"], lw=2)
    ax.set_xticks(Hs); ax.set_xlabel("Lead time H (days)"); ax.set_ylabel("Mean RAWSE weight")
    ax.legend(); ax.set_title("Mean final weights by horizon (Table T21)")
    save_fig(fig, "F15", "RAWSE_weights_by_horizon", "Weights vs horizon", "R1m3, R4-1")

    for H_ in Hs:
        fig, ax = plt.subplots(figsize=(10, 6))
        c1 = curves[curves.H == H_].groupby(["district", "lambda"]).oof_rmse.min().reset_index()
        from rawse.plotstyle import _EXTRA, _LS, _MK
        for i, d in enumerate(dists):
            g = c1[c1.district == d]
            ax.plot(g["lambda"], g.oof_rmse / g.oof_rmse.min(), label=d, color=_EXTRA[i % 7],
                    ls=_LS[i % 7], marker=_MK[i % 7], ms=5, lw=1.8)
        ax.set_xlabel("lambda (weight on stacking)"); ax.set_ylabel("OOF RMSE / minimum")
        ax.legend(ncol=2); ax.set_title(f"Blocked-OOF selection of lambda, H{H_} (best tau)")
        save_fig(fig, hfid("F16", H_, H1), f"lambda_OOF_curves_H{H_}", "lambda selection", "R3-4, R1m4")

    Hroll = 7 if 7 in Hs else Hs[-1]
    g = RW[(RW.district == dists[0]) & (RW.H == Hroll)]
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for m in config.DEEP_MODELS:
        st = style(m); ax.plot(g.issue_date, g[m], label=m, color=st["color"], ls=st["ls"], lw=1.6)
    ax.set_ylabel("Weight"); ax.legend(ncol=5); ax.set_title(f"RAWSE_Rolling weights over time ({dists[0]}, H{Hroll})")
    save_fig(fig, "F17", "rolling_weights_timeseries", "Temporal adaptivity of weights", "R3-4, R4-1")

    for H_ in Hs:
        letters = "abcdefghijklmnop"
        for i, d in enumerate(dists):
            f = P[(d, H_)]
            fig, axs = plt.subplots(2, 1, figsize=(15, 9), gridspec_kw={"height_ratios": [1.2, 1]})
            series = ["Observed", "RAWSE", "Ens_Mean", "GRU", "AR", "Persistence"]
            for ax, sel in [(axs[0], slice(None)), (axs[1], None)]:
                if sel is None:
                    yr = f.target_date.dt.year; ymax = sorted(set(yr))[len(set(yr)) // 2]
                    m = (f.target_date >= f"{ymax}-05-01") & (f.target_date <= f"{ymax}-12-31")
                    g = f[m]; ax.set_title(f"Zoom: May-Dec {ymax}")
                else:
                    g = f; ax.set_title(f"{d}: full test period {f.target_date.min().date()} to {f.target_date.max().date()}, H{H_}")
                for s in series:
                    st = style(s); col = "y_obs" if s == "Observed" else s
                    ax.plot(g.target_date, g[col], label=s, color=st["color"], ls=st["ls"], lw=st["lw"],
                            marker=st["marker"] if sel is None else None, markevery=10, ms=4)
                ax.set_ylabel("Root-zone wetness (-)")
            axs[0].legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.25))
            save_fig(fig, hfid(f"F18{letters[i]}", H_, H1), f"test_timeseries_{d}_H{H_}",
                     "Full test period + zoom, distinct colours/styles", "R1m6, R2m6")

    fig, axs = plt.subplots(1, len(Hs), figsize=(5.2 * len(Hs), 5.5), squeeze=False)
    for ax, H in zip(axs[0], Hs):
        y = np.concatenate([P[(d, H)].y_obs for d in dists]); p = np.concatenate([P[(d, H)].RAWSE for d in dists])
        ax.hexbin(y, p, gridsize=50, mincnt=1, cmap="viridis", bins="log")
        lim = [min(y.min(), p.min()), max(y.max(), p.max())]; ax.plot(lim, lim, "r--")
        ax.set_xlabel("Reference GWETROOT (-)"); ax.set_ylabel("RAWSE forecast (-)"); ax.set_title(f"H{H}")
    save_fig(fig, "F19", "observed_vs_forecast_density", "Scatter density, every horizon", "R2-2, R4m4")

    for H_ in Hs:
        fig, ax = plt.subplots(figsize=(12, 6.5))
        g = T25w[T25w.H == H_]
        x = np.arange(len(g)); wdt = 0.28
        ax.bar(x - wdt, g["pct_gain_meteorology_(GRU_vs_GRU_SMonly)"], wdt, label="GRU vs GRU soil-moisture-only", color="#0072B2", hatch="//", edgecolor="k")
        ax.bar(x, g["pct_gain_meteorology_(ARX_vs_AR)"], wdt, label="ARX vs AR", color="#E69F00", hatch="..", edgecolor="k")
        ax.bar(x + wdt, g["pct_gain_RAWSE_vs_AR"], wdt, label="RAWSE vs AR", color="#D55E00", edgecolor="k")
        ax.set_xticks(x); ax.set_xticklabels(g.regime, rotation=20, ha="right"); ax.axhline(0, color="k")
        ax.set_ylabel("% RMSE reduction"); ax.legend(); ax.set_title(f"Added value of meteorological inputs by regime, H{H_}")
        save_fig(fig, hfid("F20", H_, H1), f"meteorology_value_by_regime_H{H_}", "Persistence vs climate inputs", "R4-2, R1m8")

    fig, ax = plt.subplots(figsize=(10, 6))
    for gname in T26.group.unique():
        g = T26[T26.group == gname]; ax.plot(g.H, g.share_pct, marker="o", lw=2, label=gname)
    ax.set_xticks(Hs); ax.set_xlabel("Lead time H (days)"); ax.set_ylabel("Share of permutation importance (%)")
    ax.legend(); ax.set_title("What drives departures from persistence (GRU)")
    save_fig(fig, "F21", "permutation_importance_groups_vs_horizon", "Group importance", "R1m8, R3-3")

    for H_ in Hs:
        g = YR[(YR.H == H_)].groupby(["year", "year_class", "model"]).RMSE.mean().reset_index()
        fig, ax = plt.subplots(figsize=(12, 6))
        for m in ["Persistence", "AR", "ARX", "GRU", "Ens_Mean", "RAWSE"]:
            q = g[g.model == m]; st = style(m)
            ax.plot(q.year, q.RMSE, label=m, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"])
        cls = YR[YR.H == H_].drop_duplicates(["district", "year"]).groupby("year").year_class.agg(lambda s: s.mode().iloc[0])
        for yr, c in cls.items():
            if c != "Normal year":
                ax.axvspan(yr - 0.5, yr + 0.5, color="#E69F00" if c == "Drought year" else "#56B4E9", alpha=0.2)
        ax.set_xlabel("Test year (shaded: orange = drought year, blue = wet year, by majority of districts)")
        ax.set_ylabel("RMSE (district mean)"); ax.legend(ncol=3); ax.set_title(f"Test RMSE per year, H{H_}")
        save_fig(fig, hfid("F22", H_, H1), f"RMSE_by_test_year_H{H_}", "Contrasting years", "R4-6")
