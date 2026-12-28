"""Supplementary paired comparisons (Reviewer 4, M1 and M6):
  T52  ensemble variants vs equal mean by SEASON, 95 % moving-block-bootstrap CI
  T53  performance in drought / normal / wet YEARS (+ monsoon-only), with CIs
Reads outputs/predictions/ens_<district>_H<H>.csv (test rows) and T12."""
import os, numpy as np, pandas as pd
import config
from rawse.common import gate_decisions
from rawse.utils import get_logger, save_table
log = get_logger()

VARS = ['Ens_InvRMSE', 'Ens_StackOnly', 'Ens_RelOnly', 'RAWSE_NoGate', 'RAWSE', 'RAWSE_Rolling']
REFS = ['Persistence', 'AR', 'ARX', 'GRU', 'Ens_Mean']
SEAS = {12: 'Post-monsoon (OND)', 1: 'Winter (JF)', 2: 'Winter (JF)', 3: 'Pre-monsoon (MAM)', 4: 'Pre-monsoon (MAM)',
        5: 'Pre-monsoon (MAM)', 6: 'Monsoon (JJAS)', 7: 'Monsoon (JJAS)', 8: 'Monsoon (JJAS)', 9: 'Monsoon (JJAS)',
        10: 'Post-monsoon (OND)', 11: 'Post-monsoon (OND)'}


def run():
    rng = np.random.default_rng(config.SEED); B, L = config.N_BOOT, config.BLOCK_LEN
    yc = pd.read_csv(os.path.join(config.TAB_DIR, 'T12_annual_drought_normal_wet_years.csv')).set_index(['district', 'year'])['class']
    rows_s, rows_y = [], []
    gd = gate_decisions()
    for H in config.HORIZONS:
        gw = 'n/a' if H not in gd else ('learned' if gd[H] else 'equal (gate closed)')
        fr = []
        for fn in sorted(os.listdir(config.PRED_DIR)):
            if fn.startswith('ens_') and fn.endswith(f'_H{H}.csv'):
                f = pd.read_csv(os.path.join(config.PRED_DIR, fn), parse_dates=['target_date'])
                f = f[f.split == 'test'].copy(); f['district'] = fn[4:-len(f'_H{H}.csv')]; fr.append(f)
        if not fr:
            log.warning(f'no ensemble predictions for H{H}'); continue
        f = pd.concat(fr)
        models = [m for m in REFS + VARS if m in f.columns]
        f['season'] = f.target_date.dt.month.map(SEAS)
        f['yclass'] = [yc.get((d, y), 'NA') for d, y in zip(f.district, f.target_date.dt.year)]
        dates = np.sort(f.target_date.unique()); n = len(dates)
        f['pos'] = f.target_date.map({t: i for i, t in enumerate(dates)})
        k = int(np.ceil(n / L)); st = rng.integers(0, max(1, n - L + 1), size=(B, k))
        idx = np.minimum((st[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n], n - 1)

        def agg(mask):
            g = f[mask]; N = np.bincount(g.pos, minlength=n).astype(float)
            return N, {m: np.bincount(g.pos, weights=(g[m] - g.y_obs) ** 2, minlength=n) for m in models}

        def stat(S, ref, var):
            r = 100 * (1 - np.sqrt(S[var].sum() / S[ref].sum()))
            with np.errstate(invalid='ignore', divide='ignore'):
                bs = 100 * (1 - np.sqrt(S[var][idx].sum(1) / S[ref][idx].sum(1)))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return r, lo, hi

        for s in sorted(f.season.unique()):
            N, S = agg(f.season == s)
            for v in [v for v in VARS if v in models]:
                r, lo, hi = stat(S, 'Ens_Mean', v)
                rows_s.append(dict(H=H, season=s, variant=v, pct_RMSE_reduction_vs_Ens_Mean=r, ci95_low=lo, ci95_high=hi, n=int(N.sum()), RAWSE_weights=gw,
                                   note=('identical to equal mean (gate closed)' if (v == 'RAWSE' and gw.startswith('equal')) else '')))
        subsets = [(c, f.yclass == c) for c in ['Drought year', 'Normal year', 'Wet year']] + \
                  [(c + ' - monsoon (JJAS)', (f.yclass == c) & (f.season == 'Monsoon (JJAS)')) for c in ['Drought year', 'Wet year']]
        for label, mask in subsets:
            if mask.sum() == 0: continue
            N, S = agg(mask); rm = {m: np.sqrt(S[m].sum() / N.sum()) for m in models}
            rec = dict(H=H, subset=label, n=int(N.sum()), **{f'RMSE_{m}': rm[m] for m in models})
            rec['SS_RAWSE_vs_Persistence'] = 1 - (rm['RAWSE'] / rm['Persistence']) ** 2
            rec['SS_RAWSE_vs_AR'] = 1 - (rm['RAWSE'] / rm['AR']) ** 2
            for ref in ['Persistence', 'AR', 'Ens_Mean']:
                r, lo, hi = stat(S, ref, 'RAWSE')
                rec[f'pct_RAWSE_vs_{ref}'] = r; rec[f'ci95_low_{ref}'] = lo; rec[f'ci95_high_{ref}'] = hi
            if 'RAWSE_NoGate' in models:
                r, lo, hi = stat(S, 'Ens_Mean', 'RAWSE_NoGate')
                rec['pct_RAWSE_NoGate_vs_Ens_Mean'] = r; rec['ci95_low_NoGate'] = lo; rec['ci95_high_NoGate'] = hi
            rec['RAWSE_weights'] = gw
            rec['note'] = 'RAWSE identical to equal mean (gate closed)' if gw.startswith('equal') else ''
            rows_y.append(rec)
    save_table(pd.DataFrame(rows_s), 'T52', 'ensemble_ablation_by_season_bootstrapCI',
               'Paired % RMSE reduction of each weighting variant vs the equal-weight mean, by season, with 95 % moving-block-bootstrap CI. RAWSE = gated; where RAWSE_weights = equal (gate closed) RAWSE is the equal mean (0 by construction); RAWSE_NoGate = learned weights without the gate', 'R4-1')
    save_table(pd.DataFrame(rows_y), 'T53', 'performance_by_year_class_dry_wet',
               'Test RMSE, skill and RAWSE gains (95 % CI) in drought / normal / wet years and in their monsoon seasons. RAWSE = gated; see RAWSE_weights / note; RAWSE_NoGate columns = learned weights without the gate', 'R4-6')
    log.info('T52 (season, CI) and T53 (drought/normal/wet years) written')
    paper_latex()


# ------------------------------------------------------------------ paper-ready LaTeX (v13)
def _ci(r, lo, hi):
    return f"{r:+.2f} [{lo:.2f}, {hi:.2f}]"


def _gate_txt(w):
    return "learned" if str(w).startswith("learned") else ("equal" if str(w).startswith("equal") else "n/a")


def paper_latex():
    """Writes outputs/latex/T52_paper_season_ablation.tex and T53_paper_year_class.tex.
    The RAWSE columns show RAWSE with its LEARNED weights (before the gate) at every horizon,
    so no row prints a structural 0.00; the Gate column says which weights the operational
    (gated) RAWSE uses. Gate = equal -> the operational RAWSE equals the equal-weight mean."""
    out = os.path.join(config.OUT_DIR, "latex"); os.makedirs(out, exist_ok=True)
    t52 = os.path.join(config.TAB_DIR, "T52_ensemble_ablation_by_season_bootstrapCI.csv")
    t53 = os.path.join(config.TAB_DIR, "T53_performance_by_year_class_dry_wet.csv")
    thr = config.GATE_MIN_OOF_GAIN_PCT
    if os.path.exists(t52):
        S = pd.read_csv(t52)
        cols = [("Ens_StackOnly", "Stack only"), ("Ens_RelOnly", "Rel. only"),
                ("RAWSE_NoGate", "RAWSE$^{a}$"), ("RAWSE_Rolling", "RAWSE-Rolling")]
        L = [r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{Paired RMSE reduction (\%) of each weighting variant relative to the equal-weight mean, "
             r"by season and lead time, with 95\,\% moving-block-bootstrap confidence intervals (test period).}",
             r"\label{tab:ablation_season}",
             r"\begin{tabular}{rlllllc}", r"\toprule",
             r"$H$ & Season & " + " & ".join(c for _, c in cols) + r" & Gate$^{b}$ \\", r"\midrule"]
        Hs = sorted(S.H.unique())
        for i, H in enumerate(Hs):
            g = S[S.H == H]
            for se in sorted(g.season.unique()):
                q = g[g.season == se].set_index("variant")
                cells = [(_ci(*q.loc[v, ["pct_RMSE_reduction_vs_Ens_Mean", "ci95_low", "ci95_high"]])
                          if v in q.index else "--") for v, _ in cols]
                L.append(f"{H} & {se} & " + " & ".join(cells) + f" & {_gate_txt(q.RAWSE_weights.iloc[0])} \\\\")
            L.append(r"\midrule" if i < len(Hs) - 1 else r"\bottomrule")
        L += [r"\end{tabular}", r"\par\smallskip\footnotesize",
              r"$^{a}$RAWSE with its learned weights $\lambda^{*}\mathbf w^{\mathrm{stack}}+(1-\lambda^{*})\mathbf w^{\mathrm{rel}}$, before the validation gate. "
              rf"$^{{b}}$Validation gate (pooled out-of-fold gain $\ge {thr:g}\,\%$ on the validation block only): "
              r"``learned'' = the operational RAWSE uses these learned weights; ``equal'' = the operational RAWSE uses equal weights, i.e.\ it is the equal-weight mean at that lead time.",
              r"\end{table}"]
        open(os.path.join(out, "T52_paper_season_ablation.tex"), "w").write("\n".join(L) + "\n")
    if os.path.exists(t53):
        T = pd.read_csv(t53)
        T = T[~T.subset.str.contains("monsoon")]
        L = [r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{Test performance by annual year class (drought / normal / wet years defined from "
             r"training-period percentiles of annual mean soil wetness).}", r"\label{tab:year_class}",
             r"\begin{tabular}{rlrrrrrlc}", r"\toprule",
             r"$H$ & Year class & $n$ days & RMSE persist. & RMSE AR & RMSE RAWSE$^{a}$ & SS vs persist.$^{a}$ & "
             r"RAWSE$^{a}$ vs mean (\%) [95\,\% CI] & Gate$^{b}$ \\", r"\midrule"]
        Hs = sorted(T.H.unique())
        for i, H in enumerate(Hs):
            for r in T[T.H == H].itertuples():
                rm = getattr(r, "RMSE_RAWSE_NoGate"); ss = 1 - (rm / r.RMSE_Persistence) ** 2
                L.append(f"{H} & {r.subset} & {r.n} & {r.RMSE_Persistence:.4f} & {r.RMSE_AR:.4f} & {rm:.4f} & "
                         f"{ss:.2f} & {_ci(r.pct_RAWSE_NoGate_vs_Ens_Mean, r.ci95_low_NoGate, r.ci95_high_NoGate)} & "
                         f"{_gate_txt(r.RAWSE_weights)} \\\\")
            L.append(r"\midrule" if i < len(Hs) - 1 else r"\bottomrule")
        L += [r"\end{tabular}", r"\par\smallskip\footnotesize",
              r"$^{a}$RAWSE with its learned weights, before the validation gate. "
              rf"$^{{b}}$Validation gate (pooled out-of-fold gain $\ge {thr:g}\,\%$ on the validation block only): "
              r"``learned'' = the operational RAWSE uses these learned weights; ``equal'' = the operational RAWSE uses equal weights, i.e.\ it is the equal-weight mean at that lead time.",
              r"\end{table}"]
        open(os.path.join(out, "T53_paper_year_class.tex"), "w").write("\n".join(L) + "\n")
    log.info(f"[supp] paper LaTeX tables -> {out}")
