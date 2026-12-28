"""
Statistical tests that respect serial dependence (R3-7, R4 minor 3, R1-1).

* Diebold-Mariano: squared-error loss d_t = e1_t^2 - e2_t^2, Newey-West (Bartlett) HAC
  long-run variance with lag L = max(H-1, floor(4 (n/100)^(2/9))), Harvey-Leybourne-
  Newbold small-sample correction, Student-t(n-1) reference. Holm adjustment across all
  comparisons in a table.
* Moving-block bootstrap (block = 30 days) for every confidence interval.
* Seeds: the 3 seeds are NOT treated as independent samples. Per district we report
  mean +/- SD across seeds of the paired RMSE difference, and a linear mixed model with
  district as random intercept (seed runs nested in district).
"""
import numpy as np
import pandas as pd
from scipy import stats

import config


def dm_hln(e1, e2, h=1):
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n = len(d); dbar = d.mean()
    L = max(h - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    g = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(L + 1)]
    var = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    if var <= 0:
        return np.nan, np.nan, L
    dm = dbar / np.sqrt(var / n)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(hln), float(2 * stats.t.sf(abs(hln), df=n - 1)), L


def holm(p):
    p = np.asarray(p, float); m = np.sum(~np.isnan(p))
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.full(len(p), np.nan); run = 0.0
    for rank, i in enumerate(order):
        if np.isnan(p[i]):
            continue
        run = max(run, min(1.0, (m - rank) * p[i])); adj[i] = run
    return adj


def mbb_idx(n, rng, block=config.BLOCK_LEN):
    nb = int(np.ceil(n / block))
    s = rng.integers(0, n - block + 1, nb)
    return np.concatenate([np.arange(i, i + block) for i in s])[:n]


def mbb_rmse_diff(e_a, e_b, B=config.N_BOOT, seed=0):
    """% RMSE reduction of a vs b, with moving-block bootstrap 95 % CI."""
    e_a, e_b = np.asarray(e_a), np.asarray(e_b)
    f = lambda i: 100 * (1 - np.sqrt(np.mean(e_a[i] ** 2)) / np.sqrt(np.mean(e_b[i] ** 2)))
    rng = np.random.default_rng(seed); n = len(e_a)
    boot = [f(mbb_idx(n, rng)) for _ in range(B)]
    return f(np.arange(n)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def mbb_metric_ci(y, yhat, B=config.N_BOOT, seed=0):
    rng = np.random.default_rng(seed); n = len(y)
    r = [np.sqrt(np.mean((yhat[i] - y[i]) ** 2)) for i in (mbb_idx(n, rng) for _ in range(B))]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def mixed_model(df, value="diff", group="district"):
    import statsmodels.formula.api as smf
    try:
        res = smf.mixedlm(f"{value} ~ 1", df, groups=df[group]).fit(reml=True)
        ci = res.conf_int().loc["Intercept"]
        return dict(estimate=float(res.params["Intercept"]), ci_low=float(ci[0]),
                    ci_high=float(ci[1]), p_value=float(res.pvalues["Intercept"]),
                    district_var=float(res.cov_re.iloc[0, 0]), n_runs=len(df))
    except Exception as ex:  # singular fits with very small samples
        return dict(estimate=float(df[value].mean()), ci_low=np.nan, ci_high=np.nan,
                    p_value=np.nan, district_var=np.nan, n_runs=len(df), note=str(ex)[:80])


def friedman(rmse_matrix):
    """rmse_matrix: districts x models. Descriptive only (7 neighbouring districts)."""
    st, p = stats.friedmanchisquare(*[rmse_matrix[c].values for c in rmse_matrix.columns])
    k, n = rmse_matrix.shape[1], rmse_matrix.shape[0]
    W = st / (n * (k - 1))
    ranks = rmse_matrix.rank(axis=1).mean().sort_values()
    cd = 2.949 * np.sqrt(k * (k + 1) / (6 * n)) if k <= 20 else np.nan   # Nemenyi q_0.05 approx
    return st, p, W, ranks, cd
