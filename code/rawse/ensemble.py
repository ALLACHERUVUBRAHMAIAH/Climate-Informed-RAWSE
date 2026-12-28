"""
RAWSE and its ablation on IDENTICAL base predictions (R1-1, R3-4, R4-1, R2-2).

ONE formulation everywhere (Eq. 4 = Algorithm 2, R1 minor 4, R3-4):
    w_final = lambda * w_stack + (1 - lambda) * w_rel
    w_stack = argmin_w ||y - P w||^2  s.t. w >= 0, sum w = 1          (convex stacking)
    w_rel   = softmax(r / tau),  r_i = minmax( 1 / (RMSE_i + gamma * u_i) )
    (lambda, tau) chosen by blocked out-of-fold RMSE inside the VALIDATION block,
    w_stack refitted inside each fold (nested). Calibration and test are never seen.

Variants:
    Ens_Mean       equal weights
    Ens_InvRMSE    inverse validation RMSE
    Ens_StackOnly  lambda = 1
    Ens_RelOnly    lambda = 0
    RAWSE          gated: learned district-specific weights (lambda*stack + (1-lambda)*reliability)
                     if the horizon passes the VALIDATION gate (pooled out-of-fold gain over the
                     equal mean >= GATE_MIN_OOF_GAIN_PCT), otherwise equal weights.
    RAWSE_NoGate   the learned weights at every horizon (ablation: shows what the gate does)
    RAWSE_Rolling  same (lambda, tau) but w_stack / w_rel RE-ESTIMATED at every issue date
                   from the last ROLLING_WINDOW_DAYS verified forecasts -> temporally adaptive
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config

VARIANTS = ["Ens_Mean", "Ens_InvRMSE", "Ens_StackOnly", "Ens_RelOnly", "RAWSE_NoGate", "RAWSE",
            "RAWSE_Rolling"]
ABLATION_ONLY = ["RAWSE_NoGate"]          # shown in ablation tables, not in the model comparison


def simplex_ls(P, y):
    M = P.shape[1]
    w0 = np.full(M, 1 / M)
    s = float(((y - P @ w0) ** 2).mean()) or 1.0          # scale objective to O(1) for SLSQP
    r = minimize(lambda w: ((y - P @ w) ** 2).mean() / s, w0,
                 jac=lambda w: -2 * P.T @ (y - P @ w) / len(y) / s,
                 bounds=[(0, 1)] * M, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500},
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()


def rel_weights(P, y, u, tau, gamma=config.GAMMA_UNC):
    rmse = np.sqrt(((P - y[:, None]) ** 2).mean(0))
    r = 1.0 / (rmse + gamma * u)
    r = (r - r.min()) / (r.max() - r.min() + 1e-12)
    return softmax(r / tau)


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fit_rawse(Pv, yv, uv):
    """Returns dict with lambda*, tau*, weights, OOF curve."""
    n = len(yv)
    folds = np.array_split(np.arange(n), config.OOF_FOLDS)
    scores = {}; mean_sc = []
    M = Pv.shape[1]
    for k in range(1, len(folds)):                  # forward-chaining blocked folds
        fit_idx = np.concatenate(folds[:k]); ho = folds[k]
        mean_sc.append(_rmse(Pv[ho] @ np.full(M, 1 / M), yv[ho]))
        ws = simplex_ls(Pv[fit_idx], yv[fit_idx])
        for tau in config.TAU_GRID:
            wr = rel_weights(Pv[fit_idx], yv[fit_idx], uv, tau)
            for lam in config.LAMBDA_GRID:
                w = lam * ws + (1 - lam) * wr
                scores.setdefault((lam, tau), []).append(_rmse(Pv[ho] @ w, yv[ho]))
    curve = pd.DataFrame([{"lambda": l, "tau": t, "oof_rmse": float(np.mean(v))}
                          for (l, t), v in scores.items()])
    best = curve.loc[curve["oof_rmse"].idxmin()]
    lam, tau = float(best["lambda"]), float(best["tau"])
    ws = simplex_ls(Pv, yv); wr = rel_weights(Pv, yv, uv, tau)
    oof_gain = 100 * (1 - float(best["oof_rmse"]) / float(np.mean(mean_sc)))
    return dict(lam=lam, tau=tau, w_stack=ws, w_rel=wr, w=lam * ws + (1 - lam) * wr, curve=curve,
                oof_gain_pct=oof_gain)


def run_ensembles(pred, models=None, use_learned=True):
    """pred: per-(district,H) prediction frame. Adds ensemble columns; returns weights info.
    use_learned: decision of the horizon-level validation gate (config.GATE_MIN_OOF_GAIN_PCT)."""
    models = models or config.DEEP_MODELS
    v = (pred["split"] == "val").to_numpy()
    P = pred[models].to_numpy(); y = pred["y_obs"].to_numpy()
    U = pred[[f"{m}_unc" for m in models]].to_numpy()
    Pv, yv, uv = P[v], y[v], U[v].mean(0)
    rmse_v = np.sqrt(((Pv - yv[:, None]) ** 2).mean(0))
    W = {"Ens_Mean": np.full(len(models), 1 / len(models)),
         "Ens_InvRMSE": (1 / rmse_v) / (1 / rmse_v).sum()}
    fit = fit_rawse(Pv, yv, uv)
    W["Ens_StackOnly"] = fit["w_stack"]
    W["Ens_RelOnly"] = rel_weights(Pv, yv, uv, fit["tau"])
    W["RAWSE_NoGate"] = fit["w"]
    W["RAWSE"] = fit["w"] if use_learned else W["Ens_Mean"]
    for k, w in W.items():
        pred[k] = P @ w
    # ensemble predictive spread (MC-dropout mixture) -> uncalibrated Gaussian PI for comparison
    pbar = pred["RAWSE"].to_numpy()[:, None]
    pred["RAWSE_unc"] = np.sqrt(((U ** 2 + (P - pbar) ** 2) * W["RAWSE"]).sum(1))

    # ----- temporally adaptive variant: weights re-estimated at every issue date
    H = int(round((pred["target_date"] - pred["issue_date"]).dt.days.iloc[0]))
    tgt = pred["target_date"].to_numpy(); iss = pred["issue_date"].to_numpy()
    roll = pred["RAWSE"].to_numpy().copy()
    hist_w = []
    w_cur = W["RAWSE"]; last_refit = None
    start = np.argmax(pred["split"].to_numpy() != "val")       # adaptive from calibration on
    for j in range(start, len(pred)):
        verified = np.where(tgt[:j + 1] <= iss[j])[0]
        verified = verified[-config.ROLLING_WINDOW_DAYS:]
        if len(verified) >= 30 and (last_refit is None or j - last_refit >= 7):
            ws = simplex_ls(P[verified], y[verified])
            wr = rel_weights(P[verified], y[verified], U[verified].mean(0), fit["tau"])
            w_cur = fit["lam"] * ws + (1 - fit["lam"]) * wr
            last_refit = j
        roll[j] = P[j] @ w_cur
        hist_w.append([pd.Timestamp(iss[j])] + list(w_cur))
    pred["RAWSE_Rolling"] = roll
    hist = pd.DataFrame(hist_w, columns=["issue_date"] + models)

    wt = pd.DataFrame({"model": models, "val_RMSE": rmse_v, "val_mean_MC_unc": uv,
                       **{f"w_{k}": W[k] for k in W}})
    wt["w_stack"] = fit["w_stack"]; wt["w_rel"] = fit["w_rel"]
    wt["lambda_star"] = fit["lam"]; wt["tau_star"] = fit["tau"]
    corr = np.corrcoef((P[v] - yv[:, None]).T)
    mean_err_corr = float(corr[np.triu_indices(len(models), 1)].mean())
    return dict(weights=wt, curve=fit["curve"], hist=hist, err_corr=mean_err_corr,
                lam=fit["lam"], tau=fit["tau"], oof_gain_pct=fit["oof_gain_pct"])


def oof_gain_only(pred, models=None):
    """Validation-only pass used by the gate: pooled OOF gain of learned weights over the mean."""
    models = models or config.DEEP_MODELS
    v = (pred["split"] == "val").to_numpy()
    P = pred[models].to_numpy()[v]; y = pred["y_obs"].to_numpy()[v]
    U = pred[[f"{m}_unc" for m in models]].to_numpy()[v]
    return fit_rawse(P, y, U.mean(0))["oof_gain_pct"]
