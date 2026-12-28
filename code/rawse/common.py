"""Shared loaders: every analysis step reads the same prediction files."""
import json
import os

import numpy as np
import pandas as pd

import config
from rawse import data as D
from rawse.ensemble import VARIANTS, oof_gain_only, run_ensembles
from rawse.utils import get_logger, load_preds

log = get_logger()

REF_MODELS = ["Persistence", "Climatology", "AR", "ARX", "RandomForest", "XGBoost"]
MAIN_MODELS = (["Persistence", "Climatology", "AR", "ARX", "RandomForest", "XGBoost", "GRU_SMonly"]
               + config.DEEP_MODELS + VARIANTS)
ENS_FILE = os.path.join(config.PRED_DIR, "ens_{d}_H{H}.csv")


def ens_path(d, H):
    return ENS_FILE.format(d=d, H=H)


def gate_decisions():
    """cache/gate.csv -> {H: True (learned weights) / False (equal weights)}; empty if not run."""
    p = os.path.join(config.CACHE_DIR, "gate.csv")
    if not os.path.exists(p):
        return {}
    g = pd.read_csv(p)
    return {int(r.H): r.RAWSE_uses == "learned weights" for r in g.itertuples()}


def build_ensembles():
    """Runs the ensemble layer for every district x horizon; stores weights artefacts.
    Validation gate: per horizon, the learned weights are used only if their pooled out-of-fold
    gain over the equal mean (validation block only) is >= GATE_MIN_OOF_GAIN_PCT.
    Every ens_*.csv is rebuilt from the pred_*.csv files on each run."""
    raw = D.load_raw()
    W, C, R, HIST, G = [], [], [], [], []
    for H in config.HORIZONS:
        # ---- validation gate (uses validation rows only)
        gains = {}
        for d in D.districts(raw):
            p = load_preds(d, H)
            if p is not None:
                gains[d] = oof_gain_only(p)
        pooled = float(np.mean(list(gains.values()))) if gains else 0.0
        use = pooled >= config.GATE_MIN_OOF_GAIN_PCT
        G.append(dict(H=H, pooled_oof_gain_pct=pooled, threshold_pct=config.GATE_MIN_OOF_GAIN_PCT,
                      RAWSE_uses="learned weights" if use else "equal weights (gate closed)",
                      **{f"oof_gain_{d}": g for d, g in gains.items()}))
        log.info(f"[gate] H{H}: pooled OOF gain {pooled:.2f}% (threshold {config.GATE_MIN_OOF_GAIN_PCT}%) "
                 f"-> RAWSE uses {'learned' if use else 'equal'} weights")
        for d in D.districts(raw):
            p = load_preds(d, H)
            if p is None:
                log.warning(f"[ensemble] missing predictions {d} H{H}"); continue
            res = run_ensembles(p, use_learned=use)
            p.to_csv(ens_path(d, H), index=False, float_format="%.7g")
            w = res["weights"]; w.insert(0, "H", H); w.insert(0, "district", d); W.append(w)
            c = res["curve"]; c.insert(0, "H", H); c.insert(0, "district", d); C.append(c)
            R.append(dict(district=d, H=H, mean_pairwise_val_error_corr=res["err_corr"],
                          lambda_star=res["lam"], tau_star=res["tau"]))
            h = res["hist"]; h.insert(0, "H", H); h.insert(0, "district", d); HIST.append(h)
            log.info(f"[ensemble] {d} H{H}: lambda*={res['lam']:.2f} tau*={res['tau']} "
                     f"OOF gain {res['oof_gain_pct']:+.2f}%")
    pd.DataFrame(G).to_csv(os.path.join(config.CACHE_DIR, "gate.csv"), index=False)
    old = os.path.join(config.CACHE_DIR, "oof_gain.csv")          # v11 file, superseded
    if os.path.exists(old):
        os.remove(old)
    pd.concat(W).to_csv(os.path.join(config.CACHE_DIR, "weights.csv"), index=False)
    pd.concat(C).to_csv(os.path.join(config.CACHE_DIR, "oof_curves.csv"), index=False)
    pd.DataFrame(R).to_csv(os.path.join(config.CACHE_DIR, "ens_summary.csv"), index=False)
    pd.concat(HIST).to_csv(os.path.join(config.CACHE_DIR, "rolling_weights.csv"), index=False)


def load_all(split="test"):
    """dict[(district, H)] -> DataFrame of that split (with ensemble columns)."""
    raw = D.load_raw(); out = {}
    for H in config.HORIZONS:
        for d in D.districts(raw):
            p = ens_path(d, H)
            if os.path.exists(p):
                f = pd.read_csv(p, parse_dates=["issue_date", "target_date"])
                out[(d, H)] = f if split is None else f[f["split"] == split].reset_index(drop=True)
    return out


def info(d, H):
    with open(os.path.join(config.CACHE_DIR, f"info_{d}_H{H}.json")) as f:
        return json.load(f)


def available(models, frame):
    return [m for m in models if m in frame.columns]


def error_matrix(P, H, model, districts):
    """(n_dates x districts) error matrix aligned on target date (for pooled block bootstrap)."""
    cols = []
    for d in districts:
        f = P[(d, H)].set_index("target_date")
        cols.append((f[model] - f["y_obs"]).rename(d))
    return pd.concat(cols, axis=1).dropna()


def pooled_mbb(EA, EB, B=config.N_BOOT, seed=0, block=config.BLOCK_LEN):
    """% RMSE reduction of A vs B pooled over districts; dates resampled in blocks jointly
    for all districts (keeps cross-district and serial dependence)."""
    A, Bm = EA.to_numpy(), EB.to_numpy()
    f = lambda i: 100 * (1 - np.sqrt(np.mean(A[i] ** 2)) / np.sqrt(np.mean(Bm[i] ** 2)))
    rng = np.random.default_rng(seed); n = len(A); nb = int(np.ceil(n / block))
    boots = []
    for _ in range(B):
        s = rng.integers(0, n - block + 1, nb)
        boots.append(f(np.concatenate([np.arange(i, i + block) for i in s])[:n]))
    return f(np.arange(n)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
