"""
Generates every forecast used anywhere in the paper and stores it in ONE file per
district and horizon: outputs/predictions/pred_<district>_H<H>.csv
All tables and figures are computed from these files only (R1 minor 1-3, R3 minor 1,
R4 minor 2: one source for every number).
"""
import json
import os
import time

import numpy as np
import pandas as pd

import config
from rawse import data as D
from rawse import hpo as HPO
from rawse import models_deep as MD
from rawse.models_ref import reference_forecasts
from rawse.utils import get_logger, pred_path

log = get_logger()


def _seq_block(feat, channels, H, b):
    sc = D.TrainScaler(feat, channels, b[1])
    Fs = sc.transform(feat)
    X, y, y0, issue, tgt = D.make_sequences(Fs, feat["sm"].to_numpy(), feat.index.to_numpy(), H)
    return sc, X, y, y0, pd.DatetimeIndex(issue), pd.DatetimeIndex(tgt)


def _target_transform(y, y0, lab):
    tr = lab == "train"
    raw = (y - y0) if config.TARGET_MODE == "delta" else y
    mu, sd = raw[tr].mean(), raw[tr].std()
    z = ((raw - mu) / sd).astype(np.float32)
    inv = (lambda s: s * sd + mu + y0) if config.TARGET_MODE == "delta" else (lambda s: s * sd + mu)
    return z, inv, sd


def _extra_path(district, H):
    return os.path.join(config.CACHE_DIR, f"extra_{district}_H{H}.json")


def _merge_json(path, upd):
    cur = {}
    if os.path.exists(path):
        with open(path) as f:
            cur = json.load(f)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(cur.get(k), dict):
            cur[k].update(v)
        else:
            cur[k] = v
    with open(path, "w") as f:
        json.dump(cur, f, indent=1)


def _missing_extras(cols):
    from rawse.models_ml import _available
    ml = [m for m in config.EXTRA_ML_MODELS if m not in cols and _available(m)]
    dp = [m for m in config.EXTRA_DEEP_MODELS if m not in cols]
    return ml, dp


def add_extra_models(feat, district, H, b, out, ml_names, deep_names, seq=None):
    """Trains the additional comparison models and adds their columns to `out`
    (rows = non-train issue dates, same order as the prediction file)."""
    from rawse.models_ml import extra_ml_forecasts, ref_tree_importance
    ex = {"fit_seconds": {}, "history": {}, "n_params": {}}
    if ml_names:
        ref, times, imp = extra_ml_forecasts(feat, H, b, ml_names)
        ref = ref.reindex(pd.DatetimeIndex(out["issue_date"]))
        for c in ref.columns:
            out[c] = ref[c].values
        ex["fit_seconds"].update(times)
        fp = os.path.join(config.CACHE_DIR, f"featimp_{district}_H{H}.csv")
        old = pd.read_csv(fp, index_col=0) if os.path.exists(fp) else pd.DataFrame()
        if not {"RandomForest", "XGBoost"} <= set(old.columns):
            try:
                imp = pd.concat([imp, ref_tree_importance(feat, H, b)], axis=1)
            except Exception as e:
                log.warning(f"[forecast] tree importance {district} H{H}: {e}")
        imp = pd.concat([old.drop(columns=[c for c in imp.columns if c in old.columns]), imp], axis=1)
        imp.to_csv(fp)
        log.info(f"[forecast] {district} H{H} extra ML: {', '.join(ref.columns)}")
    if deep_names:
        if seq is None:
            sc, X, y, y0, issue, tgt = _seq_block(feat, D.SEQ_CHANNELS, H, b)
            lab = D.split_label(tgt, b)
            z, inv, zsd = _target_transform(y, y0, lab)
            seq = (X, z, inv, zsd, lab, issue)
        X, z, inv, zsd, lab, issue = seq
        tr, va, keep = lab == "train", lab == "val", lab != "train"
        pos = pd.Series(np.arange(keep.sum()), index=pd.DatetimeIndex(issue[keep]))
        rows = pos.reindex(pd.DatetimeIndex(out["issue_date"])).to_numpy()
        for name in deep_names:
            det, mc_sd, ep, model = MD.train_predict(name, X, z, tr, va, config.SEED)
            out[name] = inv(det)[keep][rows]
            out[f"{name}_unc"] = (mc_sd * zsd)[keep][rows]
            ex["fit_seconds"][name] = model.fit_seconds
            ex["history"][name] = model.history
            ex["n_params"][name] = MD.n_params(name, X.shape[2])
            log.info(f"[forecast] {district} H{H} {name}: done ({ep} ep)")
    _merge_json(_extra_path(district, H), ex)
    return out


def _tuned(district, H):
    p = os.path.join(config.CACHE_DIR, f"info_{district}_H{H}.json")
    if not os.path.exists(p):
        return False
    with open(p) as f:
        return bool(json.load(f).get("bayes_opt"))


def run_district_horizon(raw, district, H, b, force=False):
    path = pred_path(district, H)
    if os.path.exists(path) and not force and config.USE_BAYESIAN_OPT and not _tuned(district, H):
        log.info(f"[forecast] {district} H{H}: cached forecasts were made WITHOUT Bayesian optimisation "
                 f"-> re-training with tuned hyper-parameters")
        force = True
    if os.path.exists(path) and not force:
        cached = pd.read_csv(path, parse_dates=["issue_date", "target_date"])
        ml, dp = _missing_extras(cached.columns)
        if not ml and not dp:
            log.info(f"[forecast] {district} H{H}: cached"); return
        log.info(f"[forecast] {district} H{H}: cached base forecasts; adding {ml + dp}")
        sub = raw[raw[config.DIST_COL] == district].set_index(config.DATE_COL)
        feat = D.build_features(sub, district)
        cached = add_extra_models(feat, district, H, b, cached, ml, dp)
        cached.to_csv(path, index=False, float_format="%.7g")
        return
    t0 = time.time()
    sub = raw[raw[config.DIST_COL] == district].set_index(config.DATE_COL)
    feat = D.build_features(sub, district)
    ex = {"fit_seconds": {}, "history": {}, "n_params": {}}

    # ---------------- sequences (deep models)
    sc, X, y, y0, issue, tgt = _seq_block(feat, D.SEQ_CHANNELS, H, b)
    lab = D.split_label(tgt, b)
    tr, va = lab == "train", lab == "val"
    keep = lab != "train"
    z, inv, zsd = _target_transform(y, y0, lab)
    out = pd.DataFrame({"issue_date": issue[keep], "target_date": tgt[keep],
                        "split": lab[keep], "y_obs": y[keep], "y_issue": y0[keep]})
    info = {"district": district, "H": H, "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "n_cal": int((lab == "cal").sum()), "n_test": int((lab == "test").sum()),
            "first_train_target": str(tgt[tr].min().date()),
            "epochs": {}, "perm_importance": {}}
    sc.table().to_csv(os.path.join(config.CACHE_DIR, f"scaler_{district}_H{H}.csv"))

    groups = {"Antecedent soil moisture": [0],
              "Meteorology (rain, T, RH, Ps, Rs, wind, ET0, API)": list(range(1, 9)),
              "Calendar (day-of-year)": [9, 10]}
    seeds = config.SEEDS if H in config.SEED_HORIZONS else [config.SEED]
    seed_cols = {}
    info["bayes_opt"] = bool(config.USE_BAYESIAN_OPT)
    info["hyperparameters"] = {}
    tuned = {}
    for name in config.DEEP_MODELS:
        hp = HPO.get_hp(name, X, z, tr, va, district, H)          # Bayesian optimisation (Sec. 5.2)
        tuned[name] = hp
        info["hyperparameters"][name] = MD.hparams(hp)
        for s in seeds:
            det, mc_sd, ep, model = MD.train_predict(name, X, z, tr, va, s, hp=hp)
            pred = inv(det)
            if s == config.SEED:
                out[name] = pred[keep]
                out[f"{name}_unc"] = (mc_sd * zsd)[keep]
                info["epochs"][name] = ep
                ex["fit_seconds"][name] = model.fit_seconds
                ex["history"][name] = model.history
                ex["n_params"][name] = MD.n_params(name, X.shape[2], hp)
                MD.save_model(model, name, district, H)          # reused by the SHAP step
                if name == "GRU":
                    te = lab == "test"
                    base, imp = MD.permutation_group_importance(model, X, z, te, groups)
                    info["perm_importance"] = {"base_mse_scaled": base, **imp}
            seed_cols[f"{name}__seed{s}"] = pred[keep]
        log.info(f"[forecast] {district} H{H} {name}: done ({ep} ep)")

    # ---------------- soil-moisture-only GRU (R4-2): same architecture, no meteorology
    sc2, X2, y2, y02, issue2, tgt2 = _seq_block(feat, D.SM_ONLY_CHANNELS, H, b)
    assert (issue2 == issue).all()
    # same architecture (and tuned hyper-parameters) as the GRU base learner
    det, _, _, _ = MD.train_predict("GRU_SMonly", X2, z, tr, va, config.SEED, hp=tuned.get("GRU"))
    out[config.SM_ONLY_MODEL] = inv(det)[keep]

    # ---------------- sensitivity: GRU WITH land-model actual ET as extra input (R4-2, R2-1)
    if H == min(config.HORIZONS) and "et_landmodel" in feat:
        sc3, X3, *_ = _seq_block(feat, D.SEQ_CHANNELS + ["et_landmodel"], H, b)
        det, _, _, _ = MD.train_predict("GRU", X3, z, tr, va, config.SEED, hp=tuned.get("GRU"))
        out["GRU_withLandModelET"] = inv(det)[keep]

    # ---------------- reference models
    ref, p = reference_forecasts(feat, H, b)
    ref = ref.reindex(out["issue_date"].values)
    for c in ref.columns:
        out[c] = ref[c].values
    info["AR_order"] = int(p)
    _merge_json(_extra_path(district, H), ex)

    # ---------------- additional comparison models (never RAWSE base learners)
    ml, dp = _missing_extras(out.columns)
    if ml or dp:
        out = add_extra_models(feat, district, H, b, out, ml, dp, seq=(X, z, inv, zsd, lab, issue))

    out.to_csv(path, index=False, float_format="%.7g")
    if len(seeds) > 1:
        sd = pd.DataFrame(seed_cols)
        sd.insert(0, "split", out["split"].values); sd.insert(0, "target_date", out["target_date"].values)
        sd.insert(2, "y_obs", out["y_obs"].values)
        sd.to_csv(os.path.join(config.PRED_DIR, f"seeds_{district}_H{H}.csv"), index=False, float_format="%.7g")
    with open(os.path.join(config.CACHE_DIR, f"info_{district}_H{H}.json"), "w") as f:
        json.dump(info, f, indent=1)
    log.info(f"[forecast] {district} H{H}: saved ({time.time() - t0:.0f}s)")
