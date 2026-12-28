"""
STEP 12 - SHAP explainability (NEW).

  Tree ML models (XGBoost, RandomForest, ExtraTrees): exact TreeSHAP on test rows.
  Deep base learners (LSTM, GRU, TCN, CNN, CNN-LSTM): expected-gradient SHAP
      (shap.GradientExplainer) on the 30-day x 11-channel input window, background = training rows.
  RAWSE (proposed model): RAWSE is a weighted sum of the five base learners, and SHAP values are
      additive over a weighted sum, so SHAP(RAWSE) = sum_k w_k * SHAP(base_k) with the RAWSE weights
      of that district and horizon (cache/weights.csv). The persistence term of the delta target
      (y(t+H) = y(t) + delta) is attributed to soil moisture on the issue day.

  SHAP values are in target units (root-zone wetness). Inputs are as the models saw them.

  Deep models are loaded from cache/models/ when step 2 saved them. Forecasts reused from an
  earlier version have no saved models, so the base learners are RE-FITTED here with the same
  data, settings and seed (on a GPU this is minutes; set SHAP_DEEP=GRU to explain only the GRU,
  or SHAP_DEEP=0 to skip deep SHAP).

  Tables: T67 tree-model SHAP importance, T68 deep-model and RAWSE SHAP importance by input,
          T69 RAWSE SHAP by input and lag
  Figures: F56 tree SHAP beeswarm, F57 tree SHAP bar, F58 deep-model SHAP by input (per horizon);
           RAWSE_proposed_model/R13 beeswarm, R14 input x lag heat-map, R15 importance vs horizon,
           R16 district x horizon importance grid
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config
from rawse.utils import get_logger, save_table

log = get_logger()
N_EXPLAIN = int(os.environ.get("SHAP_N", 400))       # test rows explained per district x horizon
N_BACK = int(os.environ.get("SHAP_BACKGROUND", 200))  # background rows (training block)
CH_NAMES = {"sm": "Soil moisture", "rain": "Rainfall", "tmean": "Air temperature", "rh": "Relative humidity",
            "ps": "Surface pressure", "rs": "Solar radiation", "wind": "Wind speed", "et0": "FAO-56 ET0",
            "api": "Antecedent precip. index", "doy_sin": "Day-of-year (sin)", "doy_cos": "Day-of-year (cos)"}
TREE_MODELS = ["XGBoost", "RandomForest", "ExtraTrees"]


def _shap_dir():
    d = os.path.join(config.CACHE_DIR, "shap"); os.makedirs(d, exist_ok=True)
    return d


def _deep_list():
    v = os.environ.get("SHAP_DEEP", "all")
    if v == "0":
        return []
    if v == "all":
        return list(config.DEEP_MODELS)
    return [m for m in v.split(",") if m in config.DEEP_MODELS]


def _task(args):
    d, H = args
    import shap
    import torch
    torch.set_num_threads(int(os.environ.get("ML_THREADS", 1)))
    from rawse import data as D
    from rawse import models_deep as MD
    from rawse.forecast import _seq_block, _target_transform
    from rawse.models_ml import ml_design

    raw = D.load_raw(); b = D.split_boundaries(raw[config.DATE_COL])
    sub = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)
    feat = D.build_features(sub, d)
    out = {}
    rng = np.random.default_rng(config.SEED)

    # ---------------- tree models
    Xt, yt, tgt = ml_design(feat, H)
    lab_t = D.split_label(tgt, b)
    tr = np.where(lab_t == "train")[0]; te = np.where(lab_t == "test")[0]
    te_s = te[np.linspace(0, len(te) - 1, min(N_EXPLAIN, len(te))).astype(int)]
    for name in TREE_MODELS:
        try:
            if name == "XGBoost" and "XGBoost" in config.ML_MODELS:
                from xgboost import XGBRegressor
                cut = int(len(tr) * 0.85)
                m = XGBRegressor(n_estimators=600, max_depth=4, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, n_jobs=config.ML_THREADS, random_state=config.SEED, early_stopping_rounds=40)
                m.fit(Xt.iloc[tr[:cut]], yt.iloc[tr[:cut]], eval_set=[(Xt.iloc[tr[cut:]], yt.iloc[tr[cut:]])], verbose=False)
            elif name == "ExtraTrees" and "ExtraTrees" in config.EXTRA_ML_MODELS:
                from rawse.models_ml import build
                m = build("ExtraTrees").fit(Xt.iloc[tr], yt.iloc[tr])
            elif name == "RandomForest" and "RandomForest" in config.ML_MODELS:
                from sklearn.ensemble import RandomForestRegressor
                m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, n_jobs=config.ML_THREADS,
                                          random_state=config.SEED).fit(Xt.iloc[tr], yt.iloc[tr])
            else:
                continue
            sv = shap.TreeExplainer(m).shap_values(Xt.iloc[te_s], check_additivity=False)
            out[f"tree_{name}"] = dict(shap=np.asarray(sv, np.float32), X=Xt.iloc[te_s].to_numpy(np.float32),
                                       cols=np.array(Xt.columns))
        except Exception as e:
            get_logger().warning(f"[shap] {name} {d} H{H}: {e}")

    # ---------------- deep models + RAWSE
    names = _deep_list()
    if names:
        sc, X, y, y0, issue, tgt = _seq_block(feat, D.SEQ_CHANNELS, H, b)
        lab = D.split_label(tgt, b)
        z, inv, zsd = _target_transform(y, y0, lab)
        trm, va = lab == "train", lab == "val"
        tr_i = np.where(trm)[0]; te_i = np.where(lab == "test")[0]
        bg = tr_i[rng.choice(len(tr_i), min(N_BACK, len(tr_i)), replace=False)]
        ex = te_i[np.linspace(0, len(te_i) - 1, min(N_EXPLAIN, len(te_i))).astype(int)]

        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__(); self.m = m

            def forward(self, x):
                return self.m(x).unsqueeze(-1)

        per = {}
        for name in names:
            m = MD.load_model(name, X.shape[2], d, H)
            if m is None:
                from rawse.hpo import load_best          # tuned hyper-parameters, if any
                hp = load_best(name, d, H) if config.USE_BAYESIAN_OPT else None
                _, _, _, m = MD.train_predict(name, X, z, trm, va, config.SEED, hp=hp)
                MD.save_model(m, name, d, H)
            m.eval()
            with torch.backends.cudnn.flags(enabled=False):
                e = shap.GradientExplainer(Wrap(m), torch.tensor(X[bg], device=MD.DEVICE))
                sv = e.shap_values(torch.tensor(X[ex], device=MD.DEVICE), nsamples=200, rseed=config.SEED)
            sv = np.asarray(sv if not isinstance(sv, list) else sv[0], np.float32)
            sv = sv.reshape(len(ex), X.shape[1], X.shape[2]) * zsd      # -> target units
            if config.TARGET_MODE == "delta":                          # persistence term y(t)
                sv[:, -1, 0] += (y0[ex] - y0[bg].mean()).astype(np.float32)
            per[name] = sv
        W = pd.read_csv(os.path.join(config.CACHE_DIR, "weights.csv"))
        w = W[(W.district == d) & (W.H == H)].set_index("model")["w_RAWSE"]
        if set(config.DEEP_MODELS) <= set(per):
            per["RAWSE"] = sum(w[k] * per[k] for k in config.DEEP_MODELS)
        for k, sv in per.items():
            out[f"deep_{k}"] = dict(shap=sv, X=X[ex][:, -1, :], cols=np.array(D.SEQ_CHANNELS))
    path = os.path.join(_shap_dir(), f"shap_{d}_H{H}.npz")
    np.savez_compressed(path, **{f"{k}__{f}": v[f] for k, v in out.items() for f in ("shap", "X", "cols")})
    return d, H, path


def _load(path):
    z = np.load(path, allow_pickle=True); out = {}
    for key in z.files:
        k, f = key.split("__"); out.setdefault(k, {})[f] = z[key]
    return out


def run():
    from rawse import data as D
    raw = D.load_raw(); dists = D.districts(raw); Hs = config.HORIZONS
    tasks = [(d, H) for H in Hs for d in dists]
    workers = int(os.environ.get("SHAP_WORKERS", min(4, os.cpu_count() or 2)))
    from rawse.runner import limit_threads
    limit_threads(workers)
    log.info(f"[shap] {len(tasks)} district x horizon tasks on {workers} worker(s); deep = {_deep_list()}")
    res = {}
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            for d, H, p in ex.map(_task, tasks):
                res[(d, H)] = _load(p); log.info(f"[shap] {d} H{H} done")
    else:
        for t in tasks:
            d, H, p = _task(t); res[(d, H)] = _load(p)
    _tables_and_figures(res, dists, Hs)
    log.info("[shap] done")


def _tables_and_figures(res, dists, Hs):
    import shap
    from rawse.plotstyle import plt, style
    from rawse.step_diagnostics import SUB, _register_many, _save
    reg = []

    # ---------------- tables
    rows = []
    for (d, H), o in res.items():
        for k, v in o.items():
            if k.startswith("tree_"):
                imp = np.abs(v["shap"]).mean(0)
                for c, val in zip(v["cols"], imp):
                    rows.append(dict(district=d, H=H, model=k[5:], feature=c, mean_abs_SHAP=val))
    T67 = pd.DataFrame(rows)
    if len(T67):
        T67 = T67.groupby(["H", "model", "feature"]).mean_abs_SHAP.mean().reset_index()
        T67["share_pct"] = 100 * T67.mean_abs_SHAP / T67.groupby(["H", "model"]).mean_abs_SHAP.transform("sum")
        save_table(T67, "T67", "SHAP_tree_models_feature_importance",
                   "Mean |SHAP| (TreeSHAP, test rows, target units) per input feature, mean over districts",
                   "R1m8, R3-3, new ML comparison")
    rows, lagrows = [], []
    for (d, H), o in res.items():
        for k, v in o.items():
            if k.startswith("deep_"):
                sv = v["shap"]                                     # (n, W, C)
                ch = np.abs(sv.sum(1)).mean(0)                     # per input channel
                for c, val in zip(v["cols"], ch):
                    rows.append(dict(district=d, H=H, model=k[5:], input=CH_NAMES.get(c, c), mean_abs_SHAP=val))
                if k == "deep_RAWSE":
                    L = np.abs(sv).mean(0)                         # (W, C)
                    W_ = L.shape[0]
                    for li in range(W_):
                        for ci, c in enumerate(v["cols"]):
                            lagrows.append(dict(district=d, H=H, lag_days=W_ - 1 - li,
                                                input=CH_NAMES.get(c, c), mean_abs_SHAP=L[li, ci]))
    T68 = pd.DataFrame(rows)
    if len(T68):
        save_table(T68, "T68", "SHAP_deep_models_and_RAWSE_by_input",
                   "Mean |SHAP| per input variable (summed over the 30-day window) for each deep base "
                   "learner and for RAWSE (weighted sum of base-learner SHAP), every district and horizon",
                   "R1m8, R3-3, R4-2, new ML comparison")
    T69 = pd.DataFrame(lagrows)
    if len(T69):
        save_table(T69.groupby(["H", "input", "lag_days"]).mean_abs_SHAP.mean().reset_index(), "T69",
                   "SHAP_RAWSE_by_input_and_lag",
                   "RAWSE mean |SHAP| by input variable and lag (0 = issue day), mean over districts",
                   "R1m8, R4-2")

    # ---------------- tree figures
    for H in Hs:
        for name in TREE_MODELS:
            parts = [res[(d, H)].get(f"tree_{name}") for d in dists]
            parts = [p for p in parts if p is not None]
            if not parts:
                continue
            S = np.concatenate([p["shap"] for p in parts]); Xv = np.concatenate([p["X"] for p in parts])
            cols = list(parts[0]["cols"])
            shap.summary_plot(S, Xv, feature_names=cols, max_display=20, show=False, plot_size=(10, 8))
            fig = plt.gcf(); fig.suptitle(f"SHAP beeswarm, {name}, H{H} (all districts)", y=1.0)
            reg.append(_save(fig, f"F56_H{H}_{name}", "F56_SHAP_tree_models", "SHAP_beeswarm",
                             f"TreeSHAP beeswarm for {name}, H{H}"))
            shap.summary_plot(S, Xv, feature_names=cols, max_display=20, plot_type="bar", show=False,
                              plot_size=(10, 8))
            fig = plt.gcf(); fig.suptitle(f"Mean |SHAP|, {name}, H{H} (all districts)", y=1.0)
            reg.append(_save(fig, f"F57_H{H}_{name}", "F56_SHAP_tree_models", "SHAP_bar",
                             f"Mean |SHAP| bar chart for {name}, H{H}"))

    if len(T68):
        A = T68.groupby(["H", "model", "input"]).mean_abs_SHAP.mean().reset_index()
        mods = [m for m in list(config.DEEP_MODELS) + ["RAWSE"] if m in A.model.unique()]
        for H in Hs:
            g = A[A.H == H]
            fig, axs = plt.subplots(1, len(mods), figsize=(4.0 * len(mods), 5.5), sharey=True, squeeze=False)
            order = g[g.model == mods[-1]].sort_values("mean_abs_SHAP").input.tolist()
            for ax, m in zip(axs[0], mods):
                q = g[g.model == m].set_index("input").reindex(order)
                ax.barh(order, q.mean_abs_SHAP, color=style(m)["color"], edgecolor="k")
                ax.set_title(m, fontweight="bold" if m == "RAWSE" else "normal"); ax.set_xlabel("mean |SHAP|")
            fig.suptitle(f"SHAP importance of each input, deep models and RAWSE, H{H}"); fig.tight_layout()
            reg.append(_save(fig, f"F58_H{H}", "F58_SHAP_deep_models", "SHAP_by_input",
                             f"Deep-model and RAWSE SHAP importance by input, H{H}"))

        # ---------------- RAWSE (proposed model) SHAP figures
        if "RAWSE" in mods:
            sub = SUB["R"]
            for H in Hs:
                parts = [res[(d, H)].get("deep_RAWSE") for d in dists]
                parts = [p for p in parts if p is not None]
                S = np.concatenate([p["shap"].sum(1) for p in parts]); Xv = np.concatenate([p["X"] for p in parts])
                cols = [CH_NAMES.get(c, c) for c in parts[0]["cols"]]
                shap.summary_plot(S, Xv, feature_names=cols, show=False, plot_size=(10, 7))
                fig = plt.gcf(); fig.suptitle(f"RAWSE SHAP beeswarm, H{H} (all districts; colour = input "
                                              f"value on the issue day)", y=1.0)
                reg.append(_save(fig, f"R13_H{H}", sub, "RAWSE_SHAP_beeswarm", f"RAWSE SHAP beeswarm, H{H}"))

                L = T69[T69.H == H].groupby(["input", "lag_days"]).mean_abs_SHAP.mean().unstack("lag_days")
                L = L.loc[L.sum(1).sort_values(ascending=False).index]
                fig, ax = plt.subplots(figsize=(14, 5.5))
                from matplotlib.colors import LogNorm
                v = L.values; pos = v[v > 0]
                im = ax.imshow(v, aspect="auto", cmap="magma_r",
                               norm=LogNorm(vmin=max(pos.min(), pos.max() * 1e-4), vmax=pos.max()))
                ax.set_yticks(range(len(L))); ax.set_yticklabels(L.index)
                ax.set_xticks(range(0, L.shape[1], 2)); ax.set_xticklabels(L.columns[::2])
                ax.set_xlabel("Lag (days before issue date; 0 = issue day)"); ax.grid(False)
                fig.colorbar(im, ax=ax, label="mean |SHAP| (log scale)")
                ax.set_title(f"RAWSE SHAP by input and lag, H{H} (mean over districts)")
                reg.append(_save(fig, f"R14_H{H}", sub, "RAWSE_SHAP_input_x_lag",
                                 f"RAWSE SHAP heat-map, input x lag, H{H}"))

            R = A[A.model == "RAWSE"].copy()
            R["share"] = 100 * R.mean_abs_SHAP / R.groupby("H").mean_abs_SHAP.transform("sum")
            fig, ax = plt.subplots(figsize=(11, 6.5))
            from rawse.plotstyle import _EXTRA, _LS, _MK
            for i, inp in enumerate(R.groupby("input").share.mean().sort_values(ascending=False).index):
                g = R[R.input == inp].sort_values("H")
                ax.plot(g.H, g.share, color=_EXTRA[i % 7], ls=_LS[i % 7], marker=_MK[i % 7], lw=1.8, label=inp)
            ax.set_xticks(Hs); ax.set_xlabel("Lead time H (days)"); ax.set_ylabel("Share of total mean |SHAP| (%)")
            ax.legend(ncol=2, fontsize=10); ax.set_title("RAWSE: SHAP importance of each input versus lead time")
            reg.append(_save(fig, "R15", sub, "RAWSE_SHAP_share_vs_horizon", "RAWSE SHAP share by input vs horizon"))

            T = T68[T68.model == "RAWSE"]
            fig, axs = plt.subplots(len(dists), len(Hs), figsize=(3.6 * len(Hs), 2.6 * len(dists)), squeeze=False)
            order = T.groupby("input").mean_abs_SHAP.mean().sort_values().index.tolist()
            for i, d in enumerate(dists):
                for j, H in enumerate(Hs):
                    ax = axs[i, j]; q = T[(T.district == d) & (T.H == H)].set_index("input").reindex(order)
                    ax.barh(order, q.mean_abs_SHAP, color=style("RAWSE")["color"])
                    ax.tick_params(axis="y", labelsize=7); ax.tick_params(axis="x", labelsize=7)
                    if j:
                        ax.set_yticklabels([])
                    if i == 0:
                        ax.set_title(f"H{H}", fontweight="bold")
                    if j == 0:
                        ax.set_ylabel(d, fontweight="bold")
            fig.suptitle("RAWSE SHAP importance by input, every district x horizon", y=1.0); fig.tight_layout()
            reg.append(_save(fig, "R16", sub, "RAWSE_SHAP_by_district_and_horizon",
                             "RAWSE SHAP importance, districts x horizons"))
    _register_many(reg)
