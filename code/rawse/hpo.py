"""Bayesian hyper-parameter optimisation of the five deep base learners (manuscript Sec. 5.2,
Table 6, Algorithm 2 line 2).

Every base model is tuned SEPARATELY for each district and horizon with Optuna's TPE sampler
(a sequential model-based Bayesian optimiser, Akiba et al. 2019), minimising the validation
MSE of the scaled target. Only TRAIN rows are used for fitting and only VALIDATION rows for
the objective; the calibration and test blocks are never touched.

Search space (Table 6):
    learning rate  log-uniform [1e-4, 5e-3]
    hidden units   {32, 64, 128}       (also the number of filters of the conv models)
    batch size     {128, 256, 512}
    dropout        uniform [0.0, 0.3]
    layers         integer [1, 2]
    kernel size    {2, 3, 5}            CNN, TCN, CNN_LSTM only
    TCN blocks     integer [2, 4]       TCN only (dilations 1, 2, 4, ...)

Results are cached in outputs/cache/hpo/<model>_<district>_H<H>.json, so an interrupted run
resumes without re-tuning finished studies.
"""
import glob
import json
import os
import time
import zlib

import numpy as np
import pandas as pd

import config
from rawse import models_deep as MD
from rawse.utils import get_logger

log = get_logger()

CONV = ("CNN", "TCN", "CNN_LSTM")


def hpo_dir():
    d = os.path.join(config.CACHE_DIR, "hpo"); os.makedirs(d, exist_ok=True)
    return d


def hpo_path(name, district, H):
    return os.path.join(hpo_dir(), f"{name}_{district}_H{H}.json")


def load_best(name, district, H):
    p = hpo_path(name, district, H)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)["best_params"]


def suggest(trial, name):
    hp = {"lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
          "hidden": trial.suggest_categorical("hidden", [32, 64, 128]),
          "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
          "dropout": trial.suggest_float("dropout", 0.0, 0.3),
          "num_layers": trial.suggest_int("num_layers", 1, 2)}
    if name in CONV:
        hp["kernel"] = trial.suggest_categorical("kernel", [2, 3, 5])
    if name == "TCN":
        hp["n_blocks"] = trial.suggest_int("n_blocks", 2, 4)
    return hp


def tune(name, X, z, tr, va, district, H, seed_offset=0):
    """Returns the best hyper-parameters for one (model, district, horizon); cached."""
    best = load_best(name, district, H)
    if best is not None:
        log.info(f"[hpo] {district} H{H} {name}: cached {best}")
        return best
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()

    def objective(trial):
        hp = suggest(trial, name)

        def report(ep, vl):
            trial.report(vl, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        _, _, ep, m = MD.train_predict(name, X, z, tr, va, config.SEED, hp=hp,
                                       epochs=config.HPO_EPOCHS, patience=config.HPO_PATIENCE,
                                       mc=False, report=report)
        trial.set_user_attr("epochs", ep)
        return m.best_val

    # each (model, district, horizon) study gets its own sampler seed, otherwise every study
    # would propose the identical candidate points
    seed = (config.SEED + 1000 * config.DEEP_MODELS.index(name) + 10 * H
            + 100000 * (zlib.crc32(str(district).encode()) % 1000) + seed_offset)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=
                                                                   min(5, config.HPO_TRIALS)),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))
    study.optimize(objective, n_trials=config.HPO_TRIALS)
    trials = [dict(number=t.number, value=t.value, state=t.state.name, **t.params)
              for t in study.trials]
    res = dict(model=name, district=district, H=H, best_value=study.best_value,
               best_params=study.best_params, n_trials=len(study.trials),
               seconds=time.time() - t0, trials=trials)
    with open(hpo_path(name, district, H), "w") as f:
        json.dump(res, f, indent=1)
    log.info(f"[hpo] {district} H{H} {name}: best val MSE {study.best_value:.4g} "
             f"{study.best_params} ({len(study.trials)} trials, {time.time() - t0:.0f}s)")
    return study.best_params


def get_hp(name, X, z, tr, va, district, H):
    """Tuned hp when Bayesian optimisation is on, else None (fixed config.TRAIN)."""
    if not config.USE_BAYESIAN_OPT or name not in config.DEEP_MODELS:
        return None
    return tune(name, X, z, tr, va, district, H)


# ------------------------------------------------------------------------- reporting
SPACE = [("Learning rate", "log-uniform [1e-4, 5e-3]", "all"),
         ("Hidden units (filters for conv models)", "{32, 64, 128}", "all"),
         ("Batch size", "{128, 256, 512}", "all"),
         ("Dropout", "uniform [0.0, 0.3]", "all"),
         ("Number of layers", "integer [1, 2]", "all"),
         ("Kernel size", "{2, 3, 5}", "CNN, TCN, CNN_LSTM"),
         ("TCN residual blocks", "integer [2, 4]", "TCN")]


def report():
    """T70 search space, T71 best hyper-parameters (all districts x horizons x models),
    T72 H1 best hyper-parameters (manuscript Table 7 layout), F62 convergence."""
    from rawse.plotstyle import plt, style
    from rawse.utils import save_fig, save_table
    files = sorted(glob.glob(os.path.join(hpo_dir(), "*.json")))
    if not files:
        log.info("[hpo] no Bayesian-optimisation results (USE_BAYESIAN_OPT off or step 2 not run)")
        return
    save_table(pd.DataFrame(SPACE, columns=["hyperparameter", "search_space", "models"])
               .assign(sampler=f"Optuna TPE, {config.HPO_TRIALS} trials, median pruning, "
                               f"<= {config.HPO_EPOCHS} epochs per trial"),
               "T70", "bayesian_optimisation_search_space", "Bayesian optimisation search space (Table 6)",
               "Sec. 5.2")
    R = []
    S = {}
    for p in files:
        with open(p) as f:
            r = json.load(f)
        if r["model"] not in config.DEEP_MODELS:
            continue
        R.append(dict(model=r["model"], district=r["district"], H=r["H"], best_val_mse=r["best_value"],
                      n_trials=r["n_trials"], seconds=r["seconds"], **r["best_params"]))
        S[(r["model"], r["district"], r["H"])] = [t["value"] for t in r["trials"]
                                                   if t["state"] == "COMPLETE" and t["value"] is not None]
    if not R:
        return
    T = pd.DataFrame(R).sort_values(["H", "model", "district"])
    save_table(T, "T71", "bayesian_optimisation_best_hyperparameters",
               "Best hyper-parameters per model, district and horizon", "Sec. 5.2")
    h1 = min(config.HORIZONS)
    cols = [c for c in ["lr", "hidden", "batch_size", "dropout", "num_layers", "kernel", "n_blocks"] if c in T]
    agg = {c: ("median" if c in ("lr", "dropout") else (lambda s: s.mode().iloc[0] if s.notna().any() else np.nan))
           for c in cols}
    T7 = T[T.H == h1].groupby("model").agg(agg).reindex(config.DEEP_MODELS).reset_index()
    save_table(T7, "T72", f"bayesian_optimisation_best_H{h1}_summary",
               f"Best H{h1} hyper-parameters (median lr/dropout, most frequent discrete value across districts)",
               "Table 7")
    fig, axs = plt.subplots(1, len(config.HORIZONS), figsize=(4.2 * len(config.HORIZONS), 3.8), squeeze=False)
    for ax, H in zip(axs[0], config.HORIZONS):
        for m in config.DEEP_MODELS:
            cur = [np.minimum.accumulate(v) / v[0] for (mm, d, hh), v in S.items()
                   if mm == m and hh == H and len(v) > 1]
            if not cur:
                continue
            n = min(len(c) for c in cur)
            ax.plot(range(1, n + 1), np.mean([c[:n] for c in cur], 0), marker="o", ms=3, lw=1.8,
                    label=m, color=style(m)["color"])
        ax.set_title(f"H{H}"); ax.set_xlabel("Trial"); ax.grid(alpha=0.3)
    axs[0][0].set_ylabel("Best validation MSE so far\n(relative to first trial)")
    axs[0][-1].legend(fontsize=8)
    fig.suptitle("Bayesian optimisation convergence (mean over districts)")
    save_fig(fig, "F62", "bayesian_optimisation_convergence", "Bayesian optimisation", "Sec. 5.2")
