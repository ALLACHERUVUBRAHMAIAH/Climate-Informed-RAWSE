"""
=====================================================================
 RAWSE revision pipeline - runs every step in order.

   python main.py                    # full experiment, all lead times 1,3,7,14,30 (with Bayesian optimisation)
   BAYES_OPT=0 python main.py --from 3   # v9 forecasts without tuning
   HORIZONS=1 python main.py         # one-day horizon only
   python main.py --from 2           # add the new comparison models to cached forecasts, then redo 3-13
   python main.py --only 10          # only the new model comparison + diagnostic plots
   PROFILE=quick python main.py      # smoke test (~5 min on a laptop CPU)
   python main.py --from 3           # re-run analysis only (forecasts are cached)
   WORKERS=4 python main.py          # parallel forecast workers (default = CPU count)

 Every table  -> outputs/tables/Txx_<name>.csv      (one file per table)
 Every figure -> outputs/figures/Fxx_<name>.png     (one file per figure, 300 dpi)
 Index of all outputs with captions and the reviewer comment each answers:
                 outputs/manifest.csv  and  outputs/ALL_TABLES.xlsx (one sheet per table)
=====================================================================
"""
import argparse
import time
import warnings

warnings.filterwarnings("ignore")

import config
from rawse.utils import get_logger

log = get_logger()


def step_audit():
    from rawse import step_audit; step_audit.run()


def step_forecasts():
    from rawse.runner import run_forecasts; run_forecasts()
    from rawse import hpo; hpo.report()          # T70-T72, F62 (Bayesian optimisation)


def step_ensembles():
    from rawse.common import build_ensembles; build_ensembles()


def step_evaluate():
    from rawse import step_evaluate; step_evaluate.run()


def step_uncertainty():
    from rawse import step_uncertainty; step_uncertainty.run()


def step_drought():
    from rawse import step_drought; step_drought.run()


def step_stats():
    from rawse import step_stats; step_stats.run()


def step_external():
    from rawse import step_external; step_external.run()


def step_supp():
    from rawse import step_supp; step_supp.run()


def step_diagnostics():
    from rawse import step_diagnostics; step_diagnostics.run()


def step_ranktests():
    from rawse import step_ranktests; step_ranktests.run()


def step_shap():
    from rawse import step_shap; step_shap.run()


def step_export():
    from rawse.export import run; run()


STEPS = [
    ("01 data audit, provenance, ET0, leakage test", step_audit),
    ("02 Bayesian optimisation + forecasts (references, deep models, SM-only, seeds)", step_forecasts),
    ("03 ensembles (RAWSE + ablation + rolling)", step_ensembles),
    ("04 accuracy, skill, ablation, weights, regimes", step_evaluate),
    ("05 prediction intervals (conformal, ACI)", step_uncertainty),
    ("06 drought warning evaluation", step_drought),
    ("07 statistical tests and effect sizes", step_stats),
    ("08 independent validation and rolling origin", step_external),
    ("09 season and dry/wet-year paired comparisons (T52, T53)", step_supp),
    ("10 full ML model comparison and diagnostic plots (T54-T62, F38-F55)", step_diagnostics),
    ("11 Friedman / Iman-Davenport / Nemenyi / Wilcoxon over all models (T63-T66, F59-F61)", step_ranktests),
    ("12 SHAP explainability: tree ML, deep models, RAWSE (T67-T69, F56-F58, R13-R16)", step_shap),
    ("13 export workbook and manifest", step_export),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--only", type=int, default=None)
    a = ap.parse_args()
    log.info("=" * 70); log.info("RAWSE revision pipeline | " + config.summary()); log.info("=" * 70)
    t_all = time.time()
    for i, (label, fn) in enumerate(STEPS, 1):
        if i < a.start or (a.only and i != a.only):
            continue
        t0 = time.time(); log.info(f">>> STEP {label}")
        fn()
        log.info(f"<<< STEP {label} done in {time.time() - t0:.0f}s")
    log.info(f"ALL DONE in {time.time() - t_all:.0f}s -> {config.OUT_DIR}")
