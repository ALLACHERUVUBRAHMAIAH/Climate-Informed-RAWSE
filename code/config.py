"""
=====================================================================
 RAWSE revision pipeline  -  central configuration
 Every setting that changes a number in the paper lives here, so the
 manuscript can quote it (reviewer requests on reproducibility).

   python main.py                          # all lead times 1,3,7,14,30 (default)
   HORIZONS=1 python main.py               # one-day horizon only
   PROFILE=quick python main.py            # smoke test (2 districts, H1, few epochs)
=====================================================================
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.environ.get("DATA_PATH", os.path.join(ROOT, "data", "Paper1.csv"))
EXTERNAL_DIR = os.path.join(ROOT, "data", "external")   # ERA5-Land / SMAP / in-situ CSVs
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "outputs"))
TAB_DIR = os.path.join(OUT_DIR, "tables")
FIG_DIR = os.path.join(OUT_DIR, "figures")
PRED_DIR = os.path.join(OUT_DIR, "predictions")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
LOG_DIR = os.path.join(OUT_DIR, "logs")

PROFILE = os.environ.get("PROFILE", "full").lower()

# ------------------------------------------------------------------ columns
DATE_COL, DIST_COL = "Date", "District"
DATE_FMT = "%d-%m-%Y"
TARGET = "SoilMoisture_RootZone_frac"          # NASA POWER GWETROOT (MERRA-2)
LAND_MODEL_ET = "Evapotranspiration_mm"        # MERRA-2 land-model ACTUAL ET (circular, R4-2)
# Columns never used as predictors (leakage / proxies of the target / collinear):
#   Surface & Profile soil wetness -> same land model, near-identical to target
#   SoilTemp_Surface_C            -> VIF > 100 with air temperature
#   Evapotranspiration_mm         -> land-model actual ET (replaced by FAO-56 ET0)
NEVER_PREDICTORS = ["SoilMoisture_Surface_frac", "SoilMoisture_Profile_frac",
                    "SoilTemp_Surface_C", LAND_MODEL_ET]

# Elevation (m a.s.l.) per district headquarters, used only by FAO-56 (psychrometric
# constant comes from the POWER surface pressure; elevation only enters Rso).
ELEVATION_M = {"Ballari": 485, "Bidar": 664, "Kalaburagi": 454, "Koppal": 529,
               "Raichur": 407, "Vijayanagara": 476, "Yadgir": 389}

# MERRA-2 native grid (0.5 deg lat x 0.625 deg lon) used for the cell assignment table.
MERRA2_DLAT, MERRA2_DLON = 0.5, 0.625

# ------------------------------------------------------------------ forecast design
WINDOW = 30                       # input days t-29 .. t (issue date t)
HORIZONS = [1, 3, 7, 14, 30]      # lead times in days (target = t + H); H1 is the headline.
                                  # One horizon only:  HORIZONS=1 python main.py
# Chronological split by TARGET date: train / validation / calibration / test.
#   validation : early stopping, ensemble weights, lambda/tau selection
#   calibration: conformal quantile ONLY (never seen by any model-selection step)
SPLIT_FRACTIONS = (0.70, 0.10, 0.05, 0.15)
WINSOR_PCT = (0.5, 99.5)          # predictor clipping, percentiles of TRAIN rows only
TARGET_MODE = "delta"             # deep nets learn y(t+H) - y(t) (residual on persistence);
                                  # "level" = learn y(t+H) directly. Metrics are always on y.

# ------------------------------------------------------------------ models
DEEP_MODELS = ["LSTM", "GRU", "TCN", "CNN", "CNN_LSTM"]       # RAWSE base learners
SM_ONLY_MODEL = "GRU_SMonly"     # same GRU, meteorological inputs removed (R3-2)
ML_MODELS = ["RandomForest", "XGBoost"]                       # classical ML references
STAT_MODELS = ["Persistence", "Climatology", "AR", "ARX"]     # persistence-type references
# Additional comparison models (NEW). They are REFERENCES only: they are never RAWSE base
# learners, so the ensemble weights, the gate and every earlier table (T01-T53) are unchanged.
# They appear in the full model comparison (step 10: T54-T62, F38-F52).
# If pred_<district>_H<h>.csv already exists, step 2 trains ONLY the models missing from it
# and appends their columns (the five base learners are not retrained).
EXTRA_ML_MODELS = ["ExtraTrees", "SVR"]       # + RandomForest, XGBoost from ML_MODELS above
EXTRA_DEEP_MODELS = []           # optional: ["BiLSTM", "Transformer", "Attention_LSTM"]
SVR_MAX_TRAIN = 6000             # SVR (RBF) is O(n^2): train on the most recent N training rows only
# CPU threads each forecast worker may use for RF / ExtraTrees / XGBoost / BLAS. Set by the runner
# to (CPU cores // WORKERS) so parallel workers never oversubscribe the CPU (the cause of the stall).
ML_THREADS = int(os.environ.get("ML_THREADS", os.cpu_count() or 1))
AR_MAX_P = 30                   # AR order chosen by BIC on TRAIN rows, 1..AR_MAX_P
ARX_EXOG_LAGS = 3

TRAIN = dict(epochs=40, batch_size=256, lr=2e-3, weight_decay=1e-5, patience=6,
             hidden=48, dropout=0.15, kernel=3, filters=32)
# Bayesian hyper-parameter optimisation (manuscript Sec. 5.2, Table 6): every deep base learner is
# tuned separately for each district and horizon with Optuna TPE on train/validation rows.
# BAYES_OPT=0 -> fixed TRAIN settings above (reproduces v9 forecasts exactly).
USE_BAYESIAN_OPT = os.environ.get("BAYES_OPT", "1") == "1"
HPO_TRIALS = int(os.environ.get("HPO_TRIALS", 20))     # trials per model x district x horizon
HPO_EPOCHS = int(os.environ.get("HPO_EPOCHS", 20))     # max epochs per trial (final fit: TRAIN epochs)
HPO_PATIENCE = 4
MC_PASSES = 20                   # MC-dropout passes -> per-sample uncertainty u_i
SEED = 42
SEEDS = [42, 43, 44]             # multi-seed study (H1), clustered analysis (R3-7)
SEED_HORIZONS = [1]

# ------------------------------------------------------------------ RAWSE (Eq. 4)
# w_final = lambda * w_stack + (1 - lambda) * w_rel        (ONE formulation everywhere)
# w_rel   = softmax( r / tau ),  r_i = minmax( 1 / (RMSE_i + gamma * u_i) )
LAMBDA_GRID = [round(x * 0.05, 2) for x in range(21)]
TAU_GRID = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
GAMMA_UNC = 1.0
OOF_FOLDS = 5                    # blocked folds inside VALIDATION for (lambda, tau)
# Validation gate (decided on VALIDATION out-of-fold error only, never on test):
# for each horizon, RAWSE uses its learned weights only if their pooled forward-chained
# out-of-fold RMSE over the 7 districts is at least GATE_MIN_OOF_GAIN_PCT % lower than the
# equal-weight mean's; otherwise RAWSE uses equal weights at that horizon. The ungated learned
# weights are always reported as the ablation variant RAWSE_NoGate.
GATE_MIN_OOF_GAIN_PCT = float(os.environ.get("GATE_MIN_OOF_GAIN_PCT", "0.5"))
GATE_SENSITIVITY = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]   # thresholds reported in T22c (decision only)
ROLLING_WINDOW_DAYS = 90         # RAWSE-rolling: weights re-estimated at every issue date
                                 # from the last 90 VERIFIED forecasts (temporal adaptivity)

# ------------------------------------------------------------------ uncertainty
ALPHA = 0.05                     # 95 % intervals
ACI_GAMMA = 0.005                # adaptive conformal step size (Gibbs & Candes 2021)

# ------------------------------------------------------------------ drought index
# SSMI = Phi^-1( empirical percentile of SM within +/-15 days of the same day-of-year,
#                using TRAINING years only )
SSMI_DOY_WINDOW = 15
SSMI_BINS = [(-99, -1.5, "Severe"), (-1.5, -1.0, "Warning"), (-1.0, -0.5, "Watch"),
             (-0.5, 99, "Normal")]
EW_LABELS = ["Severe", "Warning", "Watch", "Normal"]
SM_RESOLUTION = 0.01                     # GWETROOT is published with 2 decimals; forecasts are
                                         # rounded to this resolution before SSMI classification
EVENT_CLASSES = ("Warning", "Severe")   # an onset = entry into Warning/Severe
EVENT_MIN_DAYS = 7                       # ... lasting >= 7 consecutive days
EVENT_TOLERANCE = 3                      # forecast onset within +/-3 days counts as hit
ANNUAL_PCT = (20, 80)                    # annual drought / normal / wet years (training years)

# ------------------------------------------------------------------ statistics
BLOCK_LEN = 30                   # moving-block bootstrap block length (days)
N_BOOT = 1000

# ------------------------------------------------------------------ figures
FIG_DPI = 300
FONT_SIZE = 13                   # >= 12 pt everywhere (R2 minor 1)
# Step 10 diagnostics (actual-vs-predicted, scatter, residual, Q-Q, ACF grids for every
# district x horizon; radar, Taylor, heat-map, box-plot comparisons). Grids hold one
# panel per model, so 200 dpi keeps files readable and small; set 300 for submission.
DIAG_DPI = int(os.environ.get("DIAG_DPI", 200))
DIAG_SPLIT = "test"              # diagnostics are computed on the test block
RADAR_MODELS = ["RAWSE", "Ens_Mean", "GRU", "LSTM", "TCN", "CNN", "CNN_LSTM", "XGBoost",
                "RandomForest", "ExtraTrees", "SVR", "ARX", "AR", "Persistence"]

N_DISTRICTS = None
if PROFILE == "quick":
    HORIZONS = [1, 7]
    N_DISTRICTS = 2
    TRAIN.update(epochs=4, patience=2)
    MC_PASSES = 5
    SEEDS = [42, 43]
    N_BOOT = 200
    SVR_MAX_TRAIN = 2000
    HPO_TRIALS = int(os.environ.get("HPO_TRIALS", 3)); HPO_EPOCHS = int(os.environ.get("HPO_EPOCHS", 2))
if os.environ.get("HORIZONS"):
    HORIZONS = [int(h) for h in os.environ["HORIZONS"].split(",")]
if os.environ.get("EXTRA_MODELS", "1") == "0":      # EXTRA_MODELS=0 -> original model set only
    EXTRA_ML_MODELS, EXTRA_DEEP_MODELS = [], []
if os.environ.get("N_DISTRICTS"):
    N_DISTRICTS = int(os.environ["N_DISTRICTS"])


def summary():
    return (f"profile={PROFILE} horizons={HORIZONS} window={WINDOW} split={SPLIT_FRACTIONS} "
            f"deep={DEEP_MODELS} epochs={TRAIN['epochs']} seeds={SEEDS} mc={MC_PASSES} "
            f"bayes_opt={USE_BAYESIAN_OPT}({HPO_TRIALS} trials x <= {HPO_EPOCHS} ep)")
