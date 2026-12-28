"""
Data loading, FAO-56 reference ET, PAST-ONLY feature engineering, chronological
split by target date, training-only transforms, and the look-ahead leakage test.

Forecast timing (answers R1-4, R3-2, R4-3, R4 minor 1):
    issue date t           : last day whose data enter the input window
    input window           : days t-29 .. t (WINDOW = 30), all predictors observed by t
    target                 : root-zone soil wetness on day t + H
    no future meteorology  : rain/ET0/etc. after day t are never used
"""
import numpy as np
import pandas as pd

import config

RAW_RENAME = {"Rainfall_mm": "rain", "Temp_Mean_C": "tmean", "RelativeHumidity_pct": "rh",
              "surface_pressure_kPa": "ps", "SolarRad_MJm2": "rs", "WindSpeed_ms": "wind",
              config.TARGET: "sm"}

SEQ_CHANNELS = ["sm", "rain", "tmean", "rh", "ps", "rs", "wind", "et0", "api",
                "doy_sin", "doy_cos"]
SM_ONLY_CHANNELS = ["sm", "doy_sin", "doy_cos"]
EXOG = ["rain", "et0", "tmean", "rh", "rs", "wind"]
EXOG_ROLL = ["rain_7d", "rain_30d", "api", "wb_7d"]


def load_raw():
    df = pd.read_csv(config.DATA_PATH)
    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL], format=config.DATE_FMT)
    df = df.sort_values([config.DIST_COL, config.DATE_COL]).reset_index(drop=True)
    return df


def districts(df):
    d = sorted(df[config.DIST_COL].unique())
    return d[:config.N_DISTRICTS] if config.N_DISTRICTS else d


# ------------------------------------------------------------------ FAO-56 ET0
def fao56_et0(tmean, rh, u2, rs, pres_kpa, lat_deg, doy, z_m):
    """Daily FAO-56 Penman-Monteith reference ET0 (mm/day).
    The dataset provides daily MEAN air temperature only, so saturation vapour pressure
    and net long-wave radiation use T_mean (FAO-56 Ch.3 allows this when Tmax/Tmin are
    unavailable; it slightly underestimates e_s). Re-run with T2M_MAX/T2M_MIN if you
    download them from POWER (pass tmean=(tmax+tmin)/2 and es from both)."""
    e0 = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))
    es = e0(tmean)
    ea = es * rh / 100.0
    delta = 4098.0 * e0(tmean) / (tmean + 237.3) ** 2
    gamma = 0.000665 * pres_kpa
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec)
                                            + np.cos(phi) * np.cos(dec) * np.sin(ws))
    rso = (0.75 + 2e-5 * z_m) * ra
    rns = (1 - 0.23) * rs
    rnl = (4.903e-9 * (tmean + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(np.clip(ea, 0, None)))
           * (1.35 * np.clip(rs / rso, 0, 1) - 0.35))
    rn = rns - rnl
    et0 = ((0.408 * delta * rn + gamma * (900 / (tmean + 273)) * u2 * (es - ea))
           / (delta + gamma * (1 + 0.34 * u2)))
    return np.maximum(et0, 0)


# ------------------------------------------------------------------ features (past-only)
def build_features(sub, district):
    """sub: one district's raw rows indexed by date. Every feature at row t uses rows <= t."""
    s = sub.rename(columns=RAW_RENAME).copy()
    doy = s.index.dayofyear.values
    lat = float(sub["Latitude"].iloc[0]) if "Latitude" in sub else 16.0
    s["et0"] = fao56_et0(s["tmean"].values, s["rh"].values, s["wind"].values, s["rs"].values,
                         s["ps"].values, lat, doy, config.ELEVATION_M.get(district, 450))
    s["rain_7d"] = s["rain"].rolling(7, min_periods=7).sum()
    s["rain_30d"] = s["rain"].rolling(30, min_periods=30).sum()
    s["wb_7d"] = s["rain_7d"] - s["et0"].rolling(7, min_periods=7).sum()
    api = np.zeros(len(s)); r = s["rain"].values
    for i in range(1, len(s)):
        api[i] = 0.9 * api[i - 1] + r[i]
    s["api"] = api
    s["sm_roll7"] = s["sm"].rolling(7, min_periods=7).mean()
    s["sm_roll30"] = s["sm"].rolling(30, min_periods=30).mean()
    s["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    s["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    if config.LAND_MODEL_ET in sub:
        s["et_landmodel"] = sub[config.LAND_MODEL_ET].values
    return s


def leakage_test(sub, district, t0=None):
    """Corrupting every row AFTER t0 must not change any feature at t0."""
    if t0 is None:
        t0 = sub.index[len(sub) // 2]
    a = build_features(sub, district)
    corrupted = sub.copy()
    num = corrupted.select_dtypes("number").columns
    corrupted.loc[corrupted.index > t0, num] = 1e6
    b = build_features(corrupted, district)
    cols = [c for c in a.select_dtypes("number").columns if c in b.columns]
    diff = float((a.loc[t0, cols] - b.loc[t0, cols]).abs().max())
    return diff


# ------------------------------------------------------------------ split
def split_boundaries(all_dates):
    d = np.sort(pd.DatetimeIndex(all_dates).unique())
    n = len(d)
    c = np.cumsum([int(f * n) for f in config.SPLIT_FRACTIONS[:-1]])
    return [pd.Timestamp(d[0]), pd.Timestamp(d[c[0]]), pd.Timestamp(d[c[1]]),
            pd.Timestamp(d[c[2]]), pd.Timestamp(d[-1])]


def split_label(target_dates, b):
    t = pd.DatetimeIndex(target_dates)
    lab = np.full(len(t), "test", dtype=object)
    lab[t < b[3]] = "cal"
    lab[t < b[2]] = "val"
    lab[t < b[1]] = "train"
    return lab


# ------------------------------------------------------------------ transforms
class TrainScaler:
    """Winsorise + standardise; every statistic estimated on TRAIN-period rows only."""
    def __init__(self, frame, cols, train_end):
        tr = frame.loc[frame.index < train_end, cols]
        self.cols = cols
        self.lo = tr.quantile(config.WINSOR_PCT[0] / 100)
        self.hi = tr.quantile(config.WINSOR_PCT[1] / 100)
        clipped = tr.clip(self.lo, self.hi, axis=1)
        self.mu = clipped.mean(); self.sd = clipped.std().replace(0, 1.0)
        if "sm" in cols:                      # never clip the soil-moisture channel itself
            self.lo["sm"] = -np.inf; self.hi["sm"] = np.inf

    def transform(self, frame):
        x = frame[self.cols].clip(self.lo, self.hi, axis=1)
        return ((x - self.mu) / self.sd).astype(np.float32)

    def table(self):
        return pd.DataFrame({"winsor_low": self.lo, "winsor_high": self.hi,
                             "mean": self.mu, "std": self.sd})


def make_sequences(feat_scaled, sm, dates, H, W=config.WINDOW):
    """Inputs rows t-W+1..t, target sm[t+H]. Returns X, y, y_issue, issue_dates, target_dates."""
    F = feat_scaled.to_numpy(np.float32)
    n = len(F)
    valid = ~np.isnan(F).any(1)
    t_idx = np.arange(W - 1, n - H)
    ok = np.array([valid[t - W + 1:t + 1].all() for t in t_idx])
    t_idx = t_idx[ok]
    win = np.lib.stride_tricks.sliding_window_view(F, (W, F.shape[1]))[:, 0]   # (n-W+1, W, F)
    X = win[t_idx - W + 1]
    y = sm[t_idx + H]
    return X.astype(np.float32), y, sm[t_idx], dates[t_idx], dates[t_idx + H]


def tabular_design(feat, H, p, exog=(), q=config.ARX_EXOG_LAGS, extra=()):
    """Direct H-step design: AR lags sm_t..sm_{t-p+1}, exog lags x_t..x_{t-q+1}, extras at t."""
    cols = {f"sm_l{k}": feat["sm"].shift(k) for k in range(p)}
    for c in exog:
        for k in range(q):
            cols[f"{c}_l{k}"] = feat[c].shift(k)
    for c in extra:
        cols[c] = feat[c]
    X = pd.DataFrame(cols, index=feat.index)
    y = feat["sm"].shift(-H)
    tgt_dates = pd.Series(feat.index, index=feat.index).shift(-H)
    ok = X.notna().all(1) & y.notna()
    return X[ok], y[ok], tgt_dates[ok]
