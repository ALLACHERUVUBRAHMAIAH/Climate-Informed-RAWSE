"""
Drought index and warning evaluation (R1-4, R2 minor 4, R3-6, R4-5, R4 minor 4).

SSMI (Standardized Soil Moisture Index), fully specified:
    1. Reference sample for calendar day d: all TRAINING-period daily root-zone values
       whose day-of-year is within +/-15 days of d (circular).
    2. Empirical non-exceedance probability with mid-ranks for ties (GWETROOT is quantized):
           p = (#{ref < x} + 0.5 #{ref == x} + 0.5) / (n_ref + 1)
    3. SSMI = Phi^-1(p)  (standard normal quantile; no parametric distribution assumed).
    Classes: Severe <= -1.5 < Warning <= -1.0 < Watch <= -0.5 < Normal.
The SAME training climatology standardises observations, RAWSE forecasts and the
persistence reference, so classes are comparable.

Daily warning classes (above) are distinct from the ANNUAL drought / normal / wet
year labels: annual mean root-zone wetness below the 20th / above the 80th percentile
of training-year annual means.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import config


class SSMI:
    def __init__(self, sm_series, train_end):
        s = sm_series[sm_series.index < train_end].dropna()
        doy = s.index.dayofyear.values; v = s.values
        self.ref = {}
        for d in range(1, 367):
            circ = np.minimum(np.abs(doy - d), 366 - np.abs(doy - d))
            self.ref[d] = np.sort(v[circ <= config.SSMI_DOY_WINDOW])

    def __call__(self, values, dates):
        values = np.asarray(values, float); doys = pd.DatetimeIndex(dates).dayofyear.values
        out = np.empty(len(values))
        for i, (x, d) in enumerate(zip(values, doys)):
            r = self.ref[d]
            lo = np.searchsorted(r, x, "left"); hi = np.searchsorted(r, x, "right")
            out[i] = norm.ppf((lo + 0.5 * (hi - lo) + 0.5) / (len(r) + 1))
        return out

    def table(self):
        return pd.DataFrame({"doy": list(self.ref), "n_ref": [len(v) for v in self.ref.values()],
                             "p05": [np.percentile(v, 5) for v in self.ref.values()],
                             "p50": [np.percentile(v, 50) for v in self.ref.values()]})


def classify(ssmi):
    out = np.empty(len(ssmi), dtype=object)
    for lo, hi, name in config.SSMI_BINS:
        out[(ssmi > lo) & (ssmi <= hi)] = name
    return out


def sm_threshold_for_class(ssmi_obj, doy, z):
    """Soil-wetness value that corresponds to SSMI = z on a given day-of-year."""
    r = ssmi_obj.ref[doy]
    return float(np.quantile(r, norm.cdf(z)))


def onsets(c, bad=config.EVENT_CLASSES, min_len=config.EVENT_MIN_DAYS):
    b = np.isin(c, bad); idx = []
    for i in range(1, len(b) - min_len + 1):
        if (not b[i - 1]) and b[i:i + min_len].all():
            idx.append(i)
    return np.array(idx, int)


def event_scores(obs_c, fc_c, H, tol=config.EVENT_TOLERANCE):
    o, f = onsets(obs_c), onsets(fc_c)
    hits, leads = 0, []
    for i in o:
        near = f[np.abs(f - i) <= tol]
        if len(near):
            hits += 1
            leads.append(H + (i - near.min()))          # issue-to-onset lead time (days)
    fa = sum(not np.any(np.abs(o - j) <= tol) for j in f)
    return dict(obs_onsets=len(o), fc_onsets=len(f), hits=hits, misses=len(o) - hits,
                false_alarms=int(fa), POD=hits / max(len(o), 1), FAR=fa / max(len(f), 1),
                CSI=hits / max(hits + (len(o) - hits) + fa, 1),
                mean_lead_days=float(np.mean(leads)) if leads else np.nan)


def class_metrics(obs, fc, labels=config.EW_LABELS):
    from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
    p, r, f1, sup = precision_recall_fscore_support(obs, fc, labels=labels, zero_division=0)
    rows = [dict(cls=l, precision=p[i], recall_POD=r[i], F1=f1[i], support=int(sup[i]),
                 false_alarm_ratio=1 - p[i] if sup[i] or p[i] else np.nan)
            for i, l in enumerate(labels)]
    drought_obs = np.isin(obs, ["Warning", "Severe"]); drought_fc = np.isin(fc, ["Warning", "Severe"])
    summary = dict(accuracy=float(np.mean(obs == fc)),
                   balanced_accuracy=float(balanced_accuracy_score(obs, fc)),
                   macro_F1=float(f1_score(obs, fc, labels=labels, average="macro", zero_division=0)),
                   heidke_skill=_heidke(obs, fc, labels),
                   drought_POD=float((drought_obs & drought_fc).sum() / max(drought_obs.sum(), 1)),
                   drought_FAR=float((~drought_obs & drought_fc).sum() / max(drought_fc.sum(), 1)),
                   share_Normal_obs=float(np.mean(obs == "Normal")))
    return rows, summary


def _heidke(obs, fc, labels):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(obs, fc, labels=labels).astype(float); n = cm.sum()
    pc = np.trace(cm) / n; pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return float((pc - pe) / (1 - pe)) if pe < 1 else np.nan


def annual_classes(sm_series, train_end):
    ann = sm_series.groupby(sm_series.index.year).mean()
    tr = ann[ann.index < pd.Timestamp(train_end).year]
    lo, hi = np.percentile(tr, config.ANNUAL_PCT[0]), np.percentile(tr, config.ANNUAL_PCT[1])
    lab = np.where(ann < lo, "Drought year", np.where(ann > hi, "Wet year", "Normal year"))
    return pd.DataFrame({"year": ann.index, "annual_mean_sm": ann.values, "class": lab,
                         "p20_train": lo, "p80_train": hi})
