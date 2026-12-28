import logging
import os
import random
import sys

import numpy as np
import pandas as pd

import config

for _d in (config.TAB_DIR, config.FIG_DIR, config.PRED_DIR, config.CACHE_DIR, config.LOG_DIR):
    os.makedirs(_d, exist_ok=True)


def get_logger():
    log = logging.getLogger("rawse")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
        h = logging.StreamHandler(sys.stdout); h.setFormatter(fmt); log.addHandler(h)
        f = logging.FileHandler(os.path.join(config.LOG_DIR, "run.log")); f.setFormatter(fmt)
        log.addHandler(f)
    return log


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


MANIFEST = os.path.join(config.OUT_DIR, "manifest.csv")


def _register(kind, fid, name, caption, refs, path):
    row = pd.DataFrame([{"kind": kind, "id": fid, "file": os.path.relpath(path, config.OUT_DIR),
                         "caption": caption, "answers_reviewer_comments": refs}])
    if os.path.exists(MANIFEST):
        old = pd.read_csv(MANIFEST)
        old = old[old["id"] != fid]
        row = pd.concat([old, row], ignore_index=True)
    row.sort_values(["kind", "id"]).to_csv(MANIFEST, index=False)


def save_table(df, fid, name, caption="", refs="", index=False, floatfmt=6):
    """Every table is written as its own CSV file: outputs/tables/<fid>_<name>.csv"""
    path = os.path.join(config.TAB_DIR, f"{fid}_{name}.csv")
    out = df.reset_index() if index else df.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(floatfmt)
    out.to_csv(path, index=False)
    _register("table", fid, name, caption, refs, path)
    get_logger().info(f"  table  -> {os.path.relpath(path, config.ROOT)}")
    return path


def save_fig(fig, fid, name, caption="", refs=""):
    """Every figure is written as its own PNG file: outputs/figures/<fid>_<name>.png"""
    import matplotlib.pyplot as plt
    path = os.path.join(config.FIG_DIR, f"{fid}_{name}.png")
    fig.savefig(path, dpi=config.FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    _register("figure", fid, name, caption, refs, path)
    get_logger().info(f"  figure -> {os.path.relpath(path, config.ROOT)}")
    return path


def pred_path(district, H):
    return os.path.join(config.PRED_DIR, f"pred_{district}_H{H}.csv")


def load_preds(district, H):
    p = pred_path(district, H)
    if not os.path.exists(p):
        return None
    return pd.read_csv(p, parse_dates=["issue_date", "target_date"])


def metrics(y, yhat):
    """ONE metrics function for every table/figure (original units, same arrays)."""
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    e = yhat - y
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    mape = float(100 * np.mean(np.abs(e / y)))
    r2 = float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))   # = NSE
    bias = float(np.mean(e))
    return dict(RMSE=rmse, MAE=mae, MAPE=mape, R2=r2, Bias=bias)


SEASONS = {1: "Winter (JF)", 2: "Winter (JF)", 3: "Pre-monsoon (MAM)", 4: "Pre-monsoon (MAM)",
           5: "Pre-monsoon (MAM)", 6: "Monsoon (JJAS)", 7: "Monsoon (JJAS)", 8: "Monsoon (JJAS)",
           9: "Monsoon (JJAS)", 10: "Post-monsoon (OND)", 11: "Post-monsoon (OND)",
           12: "Post-monsoon (OND)"}


def season_of(dates):
    return np.asarray([SEASONS[m] for m in pd.DatetimeIndex(dates).month], dtype=object)


def hfid(fid, H, H1):
    """Figure id for a per-horizon copy: the first horizon keeps the published id (e.g. F18a),
    other horizons get a suffix (F18a_H7) so every horizon has its own file."""
    return fid if H == H1 else f"{fid}_H{H}"
