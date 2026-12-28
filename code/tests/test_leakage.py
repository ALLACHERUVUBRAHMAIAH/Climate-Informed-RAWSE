"""pytest tests/  -  forecast-design guarantees asked for by the reviewers."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from rawse import data as D  # noqa: E402
from rawse.ensemble import fit_rawse  # noqa: E402


def _sub():
    raw = D.load_raw()
    return raw, raw[raw[config.DIST_COL] == "Ballari"].set_index(config.DATE_COL)


def test_no_lookahead_in_features():
    raw, sub = _sub()
    b = D.split_boundaries(raw[config.DATE_COL])
    for t0 in (b[1], b[3]):
        assert D.leakage_test(sub, "Ballari", t0) < 1e-12


def test_window_ends_at_issue_date_and_target_is_t_plus_h():
    raw, sub = _sub()
    feat = D.build_features(sub, "Ballari")
    for H in (1, 7):
        X, y, y0, issue, tgt = D.make_sequences(feat[["sm"]].astype(np.float32), feat["sm"].to_numpy(),
                                                feat.index.to_numpy(), H)
        assert np.all((pd.DatetimeIndex(tgt) - pd.DatetimeIndex(issue)).days == H)
        i = 500
        t = feat.index.get_loc(pd.Timestamp(issue[i]))
        assert np.allclose(X[i, -1, 0], feat["sm"].iloc[t])          # last input row = issue day
        assert np.isclose(y[i], feat["sm"].iloc[t + H])


def test_splits_are_chronological_and_disjoint():
    raw, _ = _sub()
    b = D.split_boundaries(raw[config.DATE_COL])
    assert b[0] < b[1] < b[2] < b[3] < b[4]
    lab = D.split_label(pd.date_range(b[0], b[4]), b)
    order = {"train": 0, "val": 1, "cal": 2, "test": 3}
    assert np.all(np.diff([order[x] for x in lab]) >= 0)


def test_scaler_uses_train_rows_only():
    raw, sub = _sub()
    b = D.split_boundaries(raw[config.DATE_COL])
    feat = D.build_features(sub, "Ballari")
    s1 = D.TrainScaler(feat, D.SEQ_CHANNELS, b[1])
    feat2 = feat.copy(); feat2.loc[feat2.index >= b[1], D.SEQ_CHANNELS] = 999.0
    s2 = D.TrainScaler(feat2, D.SEQ_CHANNELS, b[1])
    assert np.allclose(s1.mu, s2.mu) and np.allclose(s1.sd, s2.sd)


def test_rawse_equation_matches_documentation():
    rng = np.random.default_rng(0)
    y = rng.normal(size=400); P = y[:, None] + rng.normal(scale=[.1, .2, .3, .4, .5], size=(400, 5))
    fit = fit_rawse(P, y, np.full(5, 0.1))
    assert np.allclose(fit["w"], fit["lam"] * fit["w_stack"] + (1 - fit["lam"]) * fit["w_rel"])
    assert np.isclose(fit["w"].sum(), 1) and (fit["w"] >= 0).all()
