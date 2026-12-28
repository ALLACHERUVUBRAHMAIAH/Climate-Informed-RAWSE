"""Figure style: >= 12 pt text, distinct colour + line style + marker per series (R2 minor 1, 6)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

plt.rcParams.update({
    "font.size": config.FONT_SIZE, "axes.titlesize": config.FONT_SIZE + 1,
    "axes.labelsize": config.FONT_SIZE, "xtick.labelsize": config.FONT_SIZE - 1,
    "ytick.labelsize": config.FONT_SIZE - 1, "legend.fontsize": config.FONT_SIZE - 1,
    "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": config.FIG_DPI,
})

# One explicit, unique colour + line style + marker per series (colour-blind-safe base).
STYLES = {
    "Observed":      ("#000000", "-", None, 1.8),
    "RAWSE":         ("#D55E00", "-", "o", 2.4),
    "RAWSE_Rolling": ("#CC79A7", "--", "D", 1.8),
    "RAWSE_NoGate":  ("#8C3B00", ":", "x", 1.8),
    "Ens_Mean":      ("#0072B2", "-.", "s", 1.8),
    "Ens_InvRMSE":   ("#56B4E9", ":", "^", 1.8),
    "Ens_StackOnly": ("#009E73", "--", "v", 1.8),
    "Ens_RelOnly":   ("#E69F00", "-.", "P", 1.8),
    "LSTM":          ("#8C564B", "--", "h", 1.5),
    "GRU":           ("#1B9E77", "-", "X", 1.6),
    "TCN":           ("#7570B3", ":", "<", 1.5),
    "CNN":           ("#E7298A", "-.", ">", 1.5),
    "CNN_LSTM":      ("#66A61E", (0, (5, 1)), "p", 1.5),
    "GRU_SMonly":    ("#A6761D", (0, (3, 1, 1, 1)), "*", 1.5),
    "Persistence":   ("#666666", (0, (1, 1)), "x", 1.6),
    "AR":            ("#17BECF", (0, (5, 2, 1, 2)), "d", 1.6),
    "ARX":           ("#BCBD22", (0, (4, 2)), "1", 1.8),
    "RandomForest":  ("#9467BD", (0, (2, 2)), "2", 1.5),
    "XGBoost":       ("#B15928", (0, (6, 2)), "+", 1.6),
    "Climatology":   ("#999999", (0, (1, 3)), ".", 1.2),
    # additional comparison models (step 10)
    "LinearRegression": ("#4D4D4D", (0, (3, 2)), "o", 1.3),
    "Ridge":         ("#A6CEE3", "-", "s", 1.3),
    "Lasso":         ("#1F78B4", "--", "^", 1.3),
    "ElasticNet":    ("#6A3D9A", ":", "v", 1.3),
    "KNN":           ("#B2DF8A", "-.", "<", 1.3),
    "SVR":           ("#33A02C", (0, (5, 1)), ">", 1.3),
    "DecisionTree":  ("#FB9A99", "-", "p", 1.3),
    "ExtraTrees":    ("#E31A1C", "--", "h", 1.3),
    "GradientBoosting": ("#FDBF6F", ":", "H", 1.3),
    "AdaBoost":      ("#FF7F00", "-.", "8", 1.3),
    "LightGBM":      ("#CAB2D6", (0, (2, 1)), "D", 1.3),
    "CatBoost":      ("#8DD3C7", (0, (4, 1, 1, 1)), "d", 1.3),
    "MLP":           ("#B8A000", "-", "*", 1.3),
    "BiLSTM":        ("#80B1D3", "--", "P", 1.5),
    "Attention_LSTM": ("#BC80BD", "-.", "X", 1.5),
    "Transformer":   ("#F781BF", "-", "s", 1.5),
}
_EXTRA = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
_LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1))]
_MK = ["o", "s", "^", "D", "v", "P", "X"]


def style(name):
    if name in STYLES:
        c, ls, mk, lw = STYLES[name]
        return dict(color=c, ls=ls, marker=mk, lw=lw)
    i = sum(map(ord, name)) % len(_EXTRA)
    return dict(color=_EXTRA[i], ls=_LS[i], marker=_MK[i], lw=1.5)
