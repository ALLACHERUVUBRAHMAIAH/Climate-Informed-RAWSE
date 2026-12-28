"""
Deep base learners (LSTM, GRU, TCN, CNN, CNN-LSTM), the soil-moisture-only GRU and the
extra deep comparison models (BiLSTM, Attention-LSTM, Transformer; NOT RAWSE base learners).
Early stopping on the VALIDATION block; MC-dropout gives the per-sample predictive
uncertainty u_i used by RAWSE's reliability branch.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

import config

torch.set_num_threads(max(1, torch.get_num_threads()))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Head(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.drop = nn.Dropout(p); self.fc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(),
                                                           nn.Dropout(p), nn.Linear(32, 1))

    def forward(self, z):
        return self.fc(self.drop(z)).squeeze(-1)


class RNN(nn.Module):
    def __init__(self, nf, cell, h, p, layers=1):
        super().__init__()
        self.rnn = (nn.LSTM if cell == "LSTM" else nn.GRU)(nf, h, num_layers=layers, batch_first=True,
                                                            dropout=p if layers > 1 else 0.0)
        self.head = Head(h, p)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


class CNN(nn.Module):
    def __init__(self, nf, f, k, p, layers=2):
        super().__init__()
        # padding="same" keeps the window length for even kernels too (k = 2 in the BO space)
        conv = [nn.Conv1d(nf, f, k, padding="same"), nn.ReLU()]
        for _ in range(layers - 1):
            conv += [nn.Conv1d(f, f, k, padding="same"), nn.ReLU()]
        self.net = nn.Sequential(*conv, nn.AdaptiveAvgPool1d(4))
        self.last = nn.Linear(nf, f)
        self.head = Head(f * 4 + f, p)

    def forward(self, x):
        z = self.net(x.transpose(1, 2)).flatten(1)
        return self.head(torch.cat([z, self.last(x[:, -1])], 1))


class CNNLSTM(nn.Module):
    def __init__(self, nf, f, k, h, p, layers=1):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(nf, f, k, padding="same"), nn.ReLU())
        self.rnn = nn.LSTM(f, h, num_layers=layers, batch_first=True, dropout=p if layers > 1 else 0.0)
        self.head = Head(h, p)

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        o, _ = self.rnn(z)
        return self.head(o[:, -1])


class TCN(nn.Module):
    """Causal dilated convolutions (dilations 1,2,4,8) with residual connections."""
    def __init__(self, nf, f, k, p, n_blocks=4):
        super().__init__()
        self.inp = nn.Conv1d(nf, f, 1)
        self.blocks = nn.ModuleList()
        self.pads = []
        for d in [2 ** i for i in range(n_blocks)]:
            self.blocks.append(nn.Conv1d(f, f, k, dilation=d)); self.pads.append((k - 1) * d)
        self.head = Head(f, p)

    def forward(self, x):
        z = self.inp(x.transpose(1, 2))
        for conv, pad in zip(self.blocks, self.pads):
            z = z + torch.relu(conv(nn.functional.pad(z, (pad, 0))))
        return self.head(z[:, :, -1])


class BiLSTM(nn.Module):
    """Bidirectional LSTM over the 30-day input window (all inputs are observed by day t,
    so reading the window in both directions uses no future information)."""
    def __init__(self, nf, h, p):
        super().__init__()
        self.rnn = nn.LSTM(nf, h, batch_first=True, bidirectional=True)
        self.head = Head(2 * h, p)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


class AttentionLSTM(nn.Module):
    """LSTM with additive (Bahdanau-type) temporal attention over the window."""
    def __init__(self, nf, h, p):
        super().__init__()
        self.rnn = nn.LSTM(nf, h, batch_first=True)
        self.score = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        self.head = Head(2 * h, p)

    def forward(self, x):
        o, _ = self.rnn(x)
        a = torch.softmax(self.score(o), dim=1)                 # (n, W, 1)
        ctx = (a * o).sum(1)
        return self.head(torch.cat([ctx, o[:, -1]], 1))


class TransformerNet(nn.Module):
    """Small Transformer encoder (2 layers, 4 heads) with learned positional embedding."""
    def __init__(self, nf, d, p, W=config.WINDOW, layers=2, heads=4):
        super().__init__()
        self.inp = nn.Linear(nf, d)
        self.pos = nn.Parameter(torch.zeros(1, W, d))
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=p,
                                         batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = Head(d, p)

    def forward(self, x):
        z = self.inp(x) + self.pos[:, :x.shape[1]]
        z = self.enc(z)
        return self.head(z[:, -1])


def n_params(name, nf, hp=None):
    return int(sum(p.numel() for p in build(name, nf, hp).parameters()))


def hparams(hp=None):
    """config.TRAIN overridden by the tuned (Bayesian-optimised) values, if any."""
    c = dict(config.TRAIN)
    if hp:
        c.update(hp)
    return c


def build(name, nf, hp=None):
    """hp = None -> the fixed config.TRAIN architecture (identical to earlier runs).
    hp from Bayesian optimisation: hidden (also the conv filters), dropout, num_layers,
    kernel (conv models) and n_blocks (TCN) are taken from it."""
    c = hparams(hp)
    tuned = bool(hp)
    L = int(c.get("num_layers", 1))
    f = int(c["hidden"]) if tuned else c["filters"]
    if name == "BiLSTM":
        return BiLSTM(nf, c["hidden"], c["dropout"])
    if name == "Attention_LSTM":
        return AttentionLSTM(nf, c["hidden"], c["dropout"])
    if name == "Transformer":
        return TransformerNet(nf, 32, c["dropout"])
    if name in ("LSTM", "GRU", "GRU_SMonly"):
        return RNN(nf, "LSTM" if name == "LSTM" else "GRU", int(c["hidden"]), c["dropout"], L)
    if name == "CNN":
        return CNN(nf, f, int(c["kernel"]), c["dropout"], L + 1 if tuned else 2)
    if name == "CNN_LSTM":
        return CNNLSTM(nf, f, int(c["kernel"]), int(c["hidden"]), c["dropout"], L)
    if name == "TCN":
        return TCN(nf, f, int(c["kernel"]), c["dropout"], int(c.get("n_blocks", 4)))
    raise ValueError(name)


def train_predict(name, X, z, tr, va, seed, hp=None, epochs=None, patience=None, mc=True, report=None):
    """X: (n,W,F) scaled inputs; z: scaled training target; tr/va boolean masks.
    hp: tuned hyper-parameters (Bayesian optimisation) or None for config.TRAIN.
    report(epoch, val_mse): optional callback (used by Optuna pruning).
    Returns mean prediction (scaled) and MC-dropout std (scaled) for ALL rows, and n_epochs."""
    torch.manual_seed(seed); np.random.seed(seed)
    c = hparams(hp)
    n_ep = int(epochs or c["epochs"]); pat = int(patience or c["patience"]); bs = int(c["batch_size"])
    m = build(name, X.shape[2], hp).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=float(c["lr"]), weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    Xt = torch.tensor(X[tr], device=DEVICE); zt = torch.tensor(z[tr], dtype=torch.float32, device=DEVICE)
    Xv = torch.tensor(X[va], device=DEVICE); zv = torch.tensor(z[va], dtype=torch.float32, device=DEVICE)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, ep_run = np.inf, None, 0, 0
    history = []                     # (epoch, train MSE, validation MSE) -> learning curves
    t_start = time.time()
    for ep in range(n_ep):
        m.train(); ep_run = ep + 1
        perm = torch.randperm(len(Xt), generator=g)
        tl, nb = 0.0, 0
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = nn.functional.mse_loss(m(Xt[idx]), zt[idx])
            loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            tl = tl + loss.detach() * len(idx); nb += len(idx)
        m.eval()
        with torch.no_grad():
            vl = float(nn.functional.mse_loss(m(Xv), zv))
        history.append((ep + 1, float(tl) / max(nb, 1), vl))
        sched.step(vl)
        if vl < best - 1e-6:
            best, best_state, bad = vl, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
        if report is not None:
            report(ep, vl)
        if bad >= pat:
            break
    m.load_state_dict(best_state)
    m.history = history
    m.best_val = float(best)
    m.hp = dict(hp) if hp else None
    m.fit_seconds = time.time() - t_start
    if not mc:
        return None, None, ep_run, m
    Xa = torch.tensor(X, device=DEVICE)
    m.eval()
    with torch.no_grad():
        det = _batched(m, Xa)
    # MC dropout: dropout layers on, everything else in eval mode
    for mod in m.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()
    with torch.no_grad():
        mc = np.stack([_batched(m, Xa) for _ in range(config.MC_PASSES)])
    return det, mc.std(0), ep_run, m


def _batched(m, Xa, bs=4096):
    return np.concatenate([m(Xa[i:i + bs]).cpu().numpy() for i in range(0, len(Xa), bs)])


def permutation_group_importance(model, X, z, rows, groups, seed=0, repeats=3):
    """Permutation importance by channel GROUP on held-out rows (R1 minor 8):
    increase in scaled-target MSE when a group's channels are shuffled across samples."""
    rng = np.random.default_rng(seed)
    model.eval()
    base_X = torch.tensor(X[rows], device=DEVICE)
    with torch.no_grad():
        base = float(np.mean((_batched(model, base_X) - z[rows]) ** 2))
    out = {}
    for gname, idx in groups.items():
        inc = []
        for _ in range(repeats):
            Xp = X[rows].copy()
            perm = rng.permutation(len(Xp))
            Xp[:, :, idx] = Xp[perm][:, :, idx]
            with torch.no_grad():
                inc.append(float(np.mean((_batched(model, torch.tensor(Xp, device=DEVICE)) - z[rows]) ** 2)) - base)
        out[gname] = float(np.mean(inc))
    return base, out


def model_path(name, district, H):
    import os
    d = os.path.join(config.CACHE_DIR, "models"); os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{name}_{district}_H{H}.pt")


def save_model(model, name, district, H):
    torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "hp": getattr(model, "hp", None)}, model_path(name, district, H))


def load_model(name, nf, district, H):
    import os
    p = model_path(name, district, H)
    if not os.path.exists(p):
        return None
    ck = torch.load(p, map_location="cpu")
    if isinstance(ck, dict) and "state" in ck:       # v10 checkpoint (with tuned hp)
        m = build(name, nf, ck.get("hp")); m.load_state_dict(ck["state"]); m.hp = ck.get("hp")
    else:                                            # older checkpoint: plain state_dict
        m = build(name, nf); m.load_state_dict(ck)
    return m.to(DEVICE).eval()
