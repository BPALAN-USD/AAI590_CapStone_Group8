"""Session-level models: predict energy (kWh) and stay time (hours) at plug-in.

Models: simple baselines, Ridge regression, XGBoost (traditional ML) and a
multi-task PyTorch MLP trained from scratch (deep learning).
"""
import copy
import itertools

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import SESSION_CATEGORICAL, SESSION_NUMERIC
from .metrics import regression_metrics

SEED = 590
# kWh is right-skewed, so models learn log1p(kWh); stay time is modeled on its own scale.
TARGET_TRANSFORM = {"kwh": (np.log1p, np.expm1), "dwell_h": (lambda x: x, lambda x: x)}


def load_split(con, split="recent"):
    df = con.execute(f"""
        SELECT * FROM session_features
        WHERE use_for_session_model AND NOT in_data_gap AND split_{split} IN ('train', 'val', 'test')
        ORDER BY arrival
    """).df()
    df["split"] = df[f"split_{split}"]
    return {k: df[df["split"] == k].reset_index(drop=True) for k in ("train", "val", "test")}


# ---------- baselines ----------
def baseline_predictions(train, df, target):
    """Global median, site median, and the driver's own past average (fallback: site median)."""
    site_med = train.groupby("site_id")[target].median()
    hist_col = {"kwh": "user_mean_kwh", "dwell_h": "user_mean_dwell"}[target]
    out = pd.DataFrame(index=df.index)
    out["global_median"] = train[target].median()
    out["site_median"] = df["site_id"].map(site_med).fillna(train[target].median())
    out["driver_history"] = df[hist_col].fillna(out["site_median"])
    return out


# ---------- shared preprocessing for linear and neural models ----------
def make_preprocessor():
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, SESSION_NUMERIC), ("cat", cat, SESSION_CATEGORICAL)])


def fit_ridge(train, target, alpha=1.0):
    fwd, _ = TARGET_TRANSFORM[target]
    model = make_pipeline(make_preprocessor(), Ridge(alpha=alpha))
    model.fit(train[SESSION_NUMERIC + SESSION_CATEGORICAL], fwd(train[target]))
    return model


def predict_ridge(model, df, target):
    _, inv = TARGET_TRANSFORM[target]
    return np.clip(inv(model.predict(df[SESSION_NUMERIC + SESSION_CATEGORICAL])), 0, None)


# ---------- XGBoost ----------
def _xgb_matrix(df):
    X = df[SESSION_NUMERIC].copy()
    for site in ("caltech", "jpl", "office001"):
        X[f"site_{site}"] = (df["site_id"] == site).astype(int)
    return X


XGB_GRID = {"max_depth": [4, 6, 8], "min_child_weight": [1, 10], "learning_rate": [0.05]}


def tune_xgb(train, val, target, grid=XGB_GRID):
    """Small grid search; each config uses early stopping on the validation set."""
    fwd, inv = TARGET_TRANSFORM[target]
    Xtr, Xva = _xgb_matrix(train), _xgb_matrix(val)
    ytr, yva = fwd(train[target]), fwd(val[target])
    results, best = [], None
    for vals in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), vals))
        model = xgb.XGBRegressor(n_estimators=3000, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                 early_stopping_rounds=100, eval_metric="mae", random_state=SEED, n_jobs=-1, **params)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        mae = regression_metrics(val[target], np.clip(inv(model.predict(Xva)), 0, None))["MAE"]
        results.append({**params, "best_iteration": model.best_iteration, "val_MAE": mae})
        if best is None or mae < best[0]:
            best = (mae, model)
    return best[1], pd.DataFrame(results).sort_values("val_MAE")


def predict_xgb(model, df, target):
    _, inv = TARGET_TRANSFORM[target]
    return np.clip(inv(model.predict(_xgb_matrix(df))), 0, None)


def xgb_shap_importance(model, df):
    """Mean |SHAP| per feature using XGBoost's built-in TreeSHAP (pred_contribs)."""
    X = _xgb_matrix(df)
    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    return pd.Series(np.abs(contribs).mean(axis=0), index=X.columns).sort_values(ascending=False)


# ---------- PyTorch multi-task MLP ----------
class SessionMLP(torch.nn.Module):
    """Shared trunk with one output head per target (kWh and stay time)."""

    def __init__(self, n_in, hidden=(256, 128, 64), dropout=0.2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            d = h
        self.trunk = torch.nn.Sequential(*layers)
        self.head_kwh = torch.nn.Linear(d, 1)
        self.head_dwell = torch.nn.Linear(d, 1)

    def forward(self, x):
        z = self.trunk(x)
        return torch.cat([self.head_kwh(z), self.head_dwell(z)], dim=1)


class MLPModel:
    """Wraps preprocessing, target scaling, training with early stopping, and prediction."""
    TARGETS = ["kwh", "dwell_h"]

    def __init__(self, hidden=(256, 128, 64), dropout=0.2, lr=1e-3, weight_decay=1e-4,
                 batch_size=512, max_epochs=150, patience=12, seed=SEED):
        self.cfg = dict(hidden=hidden, dropout=dropout, lr=lr, weight_decay=weight_decay,
                        batch_size=batch_size, max_epochs=max_epochs, patience=patience)
        self.seed = seed

    def _targets(self, df):
        y = np.column_stack([TARGET_TRANSFORM[t][0](df[t].values) for t in self.TARGETS])
        return (y - self.y_mean) / self.y_std

    def fit(self, train, val):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.pre = make_preprocessor().fit(train[SESSION_NUMERIC + SESSION_CATEGORICAL])
        Xtr = torch.tensor(self.pre.transform(train[SESSION_NUMERIC + SESSION_CATEGORICAL]), dtype=torch.float32)
        Xva = torch.tensor(self.pre.transform(val[SESSION_NUMERIC + SESSION_CATEGORICAL]), dtype=torch.float32)
        raw = np.column_stack([TARGET_TRANSFORM[t][0](train[t].values) for t in self.TARGETS])
        self.y_mean, self.y_std = raw.mean(0), raw.std(0)
        ytr = torch.tensor(self._targets(train), dtype=torch.float32)

        self.net = SessionMLP(Xtr.shape[1], self.cfg["hidden"], self.cfg["dropout"])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
        loss_fn = torch.nn.SmoothL1Loss()
        best, best_state, bad, self.history = np.inf, None, 0, []
        for epoch in range(self.cfg["max_epochs"]):
            self.net.train()
            perm = torch.randperm(len(Xtr))
            total = 0.0
            for i in range(0, len(Xtr), self.cfg["batch_size"]):
                idx = perm[i:i + self.cfg["batch_size"]]
                opt.zero_grad()
                loss = loss_fn(self.net(Xtr[idx]), ytr[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            val_pred = self._predict_tensor(Xva)
            val_mae = np.mean([regression_metrics(val[t], val_pred[:, j])["MAE"] / val[t].mean()
                               for j, t in enumerate(self.TARGETS)])   # scale-free average of both targets
            sched.step(val_mae)
            self.history.append({"epoch": epoch, "train_loss": total / len(Xtr), "val_rel_MAE": val_mae})
            if val_mae < best - 1e-4:
                best, best_state, bad = val_mae, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.cfg["patience"]:
                    break
        self.net.load_state_dict(best_state)
        self.best_val_rel_mae = best
        return self

    def _predict_tensor(self, X):
        self.net.eval()
        with torch.no_grad():
            z = self.net(X).numpy() * self.y_std + self.y_mean
        out = np.column_stack([TARGET_TRANSFORM[t][1](z[:, j]) for j, t in enumerate(self.TARGETS)])
        return np.clip(out, 0, None)

    def predict(self, df):
        X = torch.tensor(self.pre.transform(df[SESSION_NUMERIC + SESSION_CATEGORICAL]), dtype=torch.float32)
        p = self._predict_tensor(X)
        return {t: p[:, j] for j, t in enumerate(self.TARGETS)}


MLP_GRID = [
    {"hidden": (128, 64), "dropout": 0.1, "lr": 1e-3},
    {"hidden": (256, 128, 64), "dropout": 0.2, "lr": 1e-3},
    {"hidden": (256, 128, 64), "dropout": 0.3, "lr": 5e-4},
    {"hidden": (512, 256, 128), "dropout": 0.3, "lr": 5e-4},
]


def tune_mlp(train, val, grid=MLP_GRID):
    results, best = [], None
    for cfg in grid:
        m = MLPModel(**cfg).fit(train, val)
        p = m.predict(val)
        row = {**{k: str(v) for k, v in cfg.items()}, "epochs": len(m.history),
               "val_MAE_kwh": regression_metrics(val["kwh"], p["kwh"])["MAE"],
               "val_MAE_dwell": regression_metrics(val["dwell_h"], p["dwell_h"])["MAE"],
               "val_rel_MAE": m.best_val_rel_mae}
        results.append(row)
        if best is None or m.best_val_rel_mae < best.best_val_rel_mae:
            best = m
    return best, pd.DataFrame(results).sort_values("val_rel_MAE")
