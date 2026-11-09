"""Regression metrics shared by all models."""
import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "R2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "n": len(y_true),
    }


def metrics_table(df, y_col, pred_cols, group_col=None):
    """One row per model (and per group if given)."""
    rows = []
    groups = [(None, df)] if group_col is None else df.groupby(group_col)
    for g, d in groups:
        for p in pred_cols:
            m = regression_metrics(d[y_col], d[p])
            m["model"] = p
            if group_col is not None:
                m[group_col] = g
            rows.append(m)
    out = pd.DataFrame(rows)
    cols = ([group_col] if group_col else []) + ["model", "MAE", "RMSE", "R2", "n"]
    return out[cols]
