"""Load the saved site-demand LSTM and produce 24-hour kWh forecasts from DuckDB.

Feature construction mirrors the notebook (05 Site Demand Forecast) exactly.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import db

LOOKBACK, HORIZON = 168, 24
HIDDEN = {"recent": 32, "precovid": 64}          # best hidden size per split from notebook tuning
SCALE = {"recent": 2.849, "precovid": 1.530}     # validation bias-correction factors from notebook


class DemandLSTM(nn.Module):
    def __init__(self, n_past, n_fut, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.enc = nn.LSTM(n_past, hidden, layers, batch_first=True, dropout=dropout)
        self.fut = nn.Sequential(nn.Linear(n_fut, 16), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden + 16, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, xp, xf):
        _, (hn, _) = self.enc(xp)
        ctx = hn[-1].unsqueeze(1).expand(-1, xf.shape[1], -1)
        return self.head(torch.cat([ctx, self.fut(xf)], -1)).squeeze(-1)


@lru_cache(maxsize=1)
def load_hourly():
    con = db.connect(read_only=True)
    h = con.execute("SELECT * FROM site_hourly ORDER BY site_id, ts").df()
    con.close()
    h["log_kwh"] = np.log1p(h["kwh"])
    h["log_sess"] = np.log1p(h["sessions"])
    h["hour_sin"], h["hour_cos"] = np.sin(2 * np.pi * h["hour"] / 24), np.cos(2 * np.pi * h["hour"] / 24)
    h["dow_sin"], h["dow_cos"] = np.sin(2 * np.pi * h["dow"] / 7), np.cos(2 * np.pi * h["dow"] / 7)
    h["temp_z"] = (h["temp_c"] - h["temp_c"].mean()) / h["temp_c"].std()
    h["precip_l"] = np.log1p(h["precip_mm"])
    h["gap"] = h["in_data_gap"].astype(int)
    sites = sorted(h["site_id"].unique())
    for s in sites:
        h[f"site_{s}"] = (h["site_id"] == s).astype(int)
    return h, sites


def feature_cols(sites):
    known = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday",
             "is_winter_break", "covid_period", "temp_z", "precip_l"] + [f"site_{s}" for s in sites]
    past = ["log_kwh", "log_sess", "gap"] + known
    return past, known


@lru_cache(maxsize=2)
def load_model(split):
    h, sites = load_hourly()
    past, known = feature_cols(sites)
    model = DemandLSTM(len(past), len(known), HIDDEN[split])
    state = torch.load(db.MODEL_DIR / f"lstm_{split}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def site_list():
    h, sites = load_hourly()
    return sites


def date_range(site):
    h, _ = load_hourly()
    g = h[h["site_id"] == site]
    return g["ts"].min().date(), g["ts"].max().date()


def typical_day(site, dayofweek):
    """Average kWh per hour on past weekdays of this kind (before COVID). Not a model forecast.

    dayofweek: 0 = Monday ... 6 = Sunday.
    """
    h, _ = load_hourly()
    g = h[(h["site_id"] == site) & (h["ts"] < pd.Timestamp("2020-03-16")) &
          (~h["in_data_gap"]) & (h["dow"] == dayofweek)]
    prof = g.groupby("hour")["kwh"].mean().reindex(range(24)).fillna(0)
    return pd.DataFrame({"hour": [f"{hr:02d}:00" for hr in range(24)],
                         "typical_kwh": np.round(prof.to_numpy(), 2)})


def forecast(site, day, split="recent"):
    """24 hourly kWh forecasts for one site, issued at midnight of `day`.

    Uses the recorded weather for that day as the known future input, because the
    historical weather table is the only weather data available here.
    """
    h, sites = load_hourly()
    past, known = feature_cols(sites)
    g = h[h["site_id"] == site].reset_index(drop=True)
    origin = pd.Timestamp(day)
    idx = g.index[g["ts"] == origin]
    if len(idx) == 0:
        start, end = date_range(site)
        raise ValueError(f"No model forecast for {site} on {day}. Its data runs from {start} to {end}.")
    t = int(idx[0])
    if t < LOOKBACK or t + HORIZON > len(g):
        raise ValueError(f"Not enough history or future data for {site} on {day}.")
    window = g.iloc[t:t + HORIZON]
    if g.iloc[t - LOOKBACK:t + HORIZON]["in_data_gap"].any():
        raise ValueError(f"{site} has a data gap around {day}, so no forecast is made for that day.")

    xp = torch.tensor(g[past].iloc[t - LOOKBACK:t].to_numpy(np.float32)[None])
    xf = torch.tensor(g[known].iloc[t:t + HORIZON].to_numpy(np.float32)[None])
    with torch.no_grad():
        z = load_model(split)(xp, xf).numpy()[0]
    pred = np.clip(np.expm1(z), 0, None) * SCALE[split]
    return pd.DataFrame({
        "hour": window["ts"].dt.strftime("%H:00").to_numpy(),
        "predicted_kwh": np.round(pred, 2),
        "actual_kwh": np.round(window["kwh"].to_numpy(), 2),
    })
