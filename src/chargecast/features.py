"""Feature engineering for session-level and site-hour models.

Every history feature is point-in-time correct: a past session only counts
once that car has already departed (its energy and stay are then known).
"""
import numpy as np
import pandas as pd

# Chronological splits. "recent" mimics deployment (train on everything up to 2020,
# test on the 2021 recovery); "precovid" is a stable-regime robustness check.
SPLITS = {
    "recent":   {"train_end": "2021-01-01", "val_end": "2021-05-01", "test_end": "2021-10-01"},
    "precovid": {"train_end": "2019-09-01", "val_end": "2019-12-01", "test_end": "2020-03-01"},
}
COVID_START = pd.Timestamp("2020-03-16")

SESSION_TARGETS = ["kwh", "dwell_h"]
SESSION_NUMERIC = [
    "arr_hour_sin", "arr_hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "is_weekend", "is_holiday", "is_winter_break", "covid_period",
    "temp_c", "precip_mm",
    "has_user", "has_inputs", "kwh_requested", "hours_available", "wh_per_mile",
    "user_n_prior", "user_mean_kwh", "user_mean_dwell", "user_std_kwh", "user_last_kwh",
    "user_last_dwell", "user_days_since_last", "user_mean_arr_hour",
    "site_occupancy", "site_sessions_prev7d", "site_kwh_prev7d",
]
SESSION_CATEGORICAL = ["site_id"]


def _cyc(x, period):
    return np.sin(2 * np.pi * x / period), np.cos(2 * np.pi * x / period)


def add_gap_flag(df, gaps, time_col, site_col="site_id"):
    flag = np.zeros(len(df), dtype=bool)
    for g in gaps.itertuples():
        d = df[time_col].dt.normalize()
        flag |= (df[site_col] == g.site_id).values & (d >= pd.Timestamp(g.gap_start)).values & (d <= pd.Timestamp(g.gap_end)).values
    return flag


def _user_history(s):
    """Expanding per-user stats as of each departure, merged onto arrivals (strictly earlier departures)."""
    hist = s[s["has_user"] & s["use_for_session_model"]].sort_values("departure").copy()
    g = hist.groupby("user_id")
    hist["user_n_prior"] = g.cumcount() + 1
    hist["cum_kwh"] = g["kwh"].cumsum()
    hist["cum_kwh2"] = (hist["kwh"] ** 2).groupby(hist["user_id"]).cumsum()
    hist["cum_dwell"] = g["dwell_h"].cumsum()
    arr_h = hist["arrival"].dt.hour + hist["arrival"].dt.minute / 60
    hist["cum_arr"] = arr_h.groupby(hist["user_id"]).cumsum()
    n = hist["user_n_prior"]
    hist["user_mean_kwh"] = hist["cum_kwh"] / n
    hist["user_std_kwh"] = np.sqrt(np.maximum(hist["cum_kwh2"] / n - hist["user_mean_kwh"] ** 2, 0))
    hist["user_mean_dwell"] = hist["cum_dwell"] / n
    hist["user_mean_arr_hour"] = hist["cum_arr"] / n
    hist["user_last_kwh"] = hist["kwh"]
    hist["user_last_dwell"] = hist["dwell_h"]
    hist["last_departure"] = hist["departure"]
    cols = ["user_id", "departure", "user_n_prior", "user_mean_kwh", "user_std_kwh", "user_mean_dwell",
            "user_mean_arr_hour", "user_last_kwh", "user_last_dwell", "last_departure"]
    hist = hist[cols].rename(columns={"departure": "hist_time"}).sort_values("hist_time")

    left = s[s["has_user"]][["session_id", "user_id", "arrival"]].sort_values("arrival")
    merged = pd.merge_asof(left, hist, left_on="arrival", right_on="hist_time", by="user_id",
                           allow_exact_matches=False, direction="backward")
    merged["user_days_since_last"] = (merged["arrival"] - merged["last_departure"]).dt.total_seconds() / 86400
    keep = ["session_id", "user_n_prior", "user_mean_kwh", "user_std_kwh", "user_mean_dwell",
            "user_mean_arr_hour", "user_last_kwh", "user_last_dwell", "user_days_since_last"]
    return merged[keep]


def _site_occupancy(s):
    """Number of cars plugged in at the same site at each arrival (known in real time)."""
    out = []
    for site, g in s.groupby("site_id"):
        ev = pd.concat([pd.DataFrame({"t": g["arrival"], "d": 1}),
                        pd.DataFrame({"t": g["departure"], "d": -1})]).sort_values(["t", "d"])
        ev["occ"] = ev["d"].cumsum()
        ev = ev.drop_duplicates("t", keep="last")[["t", "occ"]]
        a = g[["session_id", "arrival"]].sort_values("arrival")
        m = pd.merge_asof(a, ev, left_on="arrival", right_on="t", allow_exact_matches=False, direction="backward")
        out.append(m[["session_id"]].assign(site_occupancy=m["occ"].fillna(0).values))
    return pd.concat(out)


def _site_recent(s):
    """Sessions and kWh at the site over the previous 7 full days."""
    d = s.assign(date=s["arrival"].dt.normalize()).groupby(["site_id", "date"]).agg(n=("session_id", "size"), k=("kwh", "sum"))
    out = []
    for site, g in d.groupby(level=0):
        g = g.droplevel(0).asfreq("D", fill_value=0)
        r = pd.DataFrame({"site_sessions_prev7d": g["n"].rolling(7, min_periods=1).sum().shift(1),
                          "site_kwh_prev7d": g["k"].rolling(7, min_periods=1).sum().shift(1)})
        out.append(r.assign(site_id=site).reset_index())
    return pd.concat(out)


def build_session_features(con):
    s = con.execute("SELECT * FROM sessions_clean WHERE NOT kwh_unit_error").df()
    gaps = con.execute("SELECT * FROM data_gaps").df()
    cal = con.execute("SELECT date, is_holiday, is_winter_break FROM ref_calendar").df()
    wx = con.execute("SELECT site_id, ts_local, temp_c, precip_mm FROM weather_hourly").df()

    s = s.merge(_user_history(s), on="session_id", how="left")
    s = s.merge(_site_occupancy(s), on="session_id", how="left")
    s["date"] = s["arrival"].dt.normalize()
    s = s.merge(_site_recent(s), on=["site_id", "date"], how="left")
    s = s.merge(cal.assign(date=pd.to_datetime(cal["date"])), on="date", how="left")
    s["hour_ts"] = s["arrival"].dt.floor("h")
    s = s.merge(wx.rename(columns={"ts_local": "hour_ts"}), on=["site_id", "hour_ts"], how="left")

    arr_h = s["arrival"].dt.hour + s["arrival"].dt.minute / 60
    s["arr_hour"] = arr_h
    s["arr_hour_sin"], s["arr_hour_cos"] = _cyc(arr_h, 24)
    s["dow"] = s["arrival"].dt.dayofweek
    s["dow_sin"], s["dow_cos"] = _cyc(s["dow"], 7)
    s["month_sin"], s["month_cos"] = _cyc(s["arrival"].dt.month - 1, 12)
    s["is_weekend"] = (s["dow"] >= 5).astype(int)
    s["covid_period"] = (s["arrival"] >= COVID_START).astype(int)
    s["has_inputs"] = s["kwh_requested"].notna().astype(int)
    for c in ["has_user", "is_holiday", "is_winter_break"]:
        s[c] = s[c].fillna(False).astype(int)
    s["user_n_prior"] = s["user_n_prior"].fillna(0)
    s["in_data_gap"] = add_gap_flag(s, gaps, "arrival")
    s = s.drop(columns=["hour_ts", "date"]).sort_values("arrival").reset_index(drop=True)
    return s


def assign_split(ts, split="recent"):
    cfg = SPLITS[split]
    out = np.full(len(ts), "", dtype=object)
    out[ts < pd.Timestamp(cfg["train_end"])] = "train"
    out[(ts >= pd.Timestamp(cfg["train_end"])) & (ts < pd.Timestamp(cfg["val_end"]))] = "val"
    out[(ts >= pd.Timestamp(cfg["val_end"])) & (ts < pd.Timestamp(cfg["test_end"]))] = "test"
    return out


def build_site_hourly(con):
    """Hourly arrivals and kWh (by arrival hour) per site, with calendar, weather, and gap flags."""
    s = con.execute("SELECT site_id, arrival, kwh FROM sessions_clean WHERE NOT kwh_unit_error").df()
    gaps = con.execute("SELECT * FROM data_gaps").df()
    cal = con.execute("SELECT date, is_holiday, is_winter_break FROM ref_calendar").df()
    wx = con.execute("SELECT site_id, ts_local, temp_c, precip_mm FROM weather_hourly").df()
    s["ts"] = s["arrival"].dt.floor("h")
    agg = s.groupby(["site_id", "ts"]).agg(sessions=("kwh", "size"), kwh=("kwh", "sum")).reset_index()
    frames = []
    for site, g in agg.groupby("site_id"):
        idx = pd.date_range(g["ts"].min().normalize(), g["ts"].max().normalize() + pd.Timedelta(hours=23), freq="h")
        frames.append(g.set_index("ts").reindex(idx).assign(site_id=site).rename_axis("ts").reset_index())
    h = pd.concat(frames, ignore_index=True)
    h[["sessions", "kwh"]] = h[["sessions", "kwh"]].fillna(0)
    h["date"] = h["ts"].dt.normalize()
    h = h.merge(cal.assign(date=pd.to_datetime(cal["date"])), on="date", how="left")
    h = h.merge(wx.rename(columns={"ts_local": "ts"}), on=["site_id", "ts"], how="left")
    h["hour"] = h["ts"].dt.hour
    h["dow"] = h["ts"].dt.dayofweek
    h["is_weekend"] = (h["dow"] >= 5).astype(int)
    h["covid_period"] = (h["ts"] >= COVID_START).astype(int)
    for c in ["is_holiday", "is_winter_break"]:
        h[c] = h[c].fillna(False).astype(int)
    h["in_data_gap"] = add_gap_flag(h, gaps, "ts")
    h[["temp_c", "precip_mm"]] = h.groupby("site_id")[["temp_c", "precip_mm"]].transform(lambda x: x.interpolate().bfill().ffill())
    return h.drop(columns=["date"]).sort_values(["site_id", "ts"]).reset_index(drop=True)
