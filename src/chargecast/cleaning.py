"""Data cleaning: raw ACN-format sessions -> sessions_clean.

Rules are written once in SQL and work for both the real ACN table and the
synthetic table (which also contains local timestamps without a zone and
malformed JSON).
"""
from .db import SITE_TZ

GMT_FMT = "%a, %d %b %Y %H:%M:%S GMT"
LOCAL_FMT = "%Y-%m-%d %H:%M:%S"
L2_KW = 6.6                  # level-2 charger limit
FAST_KW_THRESHOLD = 15.0     # stations whose median power exceeds this are DC fast chargers
MAX_STAY_H = 24.0
MIN_GAP_DAYS = 10            # a run of this many days with no sessions is treated as a data outage


def _ts(col):
    """Parse a GMT string to local naive time; fall back to local strings with no zone."""
    return f"""coalesce(
        (try_strptime({col}, '{GMT_FMT}') AT TIME ZONE 'UTC') AT TIME ZONE '{SITE_TZ}',
        try_strptime({col}, '{LOCAL_FMT}'))"""


def build_data_gaps(con, source_table="raw_sessions_acn"):
    """Find long runs of days with no sessions at a site (collection outages, not real demand)."""
    con.execute(f"""
        CREATE OR REPLACE TABLE data_gaps AS
        WITH d AS (
            SELECT DISTINCT site_id, ({_ts('connectionTime')})::DATE AS dt
            FROM {source_table}),
        g AS (
            SELECT site_id, dt, lag(dt) OVER (PARTITION BY site_id ORDER BY dt) AS prev_dt FROM d)
        SELECT site_id, prev_dt + 1 AS gap_start, dt - 1 AS gap_end, date_diff('day', prev_dt, dt) - 1 AS gap_days
        FROM g WHERE date_diff('day', prev_dt, dt) - 1 >= {MIN_GAP_DAYS}
        ORDER BY site_id, gap_start
    """)
    return con.execute("SELECT * FROM data_gaps").df()


def build_sessions_clean(con, source_table="raw_sessions_acn", out_table="sessions_clean"):
    """Create the cleaned session table and return a step-by-step row log."""
    log = []
    n_raw = con.execute(f"SELECT count(*) FROM {source_table}").fetchone()[0]
    log.append(("raw rows", n_raw))

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _s AS
        SELECT *, {_ts('connectionTime')} AS conn_local, {_ts('disconnectTime')} AS disc_local,
               {_ts('doneChargingTime')} AS done_raw
        FROM {source_table}
        QUALIFY row_number() OVER (PARTITION BY sessionID ORDER BY connectionTime) = 1
    """)
    log.append(("after removing duplicate sessionIDs", con.execute("SELECT count(*) FROM _s").fetchone()[0]))

    con.execute("""
        DELETE FROM _s WHERE conn_local IS NULL OR disc_local IS NULL OR disc_local <= conn_local
                          OR kWhDelivered IS NULL OR kWhDelivered < 0
    """)
    log.append(("after removing unparseable / non-positive durations", con.execute("SELECT count(*) FROM _s").fetchone()[0]))

    # Station power class: DC fast chargers deliver far more than a 6.6 kW level-2 port.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _station AS
        SELECT stationID,
               median(kWhDelivered / nullif(date_diff('minute', conn_local, coalesce(least(done_raw, disc_local), disc_local)) / 60.0, 0)) AS med_kw
        FROM _s WHERE kWhDelivered > 0.5 GROUP BY ALL
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE {out_table} AS
        WITH b AS (
            SELECT s.*,
                   coalesce(st.med_kw, 0) > {FAST_KW_THRESHOLD} AS is_fast_charger,
                   CASE WHEN done_raw < conn_local THEN NULL
                        WHEN done_raw > disc_local THEN disc_local
                        ELSE done_raw END AS done_local,
                   done_raw > disc_local AS done_capped,
                   json_valid(userInputs) AS inputs_valid
            FROM _s s LEFT JOIN _station st USING (stationID))
        SELECT
            sessionID AS session_id, site_id, stationID AS station_id, clusterID AS cluster_id,
            userID AS user_id, userID IS NOT NULL AS has_user,
            conn_local AS arrival, disc_local AS departure, done_local AS done_charging,
            kWhDelivered AS kwh,
            date_diff('second', conn_local, disc_local) / 3600.0 AS dwell_h,
            date_diff('second', conn_local, done_local) / 3600.0 AS charge_h,
            date_diff('second', done_local, disc_local) / 3600.0 AS idle_h,
            is_fast_charger,
            CASE WHEN inputs_valid THEN try_cast(json_extract(userInputs, '$[0].kWhRequested') AS DOUBLE) END AS kwh_requested,
            CASE WHEN inputs_valid THEN try_cast(json_extract(userInputs, '$[0].minutesAvailable') AS DOUBLE) / 60.0 END AS hours_available,
            CASE WHEN inputs_valid THEN try_cast(json_extract(userInputs, '$[0].WhPerMile') AS DOUBLE) END AS wh_per_mile,
            CASE WHEN inputs_valid THEN json_array_length(userInputs) END AS n_input_updates,
            userInputs IS NOT NULL AND NOT coalesce(inputs_valid, FALSE) AS inputs_malformed,
            coalesce(done_capped, FALSE) AS done_capped,
            done_local IS NULL AS done_missing,
            kWhDelivered = 0 AS zero_kwh,
            kWhDelivered > 150 AS kwh_unit_error,
            NOT is_fast_charger AND kWhDelivered > {L2_KW} * 1.05 * date_diff('second', conn_local, disc_local) / 3600.0 + 1
                AS over_physical,
            date_diff('second', conn_local, disc_local) / 3600.0 > {MAX_STAY_H} AS long_stay
        FROM b
    """)
    con.execute(f"""
        ALTER TABLE {out_table} ADD COLUMN use_for_session_model BOOLEAN;
        UPDATE {out_table} SET use_for_session_model =
            NOT zero_kwh AND NOT kwh_unit_error AND NOT over_physical AND NOT long_stay AND NOT is_fast_charger;
    """)
    n_clean = con.execute(f"SELECT count(*) FROM {out_table}").fetchone()[0]
    n_model = con.execute(f"SELECT count(*) FROM {out_table} WHERE use_for_session_model").fetchone()[0]
    log.append((f"rows in {out_table}", n_clean))
    log.append(("rows usable for session models", n_model))
    return log


def issue_summary(con, table="sessions_clean"):
    return con.execute(f"""
        SELECT site_id, count(*) AS sessions,
               sum((NOT has_user)::INT) AS no_user,
               sum(done_missing::INT) AS done_missing,
               sum(done_capped::INT) AS done_capped,
               sum(zero_kwh::INT) AS zero_kwh,
               sum(long_stay::INT) AS long_stay,
               sum(is_fast_charger::INT) AS fast_charger,
               sum(over_physical::INT) AS over_physical,
               sum(inputs_malformed::INT) AS inputs_malformed,
               sum(use_for_session_model::INT) AS usable
        FROM {table} GROUP BY ALL ORDER BY site_id
    """).df()
