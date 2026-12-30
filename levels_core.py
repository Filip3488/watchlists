"""Level-crossing logic and alert schema shared by the Streamlit app and
check_alerts.py. No Streamlit import, so it runs in GitHub Actions too.

Crossing rule: a level L is crossed in a bar when it lies within the reach of
the move into that bar, i.e. between the previous close and the bar's own
high/low:  min(prev_close, low) <= L <= max(prev_close, high).
This catches close-to-close crossings, wicks that reverted, and gaps.
"""
from __future__ import annotations

import math

import pandas as pd

from config import (
    TBL_LEVEL_ALERT_EVENTS, TBL_LEVEL_ALERT_STATE, SEQ_LEVEL_ALERT_EVENTS,
)


def scan_crossings(levels: list[dict], bars: pd.DataFrame, ref_price: float | None) -> list[dict]:
    """Crossings of ``levels`` across ``bars`` (High/Low/Close, sorted index).
    ``ref_price`` is the close before the first bar; each later bar uses the
    previous bar's close. Returns one dict per (level, bar) hit."""
    out: list[dict] = []
    pc = ref_price
    for ts, hi, lo, cl in zip(bars.index, bars["High"], bars["Low"], bars["Close"]):
        hi, lo, cl = float(hi), float(lo), float(cl)
        if any(math.isnan(v) for v in (hi, lo, cl)):
            continue
        if pc is not None and not math.isnan(pc):
            for lv in levels:
                L = float(lv["price"])
                if min(pc, lo) <= L <= max(pc, hi):
                    if pc < L:
                        direction = "up"
                    elif pc > L:
                        direction = "down"
                    else:
                        direction = "up" if cl >= L else "down"
                    out.append({
                        "level": lv, "ts": ts, "direction": direction,
                        "ref": pc, "low": lo, "high": hi, "close": cl,
                    })
        pc = cl
    return out


def ensure_alert_schema(conn) -> None:
    """Create the alert history/state tables if missing (idempotent)."""
    conn.execute(f"CREATE SEQUENCE IF NOT EXISTS {SEQ_LEVEL_ALERT_EVENTS} START 1")
    # Timestamps are naive UTC. Level price/type/note are copied at detection
    # time so the history stays readable after a level is edited or deleted.
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TBL_LEVEL_ALERT_EVENTS} (
            id           INTEGER PRIMARY KEY DEFAULT nextval('{SEQ_LEVEL_ALERT_EVENTS}'),
            level_id     INTEGER   NOT NULL,
            ticker       TEXT      NOT NULL,
            level_price  DOUBLE    NOT NULL,
            level_type   TEXT,
            level_note   TEXT,
            direction    TEXT      NOT NULL,
            crossed_at   TIMESTAMP NOT NULL,
            ref_price    DOUBLE,
            bar_low      DOUBLE,
            bar_high     DOUBLE,
            bar_close    DOUBLE,
            detected_at  TIMESTAMP NOT NULL,
            notified_at  TIMESTAMP,
            dismissed_at TIMESTAMP
        )
    """)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TBL_LEVEL_ALERT_STATE} (
            ticker      TEXT PRIMARY KEY,
            last_bar_at TIMESTAMP NOT NULL,
            last_close  DOUBLE    NOT NULL,
            updated_at  TIMESTAMP NOT NULL
        )
    """)
