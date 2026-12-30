"""Intraday level-crossing alerts: run every ~15 min (GitHub Actions, triggered
by cron-job.org). Each run scans the 5-minute bars completed since the previous
run, records new crossings in the alert history and sends one Telegram message.

    python check_alerts.py --dry-run   # print what would be alerted; no writes, no push
    python check_alerts.py             # record + notify

Environment: MOTHERDUCK_TOKEN (and optionally DB_NAME), TELEGRAM_BOT_TOKEN and
TELEGRAM_CHAT_ID. Locally they come from .env.

Per ticker, the state table holds the last processed bar and its close. A run
compares against that, not against "15 minutes ago", so delayed or skipped runs
never lose a crossing; the first run at 07:00 picks up the whole Asian session.
A level alerts at most once per Berlin calendar day (re-armed when its price
is edited). Events are written before notifying; any not yet notified are
retried on the next run.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
import yfinance as yf

from config import TBL_STOCK_LEVELS, TBL_LEVEL_ALERT_EVENTS, TBL_LEVEL_ALERT_STATE
from levels_core import scan_crossings, ensure_alert_schema
from populate_names import connect

BAR_MINUTES = 5
LOCAL_TZ = ZoneInfo("Europe/Berlin")
RETRY_WINDOW = timedelta(days=2)   # un-notified events older than this are not pushed


def _utc_naive(ts) -> datetime:
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.tz_localize(None).to_pydatetime()


def load_levels(conn) -> dict[str, list[dict]]:
    rows = conn.execute(
        f"SELECT ticker, id, price, level_type, note FROM {TBL_STOCK_LEVELS} ORDER BY ticker, price"
    ).fetchall()
    out: dict[str, list[dict]] = {}
    for t, lid, price, typ, note in rows:
        out.setdefault(t, []).append(
            {"id": lid, "price": float(price), "level_type": typ, "note": note or ""})
    return out


def load_state(conn) -> dict[str, tuple[datetime, float]]:
    return {t: (ts, float(c)) for t, ts, c in conn.execute(
        f"SELECT ticker, last_bar_at, last_close FROM {TBL_LEVEL_ALERT_STATE}").fetchall()}


def fetch_bars(tickers: list[str], period: str) -> dict[str, pd.DataFrame]:
    """5-minute UNADJUSTED bars per ticker, index in naive UTC."""
    data = yf.download(tickers, period=period, interval=f"{BAR_MINUTES}m", group_by="ticker",
                       auto_adjust=False, progress=False, threads=True)
    if data is None or data.empty:
        return {}
    idx = data.index
    data.index = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).tz_localize(None)
    multi = isinstance(data.columns, pd.MultiIndex)
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            sub = (data[t] if multi else data)[["High", "Low", "Close"]].dropna()
        except KeyError:
            continue
        if not sub.empty:
            out[t] = sub.sort_index()
    return out


def detect(levels_map, state, bars_map, now_utc: datetime):
    """Returns (candidate events, new state rows, tickers initialised)."""
    events, new_state, initialised = [], {}, []
    cutoff = now_utc - timedelta(minutes=BAR_MINUTES)   # bars starting after this are still open
    for t, lvls in levels_map.items():
        bars = bars_map.get(t)
        if bars is None:
            continue
        done = bars[bars.index <= cutoff]
        if t not in state:
            if not done.empty:   # first sighting: remember the position, don't alert on history
                new_state[t] = (done.index[-1].to_pydatetime(), float(done["Close"].iloc[-1]))
                initialised.append(t)
            continue
        last_at, last_close = state[t]
        new = done[done.index > pd.Timestamp(last_at)]
        if new.empty:
            continue
        for c in scan_crossings(lvls, new, last_close):
            lv = c["level"]
            events.append({
                "level_id": lv["id"], "ticker": t, "level_price": float(lv["price"]),
                "level_type": lv["level_type"], "level_note": lv["note"],
                "direction": c["direction"], "crossed_at": c["ts"].to_pydatetime(),
                "ref_price": c["ref"], "bar_low": c["low"], "bar_high": c["high"],
                "bar_close": c["close"],
            })
        new_state[t] = (new.index[-1].to_pydatetime(), float(new["Close"].iloc[-1]))
    return events, new_state, initialised


def _local_day(ts_utc: datetime):
    return ts_utc.replace(tzinfo=timezone.utc).astimezone(LOCAL_TZ).date()


def dedupe(conn, events: list[dict]) -> list[dict]:
    """Drop crossings of a level (at its current price) already recorded that day."""
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=3)
    try:
        rows = conn.execute(
            f"SELECT level_id, level_price, crossed_at FROM {TBL_LEVEL_ALERT_EVENTS} "
            "WHERE crossed_at >= ?", [since]).fetchall()
    except duckdb.CatalogException:   # dry run before the tables exist
        rows = []
    seen = {(lid, round(p, 6), _local_day(ts)) for lid, p, ts in rows}
    out = []
    for e in sorted(events, key=lambda e: e["crossed_at"]):
        k = (e["level_id"], round(e["level_price"], 6), _local_day(e["crossed_at"]))
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out


def save(conn, events: list[dict], new_state: dict, now_utc: datetime) -> None:
    conn.execute("BEGIN TRANSACTION")
    try:
        for e in events:
            conn.execute(
                f"INSERT INTO {TBL_LEVEL_ALERT_EVENTS} (level_id, ticker, level_price, level_type, "
                "level_note, direction, crossed_at, ref_price, bar_low, bar_high, bar_close, detected_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [e["level_id"], e["ticker"], e["level_price"], e["level_type"], e["level_note"] or None,
                 e["direction"], e["crossed_at"], e["ref_price"], e["bar_low"], e["bar_high"],
                 e["bar_close"], now_utc],
            )
        for t, (at, close) in new_state.items():
            conn.execute(
                f"INSERT INTO {TBL_LEVEL_ALERT_STATE} (ticker, last_bar_at, last_close, updated_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT (ticker) DO UPDATE SET "
                "last_bar_at = excluded.last_bar_at, last_close = excluded.last_close, "
                "updated_at = excluded.updated_at",
                [t, at, close, now_utc],
            )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def format_message(events: list[dict]) -> tuple[str, str]:
    title = (f"{events[0]['ticker']} crossed {events[0]['level_type']} {events[0]['level_price']:g}"
             if len(events) == 1 else f"{len(events)} level crossings")
    lines = []
    for e in sorted(events, key=lambda e: e["crossed_at"]):
        when = e["crossed_at"].replace(tzinfo=timezone.utc).astimezone(LOCAL_TZ)
        arrow = "▲" if e["direction"] == "up" else "▼"
        line = (f"{arrow} {e['ticker']} {e['level_type']} {e['level_price']:g} "
                f"({when:%a %H:%M}, close {e['bar_close']:.2f})")
        if e.get("level_note"):
            line += f" · {e['level_note']}"
        lines.append(line)
    return title, "\n".join(lines)


TELEGRAM_LIMIT = 4096   # max characters per message


def notify(title: str, message: str) -> None:
    """Send one Telegram message; raises on failure so events stay pending."""
    text = f"<b>{html.escape(title)}</b>\n{html.escape(message)}"
    if len(text) > TELEGRAM_LIMIT:
        text = text[: TELEGRAM_LIMIT - 1].rsplit("\n", 1)[0] + "\n…"
    payload = {"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": text,
               "parse_mode": "HTML", "disable_web_page_preview": True}
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        resp.read()


def pending_events(conn, now_utc: datetime) -> list[dict]:
    cols = ["id", "ticker", "level_price", "level_type", "level_note", "direction",
            "crossed_at", "bar_close"]
    rows = conn.execute(
        f"SELECT {', '.join(cols)} FROM {TBL_LEVEL_ALERT_EVENTS} "
        "WHERE notified_at IS NULL AND detected_at >= ? ORDER BY crossed_at",
        [now_utc - RETRY_WINDOW]).fetchall()
    return [dict(zip(cols, r)) for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="print only; no DB writes, no push")
    ap.add_argument("--since", type=float, metavar="HOURS",
                    help="with --dry-run: ignore the stored state and scan the last HOURS")
    args = ap.parse_args()
    if args.since and not args.dry_run:
        ap.error("--since is only allowed together with --dry-run")

    conn = connect()
    if not args.dry_run:
        ensure_alert_schema(conn)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    levels_map = load_levels(conn)
    if not levels_map:
        print("No levels recorded — nothing to check.")
        return 0
    try:
        state = load_state(conn)
    except duckdb.CatalogException:   # dry run before the tables exist
        state = {}
    oldest = min((at for at, _ in state.values()), default=now_utc)
    if args.since:
        oldest = now_utc - timedelta(hours=args.since)
    period = "5d" if now_utc - oldest < timedelta(days=4) else "1mo"
    bars_map = fetch_bars(sorted(levels_map), period)
    missing = sorted(set(levels_map) - set(bars_map))
    if args.since:
        # Replay: pretend each ticker was last checked at the last bar before the window.
        state = {}
        for t, b in bars_map.items():
            before = b[b.index <= pd.Timestamp(oldest)]
            if not before.empty:
                state[t] = (before.index[-1].to_pydatetime(), float(before["Close"].iloc[-1]))

    events, new_state, initialised = detect(levels_map, state, bars_map, now_utc)
    events = dedupe(conn, events)
    print(f"{now_utc:%Y-%m-%d %H:%M} UTC · {len(levels_map)} tickers · {len(events)} new crossing(s)"
          + (f" · first sighting (no alerts): {', '.join(initialised)}" if initialised else "")
          + (f" · no data: {', '.join(missing)}" if missing else ""))
    if events:
        print("\n".join("  " + ln for ln in format_message(events)[1].splitlines()))

    if args.dry_run:
        print("Dry run — nothing written, nothing sent.")
        return 0

    save(conn, events, new_state, now_utc)

    pending = pending_events(conn, now_utc)
    if not pending:
        return 0
    if not (os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID")):
        print(f"TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set — {len(pending)} event(s) left un-notified.")
        return 0
    notify(*format_message(pending))
    conn.execute(
        f"UPDATE {TBL_LEVEL_ALERT_EVENTS} SET notified_at = ? WHERE id IN "
        f"({', '.join('?' * len(pending))})", [now_utc, *[e["id"] for e in pending]])
    print(f"Notified {len(pending)} event(s) via Telegram.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
