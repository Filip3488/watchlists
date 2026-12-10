"""
prices.py — Streamlit-free price access for Yahoo Finance.

Pure data layer: depends only on ``pandas`` and ``yfinance`` (no Streamlit, no
app state). Reusable from any script — notably a DB populator. ``core.py`` builds
its cached ``_fetch_perf_history`` on top of ``download_closes`` here.
"""
from __future__ import annotations

import time

import pandas as pd
import yfinance as yf


# Column order for the flattened, DB-ready frame.
PRICE_DF_COLS = ("ticker", "date", "price", "price_type")


def download_closes(
    tickers: tuple[str, ...] | list[str],
    period: str = "20y",
    interval: str = "1d",
    auto_adjust: bool = True,
    threads: bool | int = True,
) -> dict[str, pd.Series]:
    """Download close prices from Yahoo in one batched call.

    Returns a ``{ticker: close-price Series}`` dict. Tickers with no data are
    silently omitted. Each Series is indexed by date (DatetimeIndex, named
    ``Date``), named ``Close``, float64, and NaN-free.

    period      any yfinance period ("20y", "max", "5y", …)
    interval    bar size: "1d" (daily), "1wk" (weekly, Friday close),
                "1mo" (month-end close), "3mo" (quarter-end). Yahoo caps how far
                back sub-daily intervals reach, so stick to these for long history.
    auto_adjust=True  → adjusted close (total return incl. dividends)
    auto_adjust=False → unadjusted close (price return only)
    threads     passed to yfinance: True (unbounded), False, or an int cap on
                concurrent per-ticker requests. For large lists prefer an int
                (e.g. 8) to avoid tripping Yahoo's rate limiter.
    """
    tickers = tuple(tickers)
    if not tickers:
        return {}
    try:
        data = yf.download(
            list(tickers),
            period=period,
            interval=interval,
            group_by="ticker",
            progress=False,
            threads=threads,
            auto_adjust=auto_adjust,
        )
    except Exception:
        return {}
    if data is None or data.empty:
        return {}
    out: dict[str, pd.Series] = {}
    multi = isinstance(data.columns, pd.MultiIndex)
    for t in tickers:
        try:
            closes = (data[t]["Close"] if multi else data["Close"]).dropna()
            if not closes.empty:
                out[t] = closes
        except Exception:
            continue
    return out


def closes_to_df(
    closes: dict[str, pd.Series],
    price_type: str = "adjusted",
) -> pd.DataFrame:
    """Flatten a ``{ticker: close Series}`` dict into one tidy, DB-ready frame.

    All prices for all tickers end up in a single long-format DataFrame with
    columns ``ticker, date, price, price_type`` — one row per (ticker, date),
    sorted by ticker then date. Ideal for a bulk DB insert.

    ``price_type`` labels every row (e.g. "adjusted" / "unadjusted") so adjusted
    and unadjusted pulls can coexist in the same table.
    """
    frames = []
    for ticker, s in closes.items():
        if s is None or s.empty:
            continue
        frames.append(pd.DataFrame({
            "ticker": ticker,
            "date": pd.DatetimeIndex(s.index),
            "price": s.to_numpy(dtype=float),
            "price_type": price_type,
        }))
    if not frames:
        return pd.DataFrame(columns=list(PRICE_DF_COLS))
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)[list(PRICE_DF_COLS)]


def download_closes_df(
    tickers: tuple[str, ...] | list[str],
    period: str = "20y",
    interval: str = "1d",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Convenience one-shot: download closes and return the flattened DB-ready frame.

    ``price_type`` is derived from ``auto_adjust`` ("adjusted"/"unadjusted").
    See ``download_closes`` for the ``interval`` options (daily/weekly/monthly).
    """
    closes = download_closes(tickers, period=period, interval=interval, auto_adjust=auto_adjust)
    return closes_to_df(closes, price_type="adjusted" if auto_adjust else "unadjusted")


def _chunks(seq: list, size: int):
    """Yield consecutive ``size``-length slices of ``seq``."""
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def download_closes_batched(
    tickers: tuple[str, ...] | list[str],
    period: str = "20y",
    interval: str = "1d",
    auto_adjust: bool = True,
    batch_size: int = 75,
    pause: float = 3.0,
    retries: int = 3,
    threads: bool | int = 8,
    verbose: bool = True,
    return_missing: bool = False,
) -> dict[str, pd.Series] | tuple[dict[str, pd.Series], list[str]]:
    """Download a large universe in throttled batches, retrying empty tickers.

    Hand it the full ticker universe; get back one merged ``{ticker: Series}``
    dict. The list is de-duplicated (order preserved), split into ``batch_size``
    chunks, with ``pause`` seconds slept between chunks to stay under Yahoo's
    rate limiter. Tickers that come back empty are retried up to ``retries``
    times with exponential backoff (``pause`` × 2ⁿ). ``threads`` caps concurrent
    per-ticker requests inside each chunk.

    Tickers still missing after all retries are simply absent from the result
    (and listed when ``verbose``) — genuinely delisted/invalid symbols never
    resolve, so this won't loop forever on them.

    ``return_missing=True`` → return ``(closes, missing)`` where ``missing`` is
    the list of tickers that never resolved after every retry. Persist it (e.g.
    an ``invalid_tickers`` table) and exclude those symbols on future runs so you
    don't keep hammering Yahoo for dead names.
    """
    uniq = list(dict.fromkeys(t for t in tickers if t))  # dedupe, keep order
    out: dict[str, pd.Series] = {}
    pending = uniq
    attempt = 0
    while pending and attempt <= retries:
        if attempt > 0:
            wait = pause * (2 ** (attempt - 1))
            if verbose:
                print(f"retry {attempt}/{retries} for {len(pending)} ticker(s) after {wait:.0f}s...")
            time.sleep(wait)
        still_missing: list[str] = []
        batches = list(_chunks(pending, batch_size))
        for bi, batch in enumerate(batches, 1):
            got = download_closes(
                batch, period=period, interval=interval,
                auto_adjust=auto_adjust, threads=threads,
            )
            out.update(got)
            missing = [t for t in batch if t not in got]
            still_missing.extend(missing)
            if verbose:
                msg = f"batch {bi}/{len(batches)}: {len(got)}/{len(batch)} ok"
                print(msg + (f", {len(missing)} missing" if missing else ""))
            if pause and bi < len(batches):
                time.sleep(pause)
        pending = still_missing
        attempt += 1
    if verbose and pending:
        print(f"gave up on {len(pending)} ticker(s): {pending}")
    return (out, pending) if return_missing else out


def download_closes_batched_df(
    tickers: tuple[str, ...] | list[str],
    period: str = "20y",
    interval: str = "1d",
    auto_adjust: bool = True,
    return_missing: bool = False,
    **batch_kwargs,
) -> pd.DataFrame | tuple[pd.DataFrame, list[str]]:
    """Batched download → one flattened, DB-ready DataFrame (see ``closes_to_df``).

    Accepts the same tuning knobs as ``download_closes_batched``
    (``batch_size``, ``pause``, ``retries``, ``threads``, ``verbose``).

    ``return_missing=True`` → return ``(df, missing)``; ``missing`` is the list
    of tickers that never resolved, for you to persist and skip next time.
    """
    closes, missing = download_closes_batched(
        tickers, period=period, interval=interval, auto_adjust=auto_adjust,
        return_missing=True, **batch_kwargs,
    )
    df = closes_to_df(closes, price_type="adjusted" if auto_adjust else "unadjusted")
    return (df, missing) if return_missing else df
