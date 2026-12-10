"""
core.py — shared, UI-agnostic analytics reused by both Streamlit apps
(watchlist.py and portfolio.py).

Nothing here touches MotherDuck. The only Streamlit dependency is the
``@st.cache_data`` decorator on the price download, which simply memoizes the
Yahoo fetch per running app — it does not require any particular app layout.

Price history always comes from Yahoo Finance; the *list* of tickers (and, for
the portfolio app, their weights) is supplied by the caller.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from prices import download_closes


# ── Correlation windows & frequencies ────────────────────────────────────────
# Lookback window: label → DateOffset to slice the price history (None = Max).
_CORR_WINDOWS: dict[str, "pd.DateOffset | None"] = {
    "6M": pd.DateOffset(months=6),
    "1Y": pd.DateOffset(years=1),
    "2Y": pd.DateOffset(years=2),
    "3Y": pd.DateOffset(years=3),
    "5Y": pd.DateOffset(years=5),
    "Max": None,
}
# Return frequency: label → (resample rule, periods/year for annualizing, min obs
# required per pair). The minimum scales with frequency so monthly returns aren't
# wiped out by a daily-sized threshold (a 1Y monthly window only has ~12 points).
_CORR_FREQ: dict[str, tuple[str | None, int, int]] = {
    "Daily":   (None,    252, 20),
    "Weekly":  ("W-FRI",  52, 12),
    "Monthly": ("ME",     12,  8),
}


# ── Price download (Yahoo) ───────────────────────────────────────────────────
# The Streamlit-free download lives in prices.py (reusable from any script, e.g.
# a DB populator). Here we only add per-app memoization on top of it.
@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_perf_history(tickers_tuple: tuple[str, ...], auto_adjust: bool = True) -> dict[str, pd.Series]:
    """Streamlit-cached wrapper over ``download_closes`` (20y of daily closes).

    Memoizes the Yahoo fetch per running app (keyed on tickers + auto_adjust).
    For non-Streamlit scripts, call ``prices.download_closes`` directly instead."""
    return download_closes(tickers_tuple, period="20y", auto_adjust=auto_adjust)


# ── Per-ticker return/risk stats ──────────────────────────────────────────────
def _corr_ticker_stats(prices: pd.Series, rets: pd.Series, periods_per_year: int) -> dict:
    """Per-ticker return/risk over the window: CAGR, annualized volatility, and their
    ratio (a Sharpe-like return-per-unit-of-risk with a 0% risk-free rate)."""
    p = prices.dropna()
    r = rets.dropna()
    out = {"cagr": None, "vol": None, "ratio": None}
    if len(p) >= 2:
        years = (p.index[-1] - p.index[0]).days / 365.25
        if years > 0 and p.iloc[0] > 0:
            out["cagr"] = (p.iloc[-1] / p.iloc[0]) ** (1 / years) - 1
    if len(r) >= 2:
        out["vol"] = float(r.std() * (periods_per_year ** 0.5))
    if out["cagr"] is not None and out["vol"]:
        out["ratio"] = out["cagr"] / out["vol"]
    return out


# ── Prices → periodic returns ─────────────────────────────────────────────────
def compute_returns(
    hist: dict[str, pd.Series], window: str, freq: str
) -> tuple[pd.DataFrame, int, int, list[str]]:
    """Turn a {ticker: price Series} dict into a periodic-returns DataFrame.

    Mirrors the watchlist correlation page: slice to the window, resample to the
    chosen frequency, percentage-change, then drop tickers that don't have enough
    overlapping observations to correlate.

    Returns (returns_df, periods_per_year, min_obs, dropped_thin_tickers).
    """
    have = [t for t, s in hist.items() if s is not None and not s.empty]
    if len(have) < 2:
        return pd.DataFrame(), 0, 0, []

    prices = pd.DataFrame({t: hist[t] for t in have}).sort_index()
    offset = _CORR_WINDOWS[window]
    if offset is not None:
        cutoff = prices.index[-1] - offset
        prices = prices[prices.index >= cutoff]

    rule, periods_per_year, min_obs = _CORR_FREQ[freq]
    sampled = prices if rule is None else prices.resample(rule).last()
    returns = sampled.pct_change().dropna(how="all")

    enough = [c for c in returns.columns if returns[c].notna().sum() >= min_obs]
    thin = [c for c in returns.columns if c not in enough]
    return returns[enough], periods_per_year, min_obs, thin


# ── Portfolio-level correlation & risk ────────────────────────────────────────
def weighted_avg_correlation(corr: pd.DataFrame, weights: pd.Series) -> float | None:
    """Output #1 — a single diversification score.

    The market-value-weighted average of every *pairwise* correlation, weighting
    each pair (i, j) by wᵢ·wⱼ. Self-pairs (the diagonal, always 1.0) are excluded.
    Because it's a ratio of weighted sums, absolute weight scale cancels — only the
    relative sizes of your positions matter.

        ρ̄ = Σ_{i≠j} wᵢ wⱼ ρ_ij  /  Σ_{i≠j} wᵢ wⱼ

    Near +1 → holdings move almost as one (little diversification). Near 0 →
    largely independent. Can be negative if positions genuinely hedge each other.
    """
    cols = [c for c in corr.columns if c in weights.index]
    if len(cols) < 2:
        return None
    w = weights.reindex(cols).fillna(0.0).to_numpy(dtype=float)
    C = corr.loc[cols, cols].to_numpy(dtype=float)
    W = np.outer(w, w)
    off = ~np.eye(len(cols), dtype=bool)
    valid = off & ~np.isnan(C)
    num = float(np.sum(W[valid] * C[valid]))
    den = float(np.sum(W[valid]))
    return num / den if den > 0 else None


def portfolio_risk(
    returns: pd.DataFrame, weights: pd.Series, periods_per_year: int
) -> dict:
    """Output #2 — risk the covariance matrix actually implies.

    Weights are restricted to the tickers present in ``returns`` and renormalized
    to sum to 1, so dropped (thin-data) holdings don't distort the result.

    Returns a dict:
      port_vol   annualized volatility of the weighted portfolio = √(wᵀ Σ w)·√ppy
      wavg_vol   weighted average of the individual annualized vols (Σ wᵢ σᵢ) —
                 i.e. the "no-diversification" volatility you'd have if every
                 holding moved in lockstep
      div_ratio  wavg_vol / port_vol. 1.0 = no diversification benefit; higher is
                 better (e.g. 1.4 ⇒ real vol ≈ 29% below the weighted-average vol)
      vol_reduction  1 − port_vol / wavg_vol, the % of weighted-average vol that
                 diversification removes
    """
    out = {"port_vol": None, "wavg_vol": None, "div_ratio": None, "vol_reduction": None}
    cols = [c for c in returns.columns if c in weights.index]
    if len(cols) < 2:
        return out

    w = weights.reindex(cols).fillna(0.0).to_numpy(dtype=float)
    s = w.sum()
    if s <= 0:
        return out
    w = w / s

    r = returns[cols]
    cov = r.cov().to_numpy(dtype=float)                       # periodic covariance
    port_var = float(w @ cov @ w)
    port_vol = (port_var ** 0.5) * (periods_per_year ** 0.5)  # annualized

    ind_vol = r.std().to_numpy(dtype=float) * (periods_per_year ** 0.5)
    wavg_vol = float((w * ind_vol).sum())

    out["port_vol"] = port_vol
    out["wavg_vol"] = wavg_vol
    if port_vol > 0:
        out["div_ratio"] = wavg_vol / port_vol
    if wavg_vol > 0:
        out["vol_reduction"] = 1.0 - port_vol / wavg_vol
    return out


# ── Redundancy ranking (which holdings add least to a balanced portfolio) ─────
# Column keys produced by ``redundancy_ranking`` (stable names the UI renders).
REDUNDANCY_COLS = (
    "delta_div_actual",
    "delta_div_equal",
    "avg_corr",
    "r2",
    "risk_contrib",
    "common_factor",
)


def redundancy_ranking(
    returns: pd.DataFrame,
    weights: pd.Series,
    periods_per_year: int,
) -> pd.DataFrame:
    """Rank holdings by how *redundant* each is to the rest of the portfolio.

    For every holding we ask, in five complementary ways, "how much does this
    position add to a balanced, uncorrelated portfolio?" A stock that moves with
    the crowd, duplicates something you already own, or loads on the same common
    factor as everything else ranks as *redundant* — a first candidate to trim.

    Every column is oriented so **higher = more redundant**:

      delta_div_actual  #2 (main) — leave-one-out change in the diversification
                        ratio at your *actual* value weights. Positive ⇒ dropping
                        this holding would *raise* the portfolio's diversification
                        ratio, i.e. it is dragging diversification down.
      delta_div_equal   #2 — the same leave-one-out with every holding *equally*
                        weighted, so it reflects the stock's intrinsic redundancy
                        independent of how much you happen to hold.
      avg_corr          #1 — mean of its pairwise correlations with the others.
      r2                #3 — adjusted R² of regressing its returns on all the
                        others'. Near 1 ⇒ ~a linear combination of what you
                        already own (multicollinear / duplicable). NaN when there
                        are too few observations to fit (obs ≤ holdings).
      risk_contrib      #4 — its share of portfolio variance (component risk
                        contribution) at actual weights; the column sums to ≈1.
      common_factor     #5 — fraction of its variance explained by the dominant
                        common factor (the first principal component — the
                        "market" of your book) of the correlation matrix. High ⇒
                        it rides the same shared factor as the rest; a genuinely
                        independent name loads ~0 here regardless of its own
                        volatility.

    Returns a frame indexed by ``returns.columns`` (the PP symbols), sorted by
    ``delta_div_actual`` descending (most redundant first). Empty if < 3 holdings
    (leave-one-out needs at least two survivors).
    """
    cols = list(returns.columns)
    n = len(cols)
    if n < 3:
        return pd.DataFrame(columns=list(REDUNDANCY_COLS))

    # Correlation matrix (pairwise complete), cleaned for the linear algebra.
    C = returns.corr().reindex(index=cols, columns=cols).to_numpy(dtype=float)
    C = np.where(np.isnan(C), 0.0, C)
    np.fill_diagonal(C, 1.0)

    # ── #2 leave-one-out Δ diversification ratio (actual & equal weights) ──────
    w_actual = pd.Series(weights.reindex(cols).fillna(0.0).to_numpy(dtype=float), index=cols)
    w_equal = pd.Series(1.0 / n, index=cols)

    def _loo_div(w: pd.Series) -> dict[str, float]:
        base = portfolio_risk(returns, w, periods_per_year)["div_ratio"]
        res: dict[str, float] = {}
        for c in cols:
            d = portfolio_risk(
                returns.drop(columns=[c]), w.drop(index=[c]), periods_per_year
            )["div_ratio"]
            res[c] = (d - base) if (d is not None and base is not None) else float("nan")
        return res

    delta_actual = _loo_div(w_actual)
    delta_equal = _loo_div(w_equal)

    # ── #1 average pairwise correlation with the rest (diagonal excluded) ──────
    avg_corr = {cols[i]: float((C[i].sum() - 1.0) / (n - 1)) for i in range(n)}

    # ── #3 adjusted R² of each stock regressed on all the others ───────────────
    X = returns[cols].dropna(how="any").to_numpy(dtype=float)
    nobs = X.shape[0]
    k = n - 1  # number of regressors (the other holdings)
    r2 = {c: float("nan") for c in cols}
    if nobs >= k + 2:  # need ≥1 residual degree of freedom for adjusted R²
        for i in range(n):
            y = X[:, i]
            ss_tot = float(((y - y.mean()) ** 2).sum())
            if ss_tot <= 0:
                continue
            A = np.column_stack([np.ones(nobs), np.delete(X, i, axis=1)])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = y - A @ coef
            r2_ord = 1.0 - float(resid @ resid) / ss_tot
            r2[cols[i]] = 1.0 - (1.0 - r2_ord) * (nobs - 1) / (nobs - k - 1)

    # ── #4 component risk contribution (% of portfolio variance), actual wts ───
    risk_contrib = {c: float("nan") for c in cols}
    w = w_actual.to_numpy(dtype=float)
    if w.sum() > 0:
        w = w / w.sum()
        cov = returns[cols].cov().to_numpy(dtype=float)
        cov = np.where(np.isnan(cov), 0.0, cov)
        sw = cov @ w
        port_var = float(w @ sw)
        if port_var > 0:
            contrib = w * sw / port_var  # sums to 1
            risk_contrib = {cols[i]: float(contrib[i]) for i in range(n)}

    # ── #5 common-factor share (communality on the dominant PC / "market") ─────
    # Variance of each variable explained by the first principal component only.
    # Using just PC1 avoids the Kaiser-rule artifact where a lone, independent
    # asset forms its own eigenvalue>1 component and so looks "explained"; here an
    # independent name loads ~0 on the shared factor and reads as non-redundant.
    common_factor = {c: float("nan") for c in cols}
    try:
        eigvals, eigvecs = np.linalg.eigh(C)  # ascending, C is symmetric
        top = int(np.argmax(eigvals))         # dominant (largest-λ) component
        comm = (eigvecs[:, top] ** 2) * eigvals[top]  # per-row in [0, 1]
        common_factor = {cols[i]: float(min(max(comm[i], 0.0), 1.0)) for i in range(n)}
    except np.linalg.LinAlgError:
        pass

    out = pd.DataFrame({
        "delta_div_actual": delta_actual,
        "delta_div_equal": delta_equal,
        "avg_corr": avg_corr,
        "r2": r2,
        "risk_contrib": risk_contrib,
        "common_factor": common_factor,
    })
    out.index.name = "Symbol"
    return out.sort_values("delta_div_actual", ascending=False)


# ── Currency conversion (for mapped tickers in a foreign currency) ────────────
BASE_CURRENCY = "EUR"


def fx_tickers_for(currencies, base: str = BASE_CURRENCY) -> list[str]:
    """Yahoo FX symbols needed to convert the given currencies into ``base``.

    Uses base-quoted pairs, e.g. EURUSD=X (USD per 1 EUR), EURJPY=X (JPY per EUR)
    — the most reliably-quoted direction on Yahoo. The base currency itself needs
    no pair.
    """
    wanted = {c.strip().upper() for c in currencies if c and c.strip().upper() != base}
    return [f"{base}{c}=X" for c in sorted(wanted)]


def convert_to_base(price: pd.Series, cur_per_base: pd.Series | None) -> pd.Series:
    """Convert a price series quoted in currency C into the base currency.

    ``cur_per_base`` is the 'C per 1 base' FX series (e.g. EURUSD=X = USD per EUR).
    Since a price in C divided by (C per base) yields the base amount:
        price_base = price_C / (C per base)
    FX is aligned to the price index and forward/back-filled over gaps (FX and
    equity calendars differ slightly). ``None`` means the price is already in base.
    """
    if cur_per_base is None:
        return price
    fx = cur_per_base.reindex(price.index).ffill().bfill()
    return (price / fx).dropna()


# ── Yahoo search & live quotes (for the "simulate a new stock" feature) ───────
@st.cache_data(ttl=600, show_spinner=False)
def search_tickers(query: str, limit: int = 10) -> list[dict]:
    """Yahoo symbol search → list of {symbol, name, exchange, type}.

    Uses the same yf.Search endpoint the watchlist app uses for news. Returns
    an empty list on any failure (Yahoo occasionally rate-limits)."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        quotes = yf.Search(q).quotes or []
    except Exception:
        return []
    out: list[dict] = []
    for r in quotes[:limit]:
        sym = r.get("symbol")
        if not sym:
            continue
        out.append({
            "symbol": sym,
            "name": r.get("longname") or r.get("shortname") or sym,
            "exchange": r.get("exchange") or r.get("exchDisp") or "",
            "type": r.get("quoteType") or r.get("typeDisp") or "",
        })
    return out


@st.cache_data(ttl=600, show_spinner=False)
def validate_ticker(ticker: str) -> dict:
    """Look up a ticker on Yahoo and return its metadata plus a freshness check.
    Shared by the watchlist 'Add stock' flow and the portfolio 'simulate a stock'
    feature. Returns {ok: False, error} on failure."""
    try:
        t = yf.Ticker(ticker)
        fast = t.fast_info
        info = t.info

        last_price = fast.last_price
        if not last_price:
            return {"ok": False, "error": "No price data found for this symbol."}

        name     = info.get("longName") or info.get("shortName")
        exchange = info.get("fullExchangeName") or info.get("exchange")
        currency = fast.currency or info.get("currency") or ""

        reg_time = info.get("regularMarketTime")
        if reg_time:
            last_update = datetime.fromtimestamp(reg_time)
            age_days = (datetime.now() - last_update).days
            fresh = age_days <= 5          # updated within the last ~trading week
            ts_str = last_update.strftime("%Y-%m-%d %H:%M")
        else:
            fresh, ts_str = False, "—"

        return {
            "ok": True,
            "ticker": ticker,
            "name": name or "(name unavailable)",
            "exchange": exchange or "(exchange unavailable)",
            "price": last_price,
            "currency": (currency or "").upper(),
            "last_update": ts_str,
            "fresh": fresh,
        }
    except Exception as e:
        return {"ok": False, "error": f"Lookup failed: {e}"}


@st.cache_data(ttl=600, show_spinner=False)
def latest_fx_to_base(currency: str, base: str = BASE_CURRENCY) -> float | None:
    """Spot rate to convert 1 unit of ``currency`` into ``base`` (base per unit).
    Returns 1.0 for the base currency, None if no FX series is available."""
    c = (currency or "").strip().upper()
    if not c or c == base:
        return 1.0
    sym = f"{base}{c}=X"  # C per 1 base
    s = _fetch_perf_history((sym,)).get(sym)
    if s is None or s.empty:
        return None
    cur_per_base = float(s.iloc[-1])
    return (1.0 / cur_per_base) if cur_per_base else None

