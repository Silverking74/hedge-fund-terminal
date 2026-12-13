"""Hedge Fund Terminal Pro: single-file edition.

Deploy: keep this file as app.py, with requirements.txt beside it and the theme in .streamlit/config.toml.
Educational simulator. Not financial advice.

Contents: 1 Settings & save file | 2 Market data | 3 Orders, financing, margin | 4 Risk | 5 Portfolio
6 Trade logs | 7 Options | 8 Valuation | 9 Macro | 10 UI helpers | 11 Pages | 12 App
"""
import io
import json
import math
import os
import re
from datetime import date, datetime
from io import StringIO
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from scipy.optimize import brentq, minimize
from scipy.stats import norm

st.set_page_config(page_title="Hedge Fund Terminal Pro", page_icon="🏦", layout="wide")

# ============================================================================
# 1. SETTINGS AND SAVE FILE
# ============================================================================
STARTING_CAPITAL = 1_000_000.0
DATA_FILE = "hf_terminal_final.json"   # same file as the previous version


DEFAULT_SETTINGS = {
    "max_position_pct": 0.30,
    "default_risk_pct": 0.01,
    "commission_pct": 0.0005,
    "cfd_long_rate": 0.085,
    "cfd_short_rate": -0.015,
    "margin_call_threshold": 0.15,
    "max_sector_pct": 0.40,
    "max_class_pct": 0.60,
    "max_currency_pct": 1.00,
    "max_gross_leverage": 3.0,
}


def default_state():
    return {
        "cash": STARTING_CAPITAL,
        "positions": {},
        "trade_history": [],
        "equity_curve": [{"date": datetime.now().isoformat(), "equity": STARTING_CAPITAL}],
        "realized_pnl": 0.0,
        "financing_paid": 0.0,
        "financing_history": [],
        "settings": dict(DEFAULT_SETTINGS),
    }


def merge_state(data):
    """Overlay saved data on defaults so older save files keep working."""
    base = default_state()
    base.update(data)
    base["settings"] = {**DEFAULT_SETTINGS, **data.get("settings", {})}
    return base


def load_state(path=DATA_FILE):
    if not os.path.exists(path):
        return default_state()
    try:
        with open(path) as f:
            return merge_state(json.load(f))
    except (OSError, ValueError, AttributeError):
        # Keep the unreadable file for recovery instead of silently overwriting it.
        os.replace(path, path + ".corrupt")
        return default_state()


def save_state(state, path=DATA_FILE):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


# ============================================================================
# 2. MARKET DATA (all network calls, cached)
# ============================================================================

CRYPTO = ["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX"]
CCYS = {"USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD", "KES", "ZAR", "CNY", "HKD", "SGD", "SEK", "NOK", "INR", "MXN", "TRY"}
ALIASES = {
    **{c: f"{c}-USD" for c in CRYPTO},
    **{f"{c}USD": f"{c}-USD" for c in CRYPTO},
    "XAUUSD": "GC=F", "GOLD": "GC=F", "XAGUSD": "SI=F", "SILVER": "SI=F",
    "USOIL": "CL=F", "WTI": "CL=F", "UKOIL": "BZ=F",
    "DXY": "DX-Y.NYB", "VIX": "^VIX", "SPX": "^GSPC", "NDX": "^NDX", "US10Y": "^TNX",
}
CLASS_MAP = {
    "Commodity": {"GC=F", "SI=F", "CL=F", "BZ=F", "HG=F", "NG=F", "PL=F", "GLD", "IAU", "SLV", "USO", "DBC", "PDBC", "GSG"},
    "Bonds": {"AGG", "BND", "TLT", "IEF", "SHY", "TIP", "LQD", "HYG", "JNK", "EMB", "ZN=F", "ZB=F"},
    "Cash": {"BIL", "SHV", "SGOV"},
}


def normalize_symbol(symbol: str) -> str:
    s = symbol.upper().strip()
    if s in ALIASES:
        return ALIASES[s]
    if len(s) == 6 and s[:3] in CCYS and s[3:] in CCYS:
        return f"{s}=X"
    return s


def asset_class(symbol: str) -> str:
    for name, members in CLASS_MAP.items():
        if symbol in members:
            return name
    if symbol.endswith("-USD"):
        return "Crypto"
    if symbol.endswith("=X") or symbol in ("DX-Y.NYB", "UUP"):
        return "FX"
    if symbol.startswith("^"):
        return "Index"
    return "Equity"


@st.cache_data(ttl=30, show_spinner=False, max_entries=200)
def _quote(symbol: str):
    t = yf.Ticker(symbol)
    hist = t.history(period="7d", auto_adjust=False)
    close = hist["Close"].dropna() if not hist.empty else pd.Series(dtype=float)
    if close.empty:
        raise LookupError(symbol)          # exceptions are not cached, so we retry next run
    price = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) > 1 else price
    try:
        currency = t.fast_info["currency"] or "USD"
    except Exception:
        currency = "USD"
    return {"price": price, "change_pct": (price / prev - 1) * 100 if prev else 0.0, "currency": currency}


def get_quote(symbol: str):
    symbol = normalize_symbol(symbol)
    try:
        q = _quote(symbol)
    except Exception:
        return None
    return {"symbol": symbol, **q, "asset_type": asset_class(symbol)}


def fx_to_usd(currency: str) -> float:
    """USD value of one unit of `currency`. Raises if the rate cannot be fetched."""
    if currency in (None, "", "USD"):
        return 1.0
    scale = 1.0
    if currency in ("GBp", "GBX"):
        currency, scale = "GBP", 0.01
    elif currency == "ZAc":
        currency, scale = "ZAR", 0.01
    q = get_quote(f"{currency}USD=X")
    if not q:
        raise LookupError(f"No FX rate for {currency}")
    return q["price"] * scale


@st.cache_data(ttl=86400, show_spinner=False, max_entries=200)
def _profile(symbol: str):
    info = yf.Ticker(symbol).info
    if not info:
        raise LookupError(symbol)
    return {"name": info.get("shortName") or info.get("longName") or symbol,
            "sector": info.get("sector")}


def get_profile(symbol: str):
    try:
        p = dict(_profile(symbol))
    except Exception:
        p = {"name": symbol, "sector": None}
    p["sector"] = p.get("sector") or asset_class(symbol)
    return p


@st.cache_data(ttl=3600, show_spinner="Loading price history…", max_entries=12)
def _history(symbols: tuple, start: str):
    raw = yf.download(list(symbols), start=start, auto_adjust=True, progress=False, threads=True)
    if raw.empty:
        raise LookupError("no data")
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(symbols[0])
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.dropna(axis=1, how="all").astype("float32")


def get_history(symbols, start="2007-01-01") -> pd.DataFrame:
    """Daily adjusted closes in local currency; missing symbols are simply absent."""
    symbols = tuple(sorted({s for s in symbols if s}))
    if not symbols:
        return pd.DataFrame()
    try:
        return _history(symbols, start).astype("float64")
    except Exception:
        return pd.DataFrame()


def get_usd_history(symbols, start="2007-01-01") -> pd.DataFrame:
    """History with non-USD securities converted to USD. FX pairs are left as quoted."""
    px = get_history(symbols, start)
    for s in list(px.columns):
        if s.endswith("=X") or s.startswith("^") or "." not in s or s == "DX-Y.NYB":
            continue                       # suffix-less tickers are US listed
        q = get_quote(s)
        if not q or q["currency"] == "USD":
            continue
        ccy = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR"}.get(q["currency"], q["currency"])
        fx = get_history([f"{ccy}USD=X"], start)
        if not fx.empty:
            px[s] = px[s] * fx.iloc[:, 0].reindex(px.index).ffill()
    return px


@st.cache_data(ttl=3600, show_spinner=False)
def _fred(series: str):
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series}, timeout=15)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text), index_col=0, parse_dates=True, na_values=".")
    return df.iloc[:, 0].dropna().tail(1500)


def get_fred(series: str) -> pd.Series:
    try:
        return _fred(series)
    except Exception:
        return pd.Series(dtype=float)


@st.cache_data(ttl=900, show_spinner=False, max_entries=50)
def _news(symbol: str):
    out = []
    for item in yf.Ticker(symbol).news or []:
        c = item.get("content") or item
        url = (c.get("canonicalUrl") or {}).get("url") or c.get("link")
        if c.get("title") and url and url.startswith("http"):
            out.append({"title": c["title"], "url": url,
                        "source": (c.get("provider") or {}).get("displayName") or c.get("publisher", ""),
                        "date": str(c.get("pubDate", ""))[:10]})
    return out[:8]


def get_news(symbol: str):
    try:
        return _news(symbol)
    except Exception:
        return []


@st.cache_data(ttl=86400, show_spinner="Loading financial statements…", max_entries=40)
def _fundamentals(symbol: str):
    t = yf.Ticker(symbol)
    data = {"info": dict(t.info), "income": t.income_stmt, "balance": t.balance_sheet, "cashflow": t.cashflow}
    if not data["info"].get("marketCap"):
        raise LookupError(symbol)
    return data


def get_fundamentals(symbol: str):
    try:
        return _fundamentals(normalize_symbol(symbol))
    except Exception:
        return None


# ============================================================================
# 3. ORDERS, FINANCING AND MARGIN CALLS
# ============================================================================
EPS = 1e-9


def pos_key(symbol, pos_type):
    return f"{normalize_symbol(symbol)}_{pos_type.upper()}"


def total_margin_used(state):
    return sum(p.get("margin", 0) for p in state["positions"].values() if p.get("type") == "CFD")


def mark(pos):
    """Return (local price, fx, is_stale). Falls back to cost if no quote is available."""
    q = get_quote(pos["symbol"])
    if q:
        try:
            return q["price"], fx_to_usd(q["currency"]), False
        except LookupError:
            pass
    return pos["avg_cost"], pos.get("avg_fx", 1.0), True


def position_values(pos):
    price, fx, stale = mark(pos)
    exposure = pos["shares"] * price * fx
    if pos["type"] == "CFD":
        upnl = pos["shares"] * (price - pos["avg_cost"]) * fx
        equity_value = pos.get("margin", 0) + upnl          # margin posted + open P&L
    else:
        upnl = pos["shares"] * (price * fx - pos["avg_cost"] * pos.get("avg_fx", fx))
        equity_value = exposure
    return {"price": price, "fx": fx, "stale": stale, "exposure": exposure, "upnl": upnl, "equity_value": equity_value}


def portfolio_value(state):
    return state["cash"] + sum(position_values(p)["equity_value"] for p in state["positions"].values())


def update_equity_curve(state):
    state["equity_curve"].append({"date": datetime.now().isoformat(), "equity": portfolio_value(state)})
    state["equity_curve"] = state["equity_curve"][-2000:]


def daily_snapshot(state):
    """One mark per day so drawdown statistics have data even without trading."""
    today = date.today().isoformat()
    if state["positions"] and not state["equity_curve"][-1]["date"].startswith(today):
        update_equity_curve(state)
        return True
    return False


def _log(state, symbol, side, qty, price, fx, pos_type, leverage, commission, realized=None, note=None):
    row = {"time": datetime.now().isoformat(), "symbol": symbol, "side": side, "qty": qty, "price": price,
           "type": pos_type, "leverage": leverage, "commission": commission, "fx": fx}
    if realized is not None:
        row["realized_pnl"] = realized
    if note:
        row["note"] = note
    state["trade_history"].append(row)


def execute_order(state, symbol, side, qty, price, pos_type="SPOT", leverage=1.0, fx=1.0):
    symbol = normalize_symbol(symbol)
    key = pos_key(symbol, pos_type)
    if not (qty > 0 and price > 0 and fx > 0):
        return False, "Quantity and price must be positive"
    settings = state["settings"]
    commission = qty * price * fx * settings["commission_pct"]
    notional = qty * price * fx
    pos = state["positions"].get(key)
    today = date.today().isoformat()
    realized = None

    if pos_type == "SPOT":
        if side == "BUY":
            if notional + commission > state["cash"]:
                return False, "Insufficient cash for Spot purchase"
            state["cash"] -= notional + commission
            if pos:
                new_qty = pos["shares"] + qty
                old_fx = pos.get("avg_fx", fx)
                cost_local = pos["shares"] * pos["avg_cost"] + qty * price
                cost_usd = pos["shares"] * pos["avg_cost"] * old_fx + notional
                pos.update(shares=new_qty, avg_cost=cost_local / new_qty, avg_fx=cost_usd / cost_local)
            else:
                state["positions"][key] = {"symbol": symbol, "type": "SPOT", "shares": qty, "avg_cost": price,
                                           "avg_fx": fx, "leverage": 1.0, "margin": 0, "open_date": today}
        else:
            if not pos or pos["shares"] < qty - EPS:
                return False, "Not enough shares to sell"
            realized = (price * fx - pos["avg_cost"] * pos.get("avg_fx", fx)) * qty - commission
            state["cash"] += notional - commission
            pos["shares"] -= qty
            if pos["shares"] <= EPS:
                del state["positions"][key]
    else:
        signed = qty if side == "BUY" else -qty
        held = pos["shares"] if pos else 0.0
        closing = min(qty, abs(held)) if held * signed < 0 else 0.0
        opening = qty - closing
        released = pnl = 0.0
        if closing:
            released = pos["margin"] * closing / abs(held)
            pnl = closing * (price - pos["avg_cost"]) * fx * (1 if held > 0 else -1)
        new_margin = opening * price * fx / leverage
        # Reducing risk must always be possible, even with no free cash.
        if opening > EPS and new_margin + commission > state["cash"] + released + pnl:
            return False, "Insufficient margin for CFD"
        state["cash"] += released + pnl - new_margin - commission
        if closing:
            realized = pnl - commission
            pos["margin"] -= released
            pos["shares"] += closing if held < 0 else -closing
        if opening > EPS:
            sign = 1 if signed > 0 else -1
            if pos and abs(pos["shares"]) > EPS:            # adding to the same side
                total = abs(pos["shares"]) + opening
                pos["avg_cost"] = (abs(pos["shares"]) * pos["avg_cost"] + opening * price) / total
                pos["shares"] = sign * total
                pos["margin"] += new_margin
                pos["leverage"] = total * pos["avg_cost"] * fx / pos["margin"]
            else:                                           # new position, or the remainder of a flip
                state["positions"][key] = {"symbol": symbol, "type": "CFD", "shares": sign * opening,
                                           "avg_cost": price, "avg_fx": fx, "leverage": leverage,
                                           "margin": new_margin, "open_date": today, "last_financing_date": today}
        elif abs(pos["shares"]) <= EPS:
            del state["positions"][key]

    if realized is not None:
        state["realized_pnl"] = state.get("realized_pnl", 0.0) + realized
    _log(state, symbol, side, qty, price, fx, pos_type, leverage if pos_type == "CFD" else 1.0, commission, realized)
    update_equity_curve(state)
    return True, "Order executed successfully"


def apply_financing_and_margin_call(state):
    """Returns (financing charged now, margin_call_happened)."""
    today = date.today()
    settings = state["settings"]
    total, updated, called = 0.0, False, False

    for pos in state["positions"].values():
        if pos.get("type") != "CFD":
            continue
        last = pos.get("last_financing_date") or pos.get("open_date")
        if not last:
            pos["last_financing_date"] = pos["open_date"] = today.isoformat()
            updated = True
            continue
        days = (today - date.fromisoformat(last)).days
        if days <= 0:
            continue
        v = position_values(pos)
        if v["stale"]:
            continue
        notional = abs(v["exposure"])
        rate = settings["cfd_long_rate"] if pos["shares"] > 0 else settings["cfd_short_rate"]
        cost = notional * rate / 365 * days
        state["cash"] -= cost
        state["financing_paid"] = state.get("financing_paid", 0.0) + cost
        total += cost
        state.setdefault("financing_history", []).append(
            {"date": today.isoformat(), "symbol": pos["symbol"], "side": "LONG" if pos["shares"] > 0 else "SHORT",
             "days": days, "notional": round(notional, 2), "rate_pct": round(rate * 100, 2), "cost": round(cost, 2)})
        pos["last_financing_date"] = today.isoformat()
        updated = True

    # Margin call: free cash plus open CFD P&L must cover a fraction of posted margin.
    for _ in range(20):
        cfds = [(k, p, position_values(p)) for k, p in state["positions"].items() if p.get("type") == "CFD"]
        margin = total_margin_used(state)
        free = state["cash"] + sum(v["upnl"] for _, _, v in cfds)
        live = [c for c in cfds if not c[2]["stale"]]
        if not live or margin <= 0 or free >= margin * settings["margin_call_threshold"]:
            break
        key, pos, v = max(live, key=lambda c: abs(c[2]["exposure"]))
        held = pos["shares"]
        cut = abs(held) if abs(v["exposure"]) < 100 else abs(held) * 0.5
        frac = cut / abs(held)
        released, pnl = pos["margin"] * frac, v["upnl"] * frac
        state["cash"] += released + pnl
        state["realized_pnl"] = state.get("realized_pnl", 0.0) + pnl
        pos["margin"] -= released
        pos["shares"] -= cut if held > 0 else -cut
        _log(state, pos["symbol"], "SELL" if held > 0 else "BUY", cut, v["price"], v["fx"], "CFD",
             pos.get("leverage", 1), 0.0, pnl, "MARGIN CALL REDUCTION")
        if abs(pos["shares"]) <= EPS:
            del state["positions"][key]
        updated = called = True

    if updated:
        state["financing_history"] = state.get("financing_history", [])[-300:]
        update_equity_curve(state)
        save_state(state)
    return total, called


HOLDING_COLUMNS = ["key", "symbol", "type", "side", "qty", "price", "exposure", "upnl", "margin",
                   "leverage", "asset_class", "sector", "currency", "stale"]


def holdings(state) -> pd.DataFrame:
    rows = []
    for key, pos in state["positions"].items():
        v = position_values(pos)
        q = get_quote(pos["symbol"])
        currency = q["currency"] if q else "USD"
        sym = pos["symbol"]
        if sym.endswith("=X"):
            currency = sym[:3] if sym[:3] != "USD" else sym[3:6]
        rows.append({"key": key, "symbol": sym, "type": pos["type"], "side": "LONG" if pos["shares"] > 0 else "SHORT",
                     "qty": abs(pos["shares"]), "price": v["price"], "exposure": v["exposure"], "upnl": v["upnl"],
                     "margin": pos.get("margin", 0), "leverage": pos.get("leverage", 1),
                     "asset_class": asset_class(sym), "sector": get_profile(sym)["sector"],
                     "currency": currency, "stale": v["stale"]})
    return pd.DataFrame(rows, columns=HOLDING_COLUMNS)


# ============================================================================
# 4. RISK ENGINE
# ============================================================================
STRESS_WINDOWS = {
    "2008 Global Financial Crisis": ("2008-09-01", "2009-03-09"),
    "2020 COVID liquidity crunch": ("2020-02-19", "2020-03-23"),
    "2022 rate-hike cycle": ("2022-01-03", "2022-10-14"),
}


def to_returns(prices: pd.DataFrame, calendar: str = "SPY") -> pd.DataFrame:
    """Daily returns on one business-day calendar (weekend crypto moves roll into Monday)."""
    if prices.empty:
        return prices
    if calendar in prices:
        idx = prices[calendar].dropna().index
    else:
        idx = prices.index[prices.index.dayofweek < 5]
    aligned = prices.reindex(prices.index.union(idx)).ffill(limit=5).reindex(idx)
    return aligned.pct_change(fill_method=None).iloc[1:]


def pnl_series(returns: pd.DataFrame, exposures: pd.Series) -> pd.Series:
    r = returns[exposures.index].dropna()
    return r @ exposures


def horizon_pnl(returns: pd.DataFrame, exposures: pd.Series, horizon: int) -> pd.Series:
    """Overlapping h-day buy-and-hold P&L (no square-root-of-time shortcut)."""
    r = returns[exposures.index].dropna()
    if horizon == 1:
        return r @ exposures
    growth = np.expm1(np.log1p(r).rolling(horizon).sum()).dropna()
    return growth @ exposures


def historical_var(pnl: pd.Series, conf: float):
    q = np.quantile(pnl, 1 - conf)
    return float(-q), float(-pnl[pnl <= q].mean())


def parametric_var(daily_pnl: pd.Series, conf: float, horizon: int):
    mu, sd = daily_pnl.mean() * horizon, daily_pnl.std() * np.sqrt(horizon)
    z = norm.ppf(conf)
    return float(z * sd - mu), float(sd * norm.pdf(z) / (1 - conf) - mu)


def monte_carlo_var(returns, exposures, conf, horizon, n=20000, dist="Student-t", df=5, seed=42):
    r = returns[exposures.index].dropna()
    mu, cov = r.mean().values, np.atleast_2d(r.cov().values)
    vals, vecs = np.linalg.eigh(cov)
    root = vecs * np.sqrt(np.clip(vals, 0, None))     # works for singular matrices too
    rng = np.random.default_rng(seed)
    growth = np.ones((n, len(exposures)))
    for _ in range(horizon):
        z = rng.standard_normal((n, len(exposures))) @ root.T
        if dist == "Student-t":
            z *= np.sqrt((df - 2) / rng.chisquare(df, n))[:, None]   # rescaled to the same covariance
        growth *= np.maximum(1 + mu + z, 0)
    pnl = pd.Series((growth - 1) @ exposures.values)
    return (*historical_var(pnl, conf), pnl)


def stress_replay(prices, exposures, start, end, proxy="SPY"):
    """Apply each asset's actual move in a window to today's exposures.
    Assets with no data then are proxied as beta(to proxy, on later data) x proxy move."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    window = prices.loc[start - pd.Timedelta(days=7):end]
    rets = to_returns(prices, proxy)
    if proxy not in prices or window[proxy].dropna().empty:
        return pd.DataFrame(), pd.Series(dtype=float)
    idx = window[proxy].dropna().index
    idx = idx[max(idx.searchsorted(start) - 1, 0):]           # base = last close before the window
    base = window.reindex(window.index.union(idx)).ffill(limit=5).reindex(idx)
    rows, path = [], pd.Series(0.0, index=idx)
    for sym, exp in exposures.items():
        series = base[sym] if sym in base else pd.Series(np.nan, index=idx)
        proxied = bool(series.isna().any())
        if proxied:
            pair = rets[[sym, proxy]].dropna() if sym in rets else pd.DataFrame()
            beta = pair[sym].cov(pair[proxy]) / pair[proxy].var() if len(pair) > 60 else 1.0
            cum = np.clip(beta * (base[proxy] / base[proxy].iloc[0] - 1), -0.99, None)
        else:
            cum = series / series.iloc[0] - 1
        path += cum * exp
        rows.append({"symbol": sym, "exposure": exp, "move": cum.iloc[-1], "pnl": cum.iloc[-1] * exp, "proxied": proxied})
    return pd.DataFrame(rows), path


def custom_shock(returns, factors: pd.DataFrame, shocks: dict, exposures: pd.Series, direct: dict):
    """Conditional stress: regress each asset on ONLY the shocked factors, then apply the shocks.
    `direct` maps factor name -> symbol that takes the shock one-for-one."""
    active = [f for f, v in shocks.items() if v != 0 and f in factors]
    rows = []
    for sym, exp in exposures.items():
        move, betas = 0.0, {}
        own = next((f for f in active if direct.get(f) == sym), None)
        if own:
            move = shocks[own]
        elif active and sym in returns:
            data = pd.concat([returns[sym], factors[active]], axis=1, sort=True).dropna().tail(504)
            if len(data) > 60:
                X = np.column_stack([np.ones(len(data)), data[active].values])
                coef = np.linalg.lstsq(X, data[sym].values, rcond=None)[0][1:]
                betas = dict(zip(active, coef))
                move = float(sum(betas[f] * shocks[f] for f in active))
        move = max(move, -1.0)
        rows.append({"symbol": sym, "exposure": exp, "move": move, "pnl": move * exp,
                     "modelled": bool(own) or bool(betas)})
    return pd.DataFrame(rows)


def correlation_at(returns, window, end=None):
    r = returns.loc[:end] if end is not None else returns
    return r.tail(window).corr(min_periods=int(window * 0.8))


def average_correlation(returns, window):
    r = returns.dropna()
    n = r.shape[1]
    if n < 2 or len(r) < window:
        return pd.Series(dtype=float)
    corr = r.rolling(window).corr().dropna()
    totals = corr.groupby(level=0).sum().sum(axis=1)
    return (totals - n) / (n * (n - 1))


def rolling_beta(port: pd.Series, bench: pd.Series, window: int):
    d = pd.concat([port, bench], axis=1, keys=["p", "b"], sort=True).dropna()
    return (d["p"].rolling(window).cov(d["b"]) / d["b"].rolling(window).var()).dropna()


def underwater(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def drawdown_episodes(equity: pd.Series) -> pd.DataFrame:
    dd = underwater(equity)
    rows, peak_date, trough, inside = [], equity.index[0], None, False
    for t, v in dd.items():
        if v < -1e-9:
            inside = True
            if trough is None or v < dd[trough]:
                trough = t
        else:
            if inside:
                rows.append((peak_date, trough, t))
            peak_date, trough, inside = t, None, False
    if inside:
        rows.append((peak_date, trough, None))
    out = [{"peak": p.date(), "trough": tr.date(), "recovered": r.date() if r is not None else None,
            "depth": float(dd[tr]), "days_to_trough": (tr - p).days,
            "recovery_days": (r - tr).days if r is not None else None} for p, tr, r in rows]
    cols = ["peak", "trough", "recovered", "depth", "days_to_trough", "recovery_days"]
    return pd.DataFrame(out, columns=cols).sort_values("depth").reset_index(drop=True)


def performance_ratios(equity: pd.Series, rf: float = 0.0, periods: int = 252) -> dict:
    """Annualised ratios from a daily equity series."""
    r = equity.pct_change().dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if equity.iloc[-1] > 0 else -1.0
    excess = r - rf / periods
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    mdd = float(underwater(equity).min())
    ann = np.sqrt(periods)
    return {"cagr": float(cagr), "vol": float(r.std() * ann), "max_dd": mdd,
            "sharpe": float(excess.mean() / r.std() * ann) if r.std() > 0 else np.nan,
            "sortino": float(excess.mean() / downside * ann) if downside > 0 else np.nan,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan}


# ============================================================================
# 5. PORTFOLIO ANALYTICS
# ============================================================================
# ---------- Brinson-Fachler ----------
def brinson(port_w: dict, port_contrib: dict, bench_w: dict, bench_ret: dict) -> pd.DataFrame:
    """port_w/bench_w: class weights summing to 1. port_contrib: class contribution to portfolio return.
    bench_ret: benchmark return per class. Effects sum exactly to portfolio - benchmark."""
    total_b = sum(bench_w.get(c, 0) * bench_ret[c] for c in bench_ret)
    rows = []
    for c in bench_ret:
        wp, wb, rb, contrib = port_w.get(c, 0.0), bench_w.get(c, 0.0), bench_ret[c], port_contrib.get(c, 0.0)
        rp = contrib / wp if abs(wp) > 0.02 else np.nan
        allocation = (wp - wb) * (rb - total_b)
        active = contrib - wp * rb
        selection = wb * (rp - rb) if abs(wp) > 0.02 and wp > 0 else 0.0
        rows.append({"asset_class": c, "port_weight": wp, "bench_weight": wb, "port_return": rp,
                     "bench_return": rb, "allocation": allocation, "selection": selection,
                     "interaction": active - selection})
    return pd.DataFrame(rows)


def alpha_beta(port: pd.Series, bench: pd.Series, rf: float = 0.0) -> dict:
    d = pd.concat([port, bench], axis=1, keys=["p", "b"], sort=True).dropna() - rf / 252
    x, y = d["b"].values, d["p"].values
    beta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    alpha = y.mean() - beta * x.mean()
    resid = y - alpha - beta * x
    n = len(d)
    se = math.sqrt(resid.var(ddof=2) * (1 / n + x.mean() ** 2 / ((n - 1) * x.var(ddof=1))))
    return {"beta": float(beta), "alpha_ann": float(alpha * 252), "t_stat": float(alpha / se) if se > 0 else np.nan,
            "r2": float(1 - resid.var() / y.var()) if y.var() > 0 else np.nan, "obs": n}


# ---------- Optimiser ----------
def estimate_moments(returns: pd.DataFrame, shrink_mean: float = 0.5, shrink_cov: float = 0.1):
    """Annualised moments, shrunk because raw sample estimates make optimisers extreme."""
    r = returns.dropna()
    mu = r.mean().values * 252
    mu = (1 - shrink_mean) * mu + shrink_mean * mu.mean()
    cov = np.atleast_2d(r.cov().values) * 252
    cov = (1 - shrink_cov) * cov + shrink_cov * np.diag(np.diag(cov))
    return mu, cov


def check_bounds(lb, ub):
    if np.any(lb > ub):
        return "A minimum weight is above its maximum."
    if lb.sum() > 1 + 1e-9:
        return "Minimum weights add to more than 100%."
    if ub.sum() < 1 - 1e-9:
        return "Maximum weights add to less than 100%."
    return None


def _feasible_start(lb, ub):
    room = ub - lb
    return lb + room * ((1 - lb.sum()) / room.sum()) if room.sum() > 0 else lb.copy()


def _solve(fun, lb, ub, extra=()):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    res = minimize(fun, _feasible_start(lb, ub), method="SLSQP", bounds=list(zip(lb, ub)),
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    return res.x if res.success else None


def port_stats(w, mu, cov, rf=0.0):
    ret, vol = float(w @ mu), float(np.sqrt(max(w @ cov @ w, 0)))
    return ret, vol, (ret - rf) / vol if vol > 0 else np.nan


def min_variance(mu, cov, lb, ub):
    return _solve(lambda w: w @ cov @ w * 100, lb, ub)


def max_sharpe(mu, cov, lb, ub, rf=0.0):
    return _solve(lambda w: -port_stats(w, mu, cov, rf)[2], lb, ub)


def risk_contributions(w, cov):
    total = w @ cov @ w
    return w * (cov @ w) / total


def risk_parity(cov, lb, ub):
    n = len(lb)
    return _solve(lambda w: np.sum((risk_contributions(w, cov) - 1 / n) ** 2) * 100, lb, ub)


def efficient_frontier(mu, cov, lb, ub, points=30):
    low = min_variance(mu, cov, lb, ub)
    top = _solve(lambda w: -(w @ mu), lb, ub)
    if low is None or top is None:
        return pd.DataFrame()
    out = []
    for target in np.linspace(low @ mu, top @ mu, points):
        w = _solve(lambda w: w @ cov @ w * 100, lb, ub,
                   ({"type": "eq", "fun": lambda w, t=target: w @ mu - t},))
        if w is not None:
            out.append({"ret": w @ mu, "vol": np.sqrt(w @ cov @ w)})
    return pd.DataFrame(out)


# ---------- Exposure ----------
def exposure_summary(h: pd.DataFrame, equity: float, margin: float) -> dict:
    long = float(h.loc[h.exposure > 0, "exposure"].sum())
    short = float(-h.loc[h.exposure < 0, "exposure"].sum())
    gross, net = long + short, long - short
    eq = equity if equity > 0 else np.nan
    return {"long": long, "short": short, "gross": gross, "net": net, "gross_lev": gross / eq,
            "net_pct": net / eq, "margin_util": margin / eq}


def concentration(h: pd.DataFrame, equity: float, by: str, limit: float) -> pd.DataFrame:
    g = h.groupby(by)["exposure"].agg(net="sum", gross=lambda s: s.abs().sum()).reset_index()
    g["pct_equity"] = g["gross"] / equity
    g["limit"] = limit
    g["breach"] = g["pct_equity"] > limit
    return g.sort_values("gross", ascending=False)


# ---------- Sizing ----------
def kelly_fraction(win_rate: float, payoff: float) -> float:
    return win_rate - (1 - win_rate) / payoff if payoff > 0 else 0.0


def position_size(equity, risk_fraction, entry, stop, contract_size=1.0, quote_fx=1.0, lot_step=0.01):
    """Lots rounded DOWN, so actual risk never exceeds the budget."""
    distance = abs(entry - stop)
    if distance <= 0 or equity <= 0 or risk_fraction <= 0:
        return {"lots": 0.0, "units": 0.0, "notional": 0.0, "risk": 0.0, "budget": 0.0}
    budget = equity * risk_fraction
    lots = math.floor(budget / (distance * contract_size * quote_fx) / lot_step + 1e-9) * lot_step
    units = lots * contract_size
    return {"lots": lots, "units": units, "notional": units * entry * quote_fx,
            "risk": units * distance * quote_fx, "budget": budget}


# ============================================================================
# 6. TRADE LOGS AND EXECUTION COSTS
# ============================================================================
FIELDS = ["open_time", "close_time", "symbol", "side", "volume", "open_price", "close_price",
          "commission", "swap", "profit", "requested_price"]
SYNONYMS = {
    "open_time": ["open_time", "opentime", "time", "entry_time"],
    "close_time": ["close_time", "closetime", "time_1", "exit_time"],
    "symbol": ["symbol", "item", "instrument"],
    "side": ["side", "type", "direction"],
    "volume": ["volume", "lots", "qty", "size"],
    "open_price": ["open_price", "openprice", "price", "entry_price"],
    "close_price": ["close_price", "closeprice", "price_1", "exit_price"],
    "commission": ["commission", "commissions"],
    "swap": ["swap"],
    "profit": ["profit", "pnl", "realized_pnl", "gross_profit"],
    "requested_price": ["requested_price", "request_price", "expected_price", "signal_price"],
}


def _clean(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16")
    else:
        text = data.decode("utf-8-sig", errors="replace")
    if filename.lower().endswith(".json"):
        obj = json.loads(text)
        if isinstance(obj, dict):
            obj = obj.get("trades") or obj.get("deals") or obj.get("trade_history") or []
        df = pd.DataFrame(obj)
    else:
        head = text[:4000].splitlines()[0] if text.strip() else ""
        sep = max(["\t", ";", ","], key=head.count)
        df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [_clean(c) for c in df.columns]      # duplicate "Price.1" becomes price_1
    return df


def guess_mapping(df: pd.DataFrame) -> dict:
    out = {}
    for field, names in SYNONYMS.items():
        out[field] = next((n for n in names if n in df.columns), None)
    return out


def is_deals_format(df) -> bool:
    return "entry" in df.columns and ("position_id" in df.columns or "position" in df.columns)


def _times(s: pd.Series, offset_hours: float) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        t = pd.to_datetime(s, unit="s", errors="coerce")
    else:
        s = s.astype(str).str.replace(r"^(\d{4})\.(\d{2})\.(\d{2})", r"\1-\2-\3", regex=True)
        t = pd.to_datetime(s, errors="coerce", format="mixed")
    if t.dt.tz is not None:
        return t.dt.tz_convert("UTC")
    return (t - pd.Timedelta(hours=offset_hours)).dt.tz_localize("UTC")


def _numbers(s):
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype(str).str.replace(r"[\s ]", "", regex=True), errors="coerce")


def pair_deals(df: pd.DataFrame) -> pd.DataFrame:
    """Turn MT5 history_deals (entry 0=in, 1=out; type 0=buy, 1=sell) into closed positions."""
    pid = "position_id" if "position_id" in df.columns else "position"
    d = df.copy()
    d["entry"] = d["entry"].astype(str).str.lower().replace({"in": "0", "out": "1", "out_by": "3", "inout": "2"})
    d["entry"] = pd.to_numeric(d["entry"], errors="coerce")
    d["type"] = d["type"].astype(str).str.lower().replace({"buy": "0", "sell": "1"})
    d = d[pd.to_numeric(d["type"], errors="coerce").isin([0, 1])]      # drop balance operations
    rows = []
    for _, g in d.groupby(pid, sort=False):
        opens, closes = g[g.entry == 0], g[g.entry.isin([1, 2, 3])]
        if opens.empty or closes.empty:
            continue
        vw = lambda x: np.average(x["price"].astype(float), weights=x["volume"].astype(float))
        row = {"open_time": opens["time"].iloc[0], "close_time": closes["time"].iloc[-1],
               "symbol": opens["symbol"].iloc[0], "side": "buy" if int(opens["type"].iloc[0]) == 0 else "sell",
               "volume": closes["volume"].astype(float).sum(), "open_price": vw(opens), "close_price": vw(closes)}
        for c in ("commission", "swap", "profit", "fee"):
            row[c] = g[c].astype(float).sum() if c in g else 0.0
        row["commission"] += row.pop("fee")
        if "requested_price" in opens:
            row["requested_price"] = opens["requested_price"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def normalize(df: pd.DataFrame, mapping: dict, offset_hours: float = 0.0) -> pd.DataFrame:
    missing = [f for f in ("symbol", "profit") if not mapping.get(f)]
    if not (mapping.get("close_time") or mapping.get("open_time")):
        missing.append("open_time or close_time")
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    out = pd.DataFrame(index=df.index)
    for f in FIELDS:
        col = mapping.get(f)
        if f.endswith("_time"):
            out[f] = _times(df[col], offset_hours) if col else pd.NaT
        elif f in ("symbol", "side"):
            out[f] = df[col].astype(str).str.strip() if col else ""
        else:
            out[f] = _numbers(df[col]) if col else (0.0 if f in ("commission", "swap") else np.nan)
    out["side"] = out["side"].str.lower().replace({"0": "buy", "1": "sell", "0.0": "buy", "1.0": "sell"})
    if mapping.get("side"):
        out = out[out["side"].str.contains("buy|sell|long|short", regex=True)]
    out = out[out["profit"].notna() & (out["symbol"] != "") & (out["symbol"] != "nan")].copy()
    if not mapping.get("open_time"):
        out["open_time"] = out["close_time"]
    if not mapping.get("close_time"):
        out["close_time"] = out["open_time"]
    out[["commission", "swap"]] = out[["commission", "swap"]].fillna(0.0)
    out["net"] = out["profit"] + out["commission"] + out["swap"]     # MT5 reports costs as negatives
    out["session"] = out["open_time"].map(session_of)
    direction = np.where(out["side"].str.contains("sell|short"), -1.0, 1.0)
    out["slippage"] = (out["open_price"] - out["requested_price"]) * direction    # positive = cost
    out["slippage_bps"] = out["slippage"] / out["requested_price"] * 1e4
    return out.sort_values("close_time").reset_index(drop=True)


def parse_log(data: bytes, filename: str, offset_hours: float = 0.0, mapping: dict | None = None) -> pd.DataFrame:
    df = read_table(data, filename)
    if mapping is None and is_deals_format(df):
        df = pair_deals(df)
    return normalize(df, mapping or guess_mapping(df), offset_hours)


def session_of(t) -> str:
    """DST-aware: London 08:00-17:00 local, New York 08:00-17:00 local, Tokyo 09:00-18:00."""
    if pd.isna(t):
        return "Unknown"
    ldn = 8 <= t.tz_convert("Europe/London").hour < 17
    ny = 8 <= t.tz_convert("America/New_York").hour < 17
    if ldn and ny:
        return "London/NY overlap"
    if ldn:
        return "London"
    if ny:
        return "New York"
    return "Asia" if 9 <= t.tz_convert("Asia/Tokyo").hour < 18 else "Off-hours"


def trade_stats(t: pd.DataFrame) -> dict:
    net = t["net"]
    wins, losses = net[net > 0], net[net < 0]
    streak = longest = 0
    for v in net:
        streak = streak + 1 if v < 0 else 0
        longest = max(longest, streak)
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = -losses.mean() if len(losses) else 0.0
    return {"trades": len(t), "net": net.sum(), "win_rate": len(wins) / len(t) if len(t) else 0.0,
            "profit_factor": wins.sum() / -losses.sum() if len(losses) else (np.inf if len(wins) else np.nan),
            "expectancy": net.mean() if len(t) else 0.0, "avg_win": avg_win, "avg_loss": avg_loss,
            "payoff": avg_win / avg_loss if avg_loss else np.nan, "max_loss_streak": longest,
            "costs": t["commission"].sum() + t["swap"].sum()}


def group_stats(t: pd.DataFrame, by) -> pd.DataFrame:
    return pd.DataFrame([{"group": k, **trade_stats(g)} for k, g in t.groupby(by)])


def from_simulator(history: list) -> pd.DataFrame:
    """Closing fills recorded by this app (each carries realised P&L net of commission)."""
    rows = [{"open_time": r["time"], "close_time": r["time"], "symbol": r["symbol"],
             "side": "buy" if r["side"] == "SELL" else "sell",     # side of the position closed
             "volume": r["qty"], "close_price": r["price"], "profit": r["realized_pnl"] + r.get("commission", 0),
             "commission": -r.get("commission", 0)} for r in history if "realized_pnl" in r]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return normalize(df, guess_mapping(df))


# ============================================================================
# 7. OPTIONS
# ============================================================================
def bs(kind, S, K, T, r, sigma, q=0.0):
    """Vectorised. vega/rho per 1 point, theta per calendar day. T <= 0 gives intrinsic value."""
    S = np.asarray(S, dtype=float)
    sign = 1.0 if kind == "call" else -1.0
    if T <= 0 or sigma <= 0:
        price = np.maximum(sign * (S - K), 0.0)
        delta = np.where(sign * (S - K) > 0, sign, 0.0)
        z = np.zeros_like(S)
        return {"price": price, "delta": delta, "gamma": z, "vega": z, "theta": z, "rho": z}
    srt = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + sigma ** 2 / 2) * T) / srt
    d2 = d1 - srt
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    price = sign * (S * disc_q * norm.cdf(sign * d1) - K * disc_r * norm.cdf(sign * d2))
    theta = (-S * disc_q * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
             - sign * r * K * disc_r * norm.cdf(sign * d2) + sign * q * S * disc_q * norm.cdf(sign * d1))
    return {"price": price, "delta": sign * disc_q * norm.cdf(sign * d1),
            "gamma": disc_q * norm.pdf(d1) / (S * srt),
            "vega": S * disc_q * norm.pdf(d1) * np.sqrt(T) / 100,
            "theta": theta / 365, "rho": sign * K * T * disc_r * norm.cdf(sign * d2) / 100}


def option_template(name: str, spot: float) -> pd.DataFrame:
    k = lambda m: round(spot * m, 2)
    legs = {
        "Long call": [("call", 1, 1.0)], "Long put": [("put", 1, 1.0)],
        "Bull call spread": [("call", 1, 1.0), ("call", -1, 1.08)],
        "Bear put spread": [("put", 1, 1.0), ("put", -1, 0.92)],
        "Long straddle": [("call", 1, 1.0), ("put", 1, 1.0)],
        "Long strangle": [("put", 1, 0.95), ("call", 1, 1.05)],
        "Iron condor": [("put", 1, 0.90), ("put", -1, 0.95), ("call", -1, 1.05), ("call", 1, 1.10)],
        "Call butterfly": [("call", 1, 0.95), ("call", -2, 1.0), ("call", 1, 1.05)],
        "Covered call": [("stock", 1, 1.0), ("call", -1, 1.05)],
    }[name]
    return pd.DataFrame([{"type": t, "qty": q, "strike": k(m), "iv_pct": 25.0, "premium": None} for t, q, m in legs])


def option_value(legs, S, T, r, q=0.0, iv_shift=0.0):
    """Position value and Greeks per 1 unit of underlying (multiply by contract size outside)."""
    S = np.asarray(S, dtype=float)
    total = {k: np.zeros_like(S) for k in ("price", "delta", "gamma", "vega", "theta", "rho")}
    for leg in legs:
        if leg["type"] == "stock":
            total["price"] = total["price"] + leg["qty"] * S
            total["delta"] = total["delta"] + leg["qty"]
            continue
        g = bs(leg["type"], S, leg["strike"], T, r, max(leg.get("iv", 0) + iv_shift, 0.001), q)
        for key in total:
            total[key] = total[key] + leg["qty"] * g[key]
    return total


def entry_cost(legs, spot, T, r, q=0.0):
    """Net debit (+) or credit (-). Uses the entered premium, else the model price."""
    cost = 0.0
    for leg in legs:
        prem = leg.get("premium")
        if prem is None or pd.isna(prem):
            prem = spot if leg["type"] == "stock" else float(bs(leg["type"], spot, leg["strike"], T, r, leg["iv"], q)["price"])
        cost += leg["qty"] * prem
    return cost


def expiry_profile(legs, cost):
    """Exact max profit / loss and breakevens: expiry payoff is linear between strikes."""
    knots = sorted({0.0, *[leg["strike"] for leg in legs if leg["type"] != "stock"]})
    far = (knots[-1] or 1.0) * 3 + 1000
    xs = np.array(knots + [far])
    ys = option_value(legs, np.maximum(xs, 1e-12), 0, 0)["price"] - cost
    slope = sum(leg["qty"] for leg in legs if leg["type"] in ("call", "stock"))
    max_profit = np.inf if slope > 1e-9 else float(ys.max())
    max_loss = -np.inf if slope < -1e-9 else float(ys.min())
    breakevens = []
    for x0, x1, y0, y1 in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
        if y0 == 0 and x0 > 0:
            breakevens.append(float(x0))
        elif y0 * y1 < 0:
            breakevens.append(float(x0 - y0 * (x1 - x0) / (y1 - y0)))
    return max_profit, max_loss, sorted(set(round(b, 4) for b in breakevens))


# ============================================================================
# 8. VALUATION
# ============================================================================
def _row(frame, *names):
    """Annual series (newest first) for the first matching statement line."""
    if frame is None or getattr(frame, "empty", True):
        return pd.Series(dtype=float)
    for n in names:
        if n in frame.index:
            s = pd.to_numeric(frame.loc[n], errors="coerce").dropna()
            if len(s):
                return s.sort_index(ascending=False)
    return pd.Series(dtype=float)


def extract(data: dict) -> dict:
    info, inc, bal, cf = data["info"], data["income"], data["balance"], data["cashflow"]
    first = lambda s, d=np.nan: float(s.iloc[0]) if len(s) else d
    fcf = _row(cf, "Free Cash Flow")
    if fcf.empty:
        op, capex = _row(cf, "Operating Cash Flow"), _row(cf, "Capital Expenditure")
        fcf = (op + capex).dropna().sort_index(ascending=False)    # capex is negative
    return {
        "name": info.get("shortName", ""), "sector": info.get("sector", ""),
        "price": info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose"),
        "currency": info.get("currency", "USD"), "financial_currency": info.get("financialCurrency") or info.get("currency", "USD"),
        "market_cap": info.get("marketCap"), "shares": info.get("impliedSharesOutstanding") or info.get("sharesOutstanding"),
        "beta": info.get("beta") or 1.0, "ev": info.get("enterpriseValue"),
        "fcf": fcf, "revenue": first(_row(inc, "Total Revenue")), "ebitda": first(_row(inc, "EBITDA", "Normalized EBITDA")),
        "interest": abs(first(_row(inc, "Interest Expense", "Interest Expense Non Operating"), 0.0)),
        "tax_rate": first(_row(inc, "Tax Rate For Calcs"), 0.21),
        "debt": first(_row(bal, "Total Debt"), 0.0),
        "cash": first(_row(bal, "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"), 0.0),
        "pe": info.get("trailingPE"), "fwd_pe": info.get("forwardPE"),
    }


def wacc(beta, rf, erp, cost_of_debt, tax, market_cap, debt):
    cost_equity = rf + beta * erp
    total = market_cap + debt
    value = cost_equity * market_cap / total + cost_of_debt * (1 - tax) * debt / total
    return value, cost_equity


def dcf(fcf0, growth, terminal_g, rate, debt, cash, shares, years=5):
    """Growth fades linearly from `growth` to `terminal_g` over the forecast."""
    if rate <= terminal_g:
        return None
    rates = np.linspace(growth, terminal_g, years)
    flows = fcf0 * np.cumprod(1 + rates)
    disc = (1 + rate) ** np.arange(1, years + 1)
    pv = float((flows / disc).sum())
    tv = flows[-1] * (1 + terminal_g) / (rate - terminal_g)
    pv_tv = float(tv / disc[-1])
    ev = pv + pv_tv
    return {"flows": flows, "pv_flows": pv, "pv_terminal": pv_tv, "ev": ev,
            "per_share": (ev - debt + cash) / shares, "terminal_share": pv_tv / ev if ev else np.nan}


def sensitivity(fcf0, growth, debt, cash, shares, rates, terminal_gs):
    table = {}
    for g in terminal_gs:
        table[f"g {g:.1%}"] = [(dcf(fcf0, growth, g, w, debt, cash, shares) or {}).get("per_share", np.nan) for w in rates]
    return pd.DataFrame(table, index=[f"WACC {w:.1%}" for w in rates])


def implied_growth(price, fcf0, terminal_g, rate, debt, cash, shares):
    """Reverse DCF: starting growth rate the market price requires."""
    f = lambda g: dcf(fcf0, g, terminal_g, rate, debt, cash, shares)["per_share"] - price
    try:
        return float(brentq(f, -0.5, 1.5))
    except (ValueError, TypeError):
        return None


# ============================================================================
# 9. MACRO REGIME
# ============================================================================
def series_change(s: pd.Series, days=20, pct=True):
    s = s.dropna()
    if len(s) <= days:
        return np.nan
    return float(s.iloc[-1] / s.iloc[-1 - days] - 1) if pct else float(s.iloc[-1] - s.iloc[-1 - days])


def classify(m: dict):
    """m holds latest readings and 20-day changes; missing values are NaN and are skipped."""
    rules = {
        "Risk-On": [
            ("VIX below 18", "vix", lambda v: v < 18),
            ("VIX term structure in contango (VIX/VIX3M < 0.95)", "vix_ratio", lambda v: v < 0.95),
            ("S&P 500 above its 50-day average", "spx_vs_50d", lambda v: v > 0),
            ("High-yield spread stable or narrowing", "hy_chg", lambda v: v <= 0.10),
        ],
        "Stagflation": [
            ("Breakeven inflation rising (20d)", "breakeven_chg", lambda v: v > 0.05),
            ("Oil up more than 5% (20d)", "oil_chg", lambda v: v > 0.05),
            ("Gold up (20d)", "gold_chg", lambda v: v > 0.02),
            ("S&P 500 falling (20d)", "spx_chg", lambda v: v < -0.02),
        ],
        "Liquidity Squeeze": [
            ("VIX above 25", "vix", lambda v: v > 25),
            ("VIX term structure inverted (VIX/VIX3M > 1)", "vix_ratio", lambda v: v > 1),
            ("DXY up more than 1.5% (20d)", "dxy_chg", lambda v: v > 0.015),
            ("High-yield spread up more than 50bp (20d)", "hy_chg", lambda v: v > 0.50),
        ],
    }
    detail, scores = [], {}
    for regime, items in rules.items():
        hits = seen = 0
        for label, key, test in items:
            v = m.get(key, np.nan)
            ok = None if v is None or np.isnan(v) else bool(test(v))
            if ok is not None:
                seen += 1
                hits += ok
            detail.append({"regime": regime, "rule": label, "met": "—" if ok is None else ("✅" if ok else "❌")})
        scores[regime] = hits / seen if seen >= 2 else np.nan
    valid = {k: v for k, v in scores.items() if not np.isnan(v)}
    if not valid:
        label = "Insufficient data"
    else:
        best = max(valid, key=valid.get)
        tied = sum(v == valid[best] for v in valid.values()) > 1
        label = best if valid[best] >= 0.75 and not tied else "Mixed / Transition"
    return label, scores, pd.DataFrame(detail)


# ============================================================================
# 10. UI HELPERS
# ============================================================================
UP, DOWN = "#00d4aa", "#ff5c77"


def get_state():
    return st.session_state.state


def money(x, signed=False):
    if x is None or pd.isna(x):
        return "n/a"
    sign = "-" if x < 0 else ("+" if signed else "")
    return f"{sign}${abs(x):,.0f}"


def chart(fig, height=420, **kwargs):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10))
    return st.plotly_chart(fig, width="stretch", **kwargs)


def bound(widget, label, key, default, **kwargs):
    """A URL-bound widget that also keeps its value when you switch pages.
    (Our own copy is used because persist_state + bind lost values on the first switch after a URL load.)"""
    keep = f"_keep_{key}"
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(keep, default)
    value = widget(label, key=key, bind="query-params", **kwargs)
    st.session_state[keep] = value
    return value


def parse_symbols(text):
    return list(dict.fromkeys(normalize_symbol(s) for s in text.split(",") if s.strip()))


def set_focus(symbol):
    if symbol:
        st.session_state.focus = symbol


def book_selector():
    """Choose live positions or a bookmarkable what-if mix. Returns (exposures in USD, equity)."""
    s = get_state()
    equity = portfolio_value(s)
    source = bound(st.segmented_control, "Portfolio to analyse", "src",
                   "My positions" if s["positions"] else "What-if portfolio",
                   options=["My positions", "What-if portfolio"], required=True)
    if source == "My positions":
        h = holdings(s)
        if h.empty:
            st.info("You have no open positions. Switch to **What-if portfolio** or place an order.")
            st.stop()
        return h.groupby("symbol")["exposure"].sum(), equity

    c1, c2 = st.columns([3, 2])
    with c1:
        tickers = bound(st.text_input, "Tickers (comma separated)", "tickers", "SPY,QQQ,GLD,SLV,TLT,BTC-USD")
    with c2:
        weights = bound(st.text_input, "Weights % (negative = short)", "weights", "30,20,15,10,20,5")
    syms = parse_symbols(tickers)
    try:
        w = [float(x) / 100 for x in weights.split(",") if x.strip()]
    except ValueError:
        st.error("Weights must be numbers separated by commas.")
        st.stop()
    if not syms or len(w) != len(syms):
        st.error(f"Enter one weight per ticker ({len(syms)} tickers, {len(w)} weights).")
        st.stop()
    st.caption("Bookmark this setup by adding this to the page address:")
    st.code("?" + urlencode({"src": source, "tickers": tickers, "weights": weights}), language=None)
    return pd.Series(w, index=syms) * equity, equity


def load_prices(symbols, extra=("SPY",), start="2007-01-01"):
    """USD prices for symbols; stops the page with a clear message if any holding has no data."""
    px = get_usd_history([*symbols, *extra], start)
    missing = [s for s in symbols if s not in px]
    if missing:
        st.error(f"No price history for: {', '.join(missing)}. Check the tickers or retry shortly "
                 "(Yahoo Finance sometimes rate-limits shared servers).")
        st.stop()
    return px


# ============================================================================
# 11. PAGES
# ============================================================================
def page_overview():
    s = get_state()
    watch = bound(st.text_input, "Watchlist (comma separated)", "watch", "XAUUSD,XAGUSD,EURUSD,DXY,BTC,SPY")


    @st.fragment(run_every="30s")        # only this block reruns on the timer
    def live_quotes(symbols):
        with st.grid(min_column_width=170):
            for sym in symbols[:12]:
                q = get_quote(sym)
                if q:
                    st.metric(sym, f"{q['price']:,.4f}" if q["price"] < 10 else f"{q['price']:,.2f}",
                              f"{q['change_pct']:+.2f}%", border=True)
                else:
                    st.metric(sym, "n/a", border=True)
        st.caption(f"Quotes refreshed {pd.Timestamp.now(tz='Africa/Nairobi'):%H:%M:%S} EAT (every 30s)")


    live_quotes(parse_symbols(watch))

    h = holdings(s)
    equity = portfolio_value(s)
    summary_gross = h["exposure"].abs().sum() if not h.empty else 0
    with st.grid(min_column_width=190):
        st.metric("Total Equity", money(equity), f"{equity / STARTING_CAPITAL - 1:+.2%}", border=True)
        st.metric("Cash", money(s["cash"]), border=True)
        st.metric("Gross Exposure", money(summary_gross), border=True)
        st.metric("Net Exposure", money(h["exposure"].sum() if not h.empty else 0), border=True)
        st.metric("Realized P&L", money(s.get("realized_pnl", 0), signed=True), border=True)
        st.metric("Financing Paid", money(s.get("financing_paid", 0)), border=True)

    if not h.empty and h["stale"].any():
        st.warning("No live quote for: " + ", ".join(h.loc[h.stale, "symbol"]) + " (valued at cost).")

    curve = pd.DataFrame(s["equity_curve"])
    curve["date"] = pd.to_datetime(curve["date"], format="ISO8601")
    if len(curve) > 2:
        fig = go.Figure(go.Scatter(x=curve["date"], y=curve["equity"], name="Equity", line=dict(color=UP, width=2.5)))
        fig.add_hline(y=STARTING_CAPITAL, line_dash="dot", line_color="gray", annotation_text="Starting capital")
        fig.update_layout(title="Fund equity curve", hovermode="x unified")
        chart(fig)
    else:
        st.info("The equity curve appears after a few trades or daily snapshots.")

    if not h.empty:
        fig = go.Figure(go.Pie(labels=h["symbol"] + " (" + h["type"] + ")", values=h["exposure"].abs(), hole=0.45))
        fig.update_layout(title="Allocation by gross exposure")
        chart(fig, height=360)


def page_positions():
    s = get_state()
    h = holdings(s)
    if h.empty:
        st.info("No open positions. Place trades from the sidebar.")
        st.stop()

    equity = portfolio_value(s)
    settings = s["settings"]
    e = exposure_summary(h, equity, total_margin_used(s))
    with st.grid(min_column_width=170):
        st.metric("Gross (Long + |Short|)", money(e["gross"]), border=True)
        st.metric("Net (Long − |Short|)", money(e["net"]), f"{e['net_pct']:.0%} of equity", delta_color="off", border=True)
        st.metric("Long", money(e["long"]), border=True)
        st.metric("Short", money(e["short"]), border=True)
        st.metric("Gross leverage", f"{e['gross_lev']:.2f}x", border=True)
        st.metric("Margin / equity", f"{e['margin_util']:.1%}", border=True)
    if e["gross_lev"] > settings["max_gross_leverage"]:
        st.error(f"Gross leverage is above your {settings['max_gross_leverage']:.1f}x limit.")

    st.subheader("Open positions")
    st.caption("Click a row (or a bar below) to focus that asset's drawdown, correlation and news.")


    def pick_row():
        rows = st.session_state.pos_table.selection.rows
        if rows:
            set_focus(h.iloc[rows[0]]["symbol"])


    def pick_bar():
        points = st.session_state.exp_bar.selection.points
        if points:
            set_focus(points[0]["y"])


    view = h.drop(columns=["key", "stale"])
    st.dataframe(view, key="pos_table", on_select=pick_row, selection_mode="single-row", hide_index=True, width="stretch",
                 column_config={"exposure": st.column_config.NumberColumn("Exposure $", format="%.0f"),
                                "upnl": st.column_config.NumberColumn("Unrealized P&L $", format="%+.0f"),
                                "margin": st.column_config.NumberColumn("Margin $", format="%.0f"),
                                "price": st.column_config.NumberColumn("Last", format="%.4f")})

    by_symbol = h.groupby("symbol")["exposure"].sum().sort_values()
    fig = go.Figure(go.Bar(x=by_symbol.values, y=by_symbol.index, orientation="h",
                           marker_color=[UP if v > 0 else DOWN for v in by_symbol.values]))
    fig.update_layout(title="Signed exposure by symbol (click a bar)")
    chart(fig, height=max(250, 40 * len(by_symbol) + 80), key="exp_bar", on_select=pick_bar, selection_mode="points")

    st.subheader("Concentration limits")
    tabs = st.tabs(["Single name", "Asset class", "Sector", "Currency"])
    for tab, (col, limit) in zip(tabs, [("symbol", "max_position_pct"), ("asset_class", "max_class_pct"),
                                        ("sector", "max_sector_pct"), ("currency", "max_currency_pct")]):
        with tab:
            table = concentration(h, equity, col, settings[limit])
            if table["breach"].any():
                st.warning("Limit breached: " + ", ".join(table.loc[table.breach, col].astype(str)))
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"net": st.column_config.NumberColumn(format="%.0f"),
                                        "gross": st.column_config.NumberColumn(format="%.0f"),
                                        "pct_equity": st.column_config.NumberColumn("% equity", format="percent"),
                                        "limit": st.column_config.NumberColumn(format="percent")})

    # ---------- Focus panel ----------
    st.divider()
    symbols = sorted(h["symbol"].unique())
    if st.session_state.get("focus", st.session_state.get("_keep_focus")) not in symbols and "focus" not in st.query_params:
        st.session_state.focus = symbols[0]
    focus = bound(st.selectbox, "Focused asset", "focus", symbols[0], options=symbols)
    px = get_usd_history([*symbols, "SPY"], start=str((pd.Timestamp.today() - pd.DateOffset(years=2)).date()))
    if focus not in px:
        st.warning("No price history for this asset.")
        st.stop()
    left, right = st.columns(2)
    with left:
        price = px[focus].dropna()
        dd = underwater(price)
        fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=DOWN)))
        fig.update_layout(title=f"{focus} drawdown (2y, max {dd.min():.1%})", yaxis_tickformat=".0%")
        chart(fig, height=300)
    with right:
        rets = to_returns(px)
        others = rets.tail(90).corr()[focus].drop(focus).sort_values()
        fig = go.Figure(go.Bar(x=others.values, y=others.index, orientation="h", marker_color="#4c9aff"))
        fig.update_layout(title="90-day correlation with book & SPY", xaxis_range=[-1, 1])
        chart(fig, height=300)

    st.subheader(f"News: {focus}")
    items = get_news(focus)
    if not items:
        st.caption("No headlines returned.")
    for n in items:
        st.link_button(f"{n['title']}  —  {n['source']} {n['date']}", n["url"], width="stretch")


def page_risk_lab():
    exposures, equity = book_selector()
    syms = list(exposures.index)
    prices = load_prices(syms)
    returns = to_returns(prices)
    recent = returns[returns.index >= returns.index[-1] - pd.DateOffset(years=3)]
    if len(recent[syms].dropna()) < 120:
        st.error("Fewer than 120 overlapping days of history; risk estimates would be meaningless.")
        st.stop()

    tab_var, tab_stress, tab_corr, tab_dd = st.tabs(["VaR / CVaR", "Stress tests", "Correlation & beta", "Drawdown"])

    with tab_var:
        c1, c2, c3 = st.columns(3)
        conf = c1.select_slider("Confidence", [0.90, 0.95, 0.975, 0.99], value=0.95, format_func=lambda v: f"{v:.1%}")
        dist = c2.selectbox("Monte Carlo distribution", ["Student-t", "Normal"], help="Student-t has fatter tails.")
        paths = c3.select_slider("Simulation paths", [5000, 10000, 20000, 50000], value=20000)
        rows, mc_pnl = [], None
        for h in (1, 10):
            var_h, cvar_h = historical_var(horizon_pnl(recent, exposures, h), conf)
            var_p, cvar_p = parametric_var(pnl_series(recent, exposures), conf, h)
            var_m, cvar_m, pnl = monte_carlo_var(recent, exposures, conf, h, n=paths, dist=dist)
            mc_pnl = pnl if h == 1 else mc_pnl
            for method, v, cv in [("Historical", var_h, cvar_h), ("Parametric", var_p, cvar_p), ("Monte Carlo", var_m, cvar_m)]:
                rows.append({"Horizon": f"{h}-day", "Method": method, "VaR $": v, "CVaR $": cv,
                             "VaR % equity": v / equity, "CVaR % equity": cv / equity})
        money_col, pct_col = st.column_config.NumberColumn(format="%.0f"), st.column_config.NumberColumn(format="percent")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"VaR $": money_col, "CVaR $": money_col, "VaR % equity": pct_col, "CVaR % equity": pct_col})
        var1, cvar1 = historical_var(pnl_series(recent, exposures), conf)
        fig = go.Figure()
        fig.add_histogram(x=pnl_series(recent, exposures), name="Historical", histnorm="probability density", opacity=0.6, nbinsx=80)
        fig.add_histogram(x=mc_pnl, name="Monte Carlo", histnorm="probability density", opacity=0.5, nbinsx=120)
        fig.add_vline(x=-var1, line_color=DOWN, annotation_text="VaR")
        fig.add_vline(x=-cvar1, line_color=DOWN, line_dash="dot", annotation_text="CVaR", annotation_position="top left")
        fig.update_layout(title="1-day P&L distribution (USD)", barmode="overlay")
        chart(fig)
        st.caption(f"Based on {len(recent[syms].dropna())} days (up to 3 years). Positive figures are losses. "
               "CVaR is the average loss on the days worse than VaR.")

    with tab_stress:
        st.markdown("**Historical replay** of today's exposures through past shocks")
        summary, paths_by_name, details = [], {}, {}
        for name, (start, end) in STRESS_WINDOWS.items():
            table, path = stress_replay(prices, exposures, start, end)
            if table.empty:
                continue
            pnl = table["pnl"].sum()
            summary.append({"Scenario": name, "P&L at end $": pnl, "% equity": pnl / equity,
                            "Worst point $": path.min(), "Proxied assets": int(table["proxied"].sum())})
            paths_by_name[name], details[name] = path, table
        if summary:
            num = st.column_config.NumberColumn(format="%.0f")
            st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch",
                         column_config={"P&L at end $": num, "Worst point $": num,
                                        "% equity": st.column_config.NumberColumn(format="percent")})
            choice = st.selectbox("Scenario detail", list(details))
            path = paths_by_name[choice]
            fig = go.Figure(go.Scatter(x=path.index, y=path, fill="tozeroy", line=dict(color=DOWN)))
            fig.update_layout(title=f"{choice}: cumulative P&L path (USD)")
            chart(fig, height=300)
            st.dataframe(details[choice], hide_index=True, width="stretch",
                         column_config={"move": st.column_config.NumberColumn(format="percent"),
                                        "exposure": st.column_config.NumberColumn(format="%.0f"),
                                        "pnl": st.column_config.NumberColumn(format="%+.0f")})
            st.caption("Proxied = the asset lacked data then, so beta to SPY × the SPY move was used. Treat those as rough.")

        st.markdown("**Custom shock** — set the move; other assets respond via their 2-year beta to the factors you shock")
        specs = [("XAGUSD %", "SI=F", -15), ("XAUUSD %", "GC=F", 0), ("DXY %", "DX-Y.NYB", 4), ("S&P 500 %", "SPY", 0),
                 ("WTI oil %", "CL=F", 0), ("BTC %", "BTC-USD", 0)]
        shocks = {}
        with st.grid(min_column_width=230):
            for label, sym, default in specs:
                shocks[label] = st.slider(label, -50, 50, default, key=f"shock_{sym}") / 100
            bps = st.slider("US 10Y yield (bps)", -300, 300, 75, 5)
        factor_px = get_history([sym for _, sym, _ in specs] + ["^TNX"], start="2023-01-01")
        missing = [label for label, sym, _ in specs if sym not in factor_px]
        if missing or "^TNX" not in factor_px:
            st.warning("Missing factor data: " + ", ".join(missing or ["10Y yield"]))
        factors = to_returns(factor_px[[c for c in factor_px if c != "^TNX"]], calendar="SPY")
        factors = factors.rename(columns={sym: label for label, sym, _ in specs})
        if "^TNX" in factor_px:       # ^TNX is quoted in percent, so a change of 0.01 = 1bp
            tnx = factor_px["^TNX"].reindex(factor_px.index.union(factors.index)).ffill().reindex(factors.index)
            factors["10Y bps"] = tnx.diff() * 100
            shocks["10Y bps"] = bps
        result = custom_shock(returns.tail(504), factors, shocks, exposures, {label: sym for label, sym, _ in specs})
        total = result["pnl"].sum()
        st.metric("Estimated P&L under shock", money(total, signed=True), f"{total / equity:+.2%} of equity")
        st.dataframe(result, hide_index=True, width="stretch",
                     column_config={"move": st.column_config.NumberColumn(format="percent"),
                                    "exposure": st.column_config.NumberColumn(format="%.0f"),
                                    "pnl": st.column_config.NumberColumn(format="%+.0f")})
        st.caption("A linear estimate from daily betas. Real crises move further and correlations change.")

    with tab_corr:
        c1, c2 = st.columns([1, 3])
        window = c1.radio("Window", [30, 90], horizontal=True, format_func=lambda d: f"{d}d")
        dates = [d.date() for d in returns.index[-750:]]
        end = c2.select_slider("Window ending", dates, value=dates[-1])
        cols = list(dict.fromkeys(syms + ["SPY"]))
        corr = correlation_at(returns[cols], window, pd.Timestamp(end))
        chart(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f",
                           title=f"{window}-day correlation"), height=max(380, 45 * len(cols)))
        if len(syms) > 1:
            fig = go.Figure()
            for w in (30, 90):
                avg = average_correlation(returns[syms].tail(750), w)
                fig.add_scatter(x=avg.index, y=avg, name=f"{w}d")
            fig.update_layout(title="Average pairwise correlation (spikes = diversification breaking down)")
            chart(fig, height=300)
        port = pnl_series(returns, exposures) / equity
        fig = go.Figure()
        for w in (30, 90):
            b = rolling_beta(port.tail(750), returns["SPY"], w)
            fig.add_scatter(x=b.index, y=b, name=f"{w}d")
        fig.update_layout(title="Rolling portfolio beta to SPY")
        chart(fig, height=300)

    with tab_dd:
        source = st.radio("Equity series", ["Current mix, backtested", "My recorded equity curve"], horizontal=True)
        if source.startswith("Current"):
            years = st.slider("Years", 1, 15, 3)
            port = (pnl_series(returns, exposures) / equity)
            port = port[port.index >= port.index[-1] - pd.DateOffset(years=years)]
            curve = equity * (1 + port).cumprod()
            st.caption("Hypothetical: today's weights rebalanced daily, with no financing or trading costs.")
        else:
            raw = pd.DataFrame(get_state()["equity_curve"])
            raw["date"] = pd.to_datetime(raw["date"], format="ISO8601")
            curve = raw.set_index("date")["equity"].sort_index().resample("B").last().dropna()
        if len(curve) < 20:
            st.info("Need at least 20 daily points. Your recorded curve gains one per day you open the app with positions.")
        else:
            m = performance_ratios(curve)
            eps = drawdown_episodes(curve)
            longest = eps["recovery_days"].max() if not eps.empty else np.nan
            with st.grid(min_column_width=150):
                for label, value in [("CAGR", f"{m['cagr']:.1%}"), ("Volatility", f"{m['vol']:.1%}"),
                                     ("Max drawdown", f"{m['max_dd']:.1%}"), ("Sharpe (rf=0)", f"{m['sharpe']:.2f}"),
                                     ("Sortino", f"{m['sortino']:.2f}"), ("Calmar", f"{m['calmar']:.2f}"),
                                     ("Longest recovery", "n/a" if pd.isna(longest) else f"{longest:.0f} days")]:
                    st.metric(label, value, border=True)
            fig = go.Figure(go.Scatter(x=curve.index, y=curve, name="Equity", line=dict(color=UP)))
            fig.update_layout(title="Equity curve")
            chart(fig, height=300)
            dd = underwater(curve)
            fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=DOWN)))
            fig.update_layout(title="Underwater curve", yaxis_tickformat=".0%")
            chart(fig, height=280)
            st.dataframe(eps.head(10), hide_index=True, width="stretch",
                         column_config={"depth": st.column_config.NumberColumn(format="percent")})


def page_optimizer():
    exposures, equity = book_selector()
    syms = list(exposures.index)
    if len(syms) < 2:
        st.info("Optimisation needs at least two assets.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    years = c1.slider("Lookback (years)", 1, 10, 3)
    rf = c2.number_input("Risk-free rate %", value=4.0, step=0.25) / 100
    shrink = c3.slider("Return shrinkage", 0.0, 1.0, 0.5, 0.1, help="1.0 ignores differences in past returns.")
    cap = c4.slider("Default max weight %", 10, 100, 60, 5)

    st.markdown("**Weight constraints** (negative minimum allows shorting)")
    bounds = st.data_editor(pd.DataFrame({"asset": syms, "min %": 0.0, "max %": float(cap)}), hide_index=True,
                            disabled=["asset"], width="stretch", key=f"bounds_{'_'.join(syms)}_{cap}")
    lb, ub = bounds["min %"].fillna(0).values / 100, bounds["max %"].fillna(cap).values / 100
    problem = check_bounds(lb, ub)
    if problem:
        st.error(problem)
        st.stop()

    returns = to_returns(load_prices(syms))[syms].dropna()
    returns = returns[returns.index >= returns.index[-1] - pd.DateOffset(years=years)]
    if len(returns) < 120:
        st.error("Not enough overlapping history.")
        st.stop()
    mu, cov = estimate_moments(returns, shrink_mean=shrink)

    solutions = {"Max Sharpe": max_sharpe(mu, cov, lb, ub, rf),
                 "Risk Parity": risk_parity(cov, lb, ub),
                 "Min Variance": min_variance(mu, cov, lb, ub)}
    failed = [k for k, v in solutions.items() if v is None]
    if failed:
        st.warning("Solver did not converge for: " + ", ".join(failed))
    solutions = {k: v for k, v in solutions.items() if v is not None}
    current = exposures.values / equity

    frontier = efficient_frontier(mu, cov, lb, ub)


    def stats_for(name, w):
        r, v, sh = port_stats(w, mu, cov, rf)
        if name == "Current":          # uninvested cash earns (borrowed cash costs) the risk-free rate
            r += (1 - w.sum()) * rf
            sh = (r - rf) / v if v > 0 else np.nan
        return r, v, sh


    fig = go.Figure()
    if not frontier.empty:
        fig.add_scatter(x=frontier["vol"], y=frontier["ret"], mode="lines", name="Efficient frontier", line=dict(color=UP))
    vol = np.sqrt(np.diag(cov))
    fig.add_scatter(x=vol, y=mu, mode="markers+text", text=syms, textposition="top center", name="Assets")
    points = {**solutions, "Current": current}
    for (name, w), symbol in zip(points.items(), ["star", "diamond", "square", "x"]):
        r, v, _ = stats_for(name, w)
        fig.add_scatter(x=[v], y=[r], mode="markers", name=name, marker=dict(size=14, symbol=symbol))
    fig.update_layout(title="Efficient frontier (annualised)", xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                      xaxis_title="Volatility", yaxis_title="Expected return")
    chart(fig, height=480)

    stats = []
    for name, w in points.items():
        r, v, sh = stats_for(name, w)
        stats.append({"Portfolio": name, "Return": r, "Volatility": v, "Sharpe": sh})
    pct = st.column_config.NumberColumn(format="percent")
    st.dataframe(pd.DataFrame(stats), hide_index=True, width="stretch",
                 column_config={"Return": pct, "Volatility": pct, "Sharpe": st.column_config.NumberColumn(format="%.2f")})

    st.subheader("Weights")
    weights = pd.DataFrame({"Current": current, **solutions}, index=syms)
    st.dataframe(weights.style.format("{:.1%}"), width="stretch")
    if "Risk Parity" in solutions:
        share = risk_contributions(solutions["Risk Parity"], cov)
        st.caption("Risk Parity risk contributions: " + ", ".join(f"{s} {x:.0%}" for s, x in zip(syms, share))
                   + ". Unequal values mean your weight limits prevent true parity.")

    target = st.selectbox("Trades needed to reach", list(solutions)) if solutions else None
    if target:
        delta = (solutions[target] - current) * equity
        last = load_prices(syms).ffill().iloc[-1][syms].values
        st.dataframe(pd.DataFrame({"asset": syms, "trade $": delta.round(0), "approx units (USD price)": (delta / last).round(4)}),
                     hide_index=True, width="stretch")
    st.caption("Optimisers are very sensitive to past returns. Treat output as a discussion point, not an instruction.")


def page_attribution():
    exposures, equity = book_selector()

    st.markdown("**Benchmark** (weights are rescaled to 100%)")
    default = pd.DataFrame({"asset_class": ["Equity", "Bonds", "Commodity", "Crypto", "FX", "Cash"],
                            "proxy": ["SPY", "AGG", "DBC", "BTC-USD", "UUP", "BIL"],
                            "weight %": [60.0, 30.0, 10.0, 0.0, 0.0, 0.0]})
    bench = st.data_editor(default, hide_index=True, disabled=["asset_class"], width="stretch")
    period = st.segmented_control("Period", ["1M", "3M", "6M", "1Y", "3Y"], default="6M", required=True)
    months = {"1M": 1, "3M": 3, "6M": 6, "1Y": 12, "3Y": 36}[period]

    syms = list(exposures.index)
    proxies = [normalize_symbol(p) for p in bench["proxy"]]
    bench["proxy"] = proxies
    prices = load_prices(syms, extra=[*proxies, "SPY"])
    absent = [p for p in proxies if p not in prices]
    if absent:
        st.error("No data for benchmark proxy: " + ", ".join(absent))
        st.stop()
    cut = prices.index[-1] - pd.DateOffset(months=months)
    window = prices.ffill(limit=5)[prices.index >= cut]
    if window[syms + proxies].iloc[0].isna().any():
        st.error("Some assets have no price at the start of this period. Choose a shorter one.")
        st.stop()
    total_ret = window.iloc[-1] / window.iloc[0] - 1

    weights = exposures / equity
    classes = pd.Series({s: asset_class(s) for s in syms}).replace("Index", "Equity")
    port_w = weights.groupby(classes).sum().to_dict()
    contrib = (weights * total_ret[syms]).groupby(classes).sum().to_dict()
    cash_w = 1 - weights.sum()                  # uninvested (or borrowed) balance earns the cash proxy
    cash_proxy = bench.loc[bench.asset_class == "Cash", "proxy"].iloc[0]
    port_w["Cash"] = port_w.get("Cash", 0) + cash_w
    contrib["Cash"] = contrib.get("Cash", 0) + cash_w * total_ret[cash_proxy]

    bw = bench.set_index("asset_class")["weight %"].clip(lower=0).fillna(0)
    if bw.sum() <= 0:
        st.error("Benchmark weights must be positive.")
        st.stop()
    bw = bw / bw.sum()
    bench_ret = {row.asset_class: total_ret[row.proxy] for row in bench.itertuples()}
    table = brinson(port_w, contrib, bw.to_dict(), bench_ret)

    rp = sum(contrib.values())
    rb = sum(bw[c] * bench_ret[c] for c in bench_ret)
    eff = table[["allocation", "selection", "interaction"]].sum()
    with st.grid(min_column_width=160):
        st.metric("Portfolio return", f"{rp:+.2%}", border=True)
        st.metric("Benchmark return", f"{rb:+.2%}", border=True)
        st.metric("Allocation effect", f"{eff['allocation']:+.2%}", border=True)
        st.metric("Selection effect", f"{eff['selection']:+.2%}", border=True)
        st.metric("Interaction", f"{eff['interaction']:+.2%}", border=True)

    fig = go.Figure(go.Waterfall(x=["Benchmark", "Allocation", "Selection", "Interaction", "Portfolio"],
                                 measure=["absolute", "relative", "relative", "relative", "total"],
                                 y=[rb, eff["allocation"], eff["selection"], eff["interaction"], 0]))
    fig.update_layout(title=f"Brinson-Fachler attribution ({period})", yaxis_tickformat=".1%")
    chart(fig, height=360)
    pct = {c: st.column_config.NumberColumn(format="percent") for c in table.columns if c != "asset_class"}
    st.dataframe(table, hide_index=True, width="stretch", column_config=pct)
    st.caption("Holds today's weights constant over the period; it does not reconstruct your past trades.")

    st.subheader("Market beta vs alpha")
    returns = to_returns(prices)
    returns = returns[returns.index >= cut]
    port = (returns[syms] @ weights).dropna()
    if len(port) < 40:
        st.info("Choose 3M or longer for the regression.")
    else:
        ab = alpha_beta(port, returns["SPY"], rf=0.04)
        with st.grid(min_column_width=160):
            st.metric("Beta to SPY", f"{ab['beta']:.2f}", border=True)
            st.metric("Alpha (annualised)", f"{ab['alpha_ann']:+.2%}", border=True)
            st.metric("Alpha t-stat", f"{ab['t_stat']:.2f}", border=True)
            st.metric("R²", f"{ab['r2']:.0%}", border=True)
        if abs(ab["t_stat"]) < 2:
            st.info("The t-stat is below 2: this alpha cannot be distinguished from luck.")
        st.caption("Regression of daily excess returns on SPY, assuming a 4% risk-free rate.")


def page_sizer():
    s = get_state()
    equity_now = portfolio_value(s)
    # contract size, quote currency
    INSTRUMENTS = {
        "Stock / ETF / spot unit": (1, "USD"), "FX standard lot (xxx/USD)": (100_000, "USD"),
        "FX standard lot (USD/JPY)": (100_000, "JPY"), "XAUUSD (100 oz)": (100, "USD"),
        "XAGUSD (5,000 oz)": (5000, "USD"), "BTC (1 coin)": (1, "USD"), "ES future (×50)": (50, "USD"),
        "Custom": (1, "USD"),
    }
    st.caption("Check contract specifications with your broker; they differ between brokers.")
    c1, c2 = st.columns(2)
    with c1:
        name = st.selectbox("Instrument", list(INSTRUMENTS), key="instrument", bind="query-params")
        contract, ccy = INSTRUMENTS[name]
        if name == "Custom":
            contract = st.number_input("Contract size (units per lot)", min_value=0.0001, value=1.0)
            ccy = st.text_input("Quote currency", "USD").upper()
        equity = st.number_input("Account equity ($)", value=float(round(equity_now, 2)), step=1000.0)
        lot_step = st.selectbox("Lot step", [0.01, 0.1, 1.0, 0.0001])
    with c2:
        entry = st.number_input("Entry price", value=100.0, format="%.5f")
        stop = st.number_input("Stop-loss price", value=95.0, format="%.5f")
        leverage = st.number_input("Account leverage", min_value=1.0, value=10.0)
    try:
        fx = fx_to_usd(ccy)
    except LookupError:
        st.error(f"No FX rate for {ccy}.")
        st.stop()

    method = st.radio("Risk budget", ["Fixed fractional", "Kelly criterion"], horizontal=True)
    if method == "Fixed fractional":
        risk_frac = st.slider("Risk per trade (%)", 0.1, 5.0, float(s["settings"]["default_risk_pct"] * 100), 0.1) / 100
    else:
        closed = from_simulator(s["trade_history"])
        stats = trade_stats(closed) if len(closed) >= 30 else None
        wr = stats["win_rate"] * 100 if stats else 45.0
        po = stats["payoff"] if stats and stats["payoff"] == stats["payoff"] else 1.8
        a, b, c, d = st.columns(4)
        win = a.number_input("Win rate %", 0.0, 100.0, float(round(wr, 1))) / 100
        payoff = b.number_input("Avg win / avg loss", 0.01, 50.0, float(round(min(max(po, 0.01), 50), 2)))
        multiple = c.slider("Kelly multiple", 0.1, 1.0, 0.25, 0.05)
        ceiling = d.number_input("Hard cap %", 0.1, 10.0, 2.0) / 100
        full = kelly_fraction(win, payoff)
        risk_frac = min(max(full * multiple, 0), ceiling)
        st.write(f"Full Kelly: **{full:.1%}** of equity. Applied risk: **{risk_frac:.2%}**.")
        if full <= 0:
            st.error("These statistics show no edge, so Kelly says do not trade.")
        elif not stats:
            st.caption("Win rate and payoff are placeholders until you have 30 closed trades. Enter your own.")

    r = position_size(equity, risk_frac, entry, stop, contract, fx, lot_step)
    with st.grid(min_column_width=170):
        st.metric("Lots / contracts", f"{r['lots']:,.4f}".rstrip("0").rstrip("."), border=True)
        st.metric("Units", f"{r['units']:,.4f}".rstrip("0").rstrip("."), border=True)
        st.metric("Notional", money(r["notional"]), border=True)
        st.metric("Margin required", money(r["notional"] / leverage), border=True)
        st.metric("Actual risk at stop", money(r["risk"]), f"budget {money(r['budget'])}", delta_color="off", border=True)
    if r["budget"] and not r["lots"]:
        st.warning("The minimum lot step would exceed your risk budget. Skip the trade or use a smaller instrument.")
    if equity > 0 and r["notional"] / equity > s["settings"]["max_position_pct"]:
        st.warning(f"Notional exceeds your max position limit ({s['settings']['max_position_pct']:.0%} of equity).")
    st.caption("Price gaps can fill a stop far worse than its level.")


def page_macro():
    FRED = {"DGS10": "10Y yield", "DGS2": "2Y yield", "DFII10": "10Y real yield (TIPS)",
            "T10YIE": "10Y breakeven inflation", "BAMLH0A0HYM2": "High-yield spread"}
    px = get_history(["SPY", "DX-Y.NYB", "GC=F", "SI=F", "CL=F", "^VIX9D", "^VIX", "^VIX3M", "^VIX6M"],
                            start="2022-01-01")
    fred = {k: get_fred(k) for k in FRED}
    col = lambda s: px[s].dropna() if s in px else fred["DGS10"].iloc[:0]
    last = lambda s: float(s.iloc[-1]) if len(s) else np.nan

    spx, dxy, gold, silver, oil, vix, vix3m = (col(s) for s in ["SPY", "DX-Y.NYB", "GC=F", "SI=F", "CL=F", "^VIX", "^VIX3M"])
    curve = (fred["DGS10"] - fred["DGS2"]).dropna()
    readings = {
        "vix": last(vix), "vix_ratio": last(vix) / last(vix3m),
        "spx_vs_50d": last(spx) / spx.tail(50).mean() - 1 if len(spx) >= 50 else np.nan,
        "spx_chg": series_change(spx), "dxy_chg": series_change(dxy), "gold_chg": series_change(gold),
        "oil_chg": series_change(oil), "hy_chg": series_change(fred["BAMLH0A0HYM2"], pct=False),
        "breakeven_chg": series_change(fred["T10YIE"], pct=False),
    }
    label, scores, detail = classify(readings)
    st.subheader(f"Regime: {label}")
    with st.grid(min_column_width=180):
        for name, score in scores.items():
            st.metric(f"{name} rules met", "n/a" if np.isnan(score) else f"{score:.0%}", border=True)

    gs = (gold / silver).dropna()
    with st.grid(min_column_width=170):
        for name, series, fmt, is_yield in [
                ("10Y real yield", fred["DFII10"], "{:.2f}%", True), ("10Y − 2Y spread", curve, "{:+.2f}%", True),
                ("10Y nominal", fred["DGS10"], "{:.2f}%", True), ("DXY", dxy, "{:.2f}", False),
                ("VIX", vix, "{:.1f}", False), ("Gold / Silver", gs, "{:.1f}", False),
                ("HY spread", fred["BAMLH0A0HYM2"], "{:.2f}%", True)]:
            if len(series) > 20:
                d = series_change(series, pct=not is_yield)
                delta = f"{d * 100:+.0f} bp (20d)" if is_yield else f"{d:+.2%} (20d)"
                st.metric(name, fmt.format(series.iloc[-1]), delta, delta_color="off", border=True)
            else:
                st.metric(name, "n/a", border=True)

    left, right = st.columns(2)
    with left:
        terms = {"9D": "^VIX9D", "1M": "^VIX", "3M": "^VIX3M", "6M": "^VIX6M"}
        vals = {k: last(col(v)) for k, v in terms.items()}
        fig = go.Figure(go.Scatter(x=list(vals), y=list(vals.values()), mode="lines+markers", line=dict(color=UP)))
        fig.update_layout(title="VIX term structure (upward = calm)")
        chart(fig, height=300)
    with right:
        st.dataframe(detail, hide_index=True, width="stretch")

    choices = {"10Y real yield": fred["DFII10"], "10Y − 2Y spread": curve, "Gold / Silver ratio": gs, "DXY": dxy,
               "VIX": vix, "High-yield spread": fred["BAMLH0A0HYM2"]}
    pick = st.selectbox("History", list(choices))
    series = choices[pick].tail(750)
    if len(series):
        fig = go.Figure(go.Scatter(x=series.index, y=series, line=dict(color="#4c9aff")))
        fig.update_layout(title=pick)
        chart(fig, height=320)
        st.caption(f"Latest observation: {series.index[-1]:%d %b %Y}")
    else:
        st.warning("This series is unavailable right now.")
    st.caption("A regime needs at least 75% of its rules met. It is a simple heuristic, not a forecast.")


def page_valuation():
    c1, c2 = st.columns([1, 2])
    with c1:
        ticker = normalize_symbol(bound(st.text_input, "Ticker", "ticker", "AAPL"))
    with c2:
        peers = parse_symbols(bound(st.text_input, "Peers", "peers", "MSFT,GOOGL,META"))
    data = get_fundamentals(ticker)
    if not data:
        st.error("No fundamentals for this ticker (ETFs, FX, crypto and commodities have none).")
        st.stop()
    f = extract(data)
    if not f["shares"] or not f["price"] or f["fcf"].empty:
        st.error("Share count, price or free cash flow is missing from Yahoo for this company.")
        st.stop()

    # Statements may be reported in a different currency from the share price (e.g. ADRs).
    try:
        fx = fx_to_usd(f["financial_currency"]) / fx_to_usd(f["currency"])
    except LookupError:
        st.error("Could not convert the statement currency.")
        st.stop()
    for k in ("revenue", "ebitda", "interest", "debt", "cash"):
        f[k] *= fx
    f["fcf"] = f["fcf"] * fx

    st.subheader(f"{f['name']} — {f['price']:,.2f} {f['currency']}")
    if f["sector"] == "Financial Services":
        st.warning("FCF-based DCF and EV/EBITDA are not meaningful for banks and insurers.")
    history = pd.DataFrame({"Fiscal year end": [d.date() for d in f["fcf"].index], "Free cash flow": f["fcf"].values})
    st.dataframe(history, hide_index=True, column_config={"Free cash flow": st.column_config.NumberColumn(format="compact")})

    c1, c2, c3 = st.columns(3)
    rf = c1.number_input("Risk-free %", value=4.2, step=0.1) / 100
    erp = c2.number_input("Equity risk premium %", value=5.0, step=0.25) / 100
    beta = c3.number_input("Beta", value=float(round(f["beta"], 2)), step=0.05)
    implied_rd = f["interest"] / f["debt"] if f["debt"] > 0 else rf + 0.015
    rd = c1.number_input("Cost of debt %", value=round(float(np.clip(implied_rd, rf, 0.15)) * 100, 2)) / 100
    tax = c2.number_input("Tax rate %", value=round(float(np.clip(f["tax_rate"], 0, 0.4)) * 100, 1)) / 100
    base_fcf = c3.number_input("Base FCF (millions)", value=float(round(f["fcf"].iloc[0] / 1e6, 1))) * 1e6
    growth = c1.slider("Year-1 FCF growth %", -20, 50, 8) / 100
    tg = c2.slider("Terminal growth %", 0.0, 5.0, 2.5, 0.25) / 100

    w, ke = wacc(beta, rf, erp, rd, tax, f["market_cap"], f["debt"])
    if base_fcf <= 0:
        st.warning("Base free cash flow is negative, so a DCF is not usable. Enter a normalised figure.")
    elif w <= tg:
        st.error("WACC must exceed terminal growth.")
    else:
        r = dcf(base_fcf, growth, tg, w, f["debt"], f["cash"], f["shares"])
        implied = implied_growth(f["price"], base_fcf, tg, w, f["debt"], f["cash"], f["shares"])
        with st.grid(min_column_width=170):
            st.metric("WACC", f"{w:.2%}", f"cost of equity {ke:.2%}", delta_color="off", border=True)
            st.metric("DCF value / share", f"{r['per_share']:,.2f}", f"{r['per_share'] / f['price'] - 1:+.0%} vs price", border=True)
            st.metric("Growth the price implies", "n/a" if implied is None else f"{implied:.1%}", border=True)
            st.metric("Value from terminal year+", f"{r['terminal_share']:.0%}", border=True)
        st.markdown("**Sensitivity: value per share**")
        table = sensitivity(base_fcf, growth, f["debt"], f["cash"], f["shares"],
                                      [w + d for d in (-0.02, -0.01, 0, 0.01, 0.02)], [tg - 0.01, tg - 0.005, tg, tg + 0.005, tg + 0.01])
        st.dataframe(table.style.format("{:,.2f}", na_rep="—"), width="stretch")

    st.subheader("Peer multiples")
    rows = []
    for sym in [ticker, *[p for p in peers if p != ticker]][:8]:
        d = get_fundamentals(sym)
        if not d:
            st.caption(f"{sym}: no data")
            continue
        p = extract(d)
        try:
            conv = fx_to_usd(p["financial_currency"]) / fx_to_usd(p["currency"])
        except LookupError:
            continue
        ebitda = p["ebitda"] * conv
        rows.append({"Ticker": sym, "EV/EBITDA": p["ev"] / ebitda if p["ev"] and ebitda > 0 else np.nan,
                     "P/E": p["pe"], "Forward P/E": p["fwd_pe"],
                     "EV/Revenue": p["ev"] / (p["revenue"] * conv) if p["ev"] and p["revenue"] > 0 else np.nan})
    table = pd.DataFrame(rows)
    if not table.empty:
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in table.columns[1:]})
        median = table.loc[table.Ticker != ticker, "EV/EBITDA"].median()
        if pd.notna(median) and f["ebitda"] > 0:
            implied_px = (median * f["ebitda"] - f["debt"] + f["cash"]) / f["shares"]
            st.metric("Price implied by peer median EV/EBITDA", f"{implied_px:,.2f}", f"{implied_px / f['price'] - 1:+.0%} vs price")


def page_options():
    c1, c2, c3 = st.columns(3)
    st.session_state.setdefault("under", "SPY")
    under = c1.text_input("Underlying", key="under", bind="query-params")
    quote = get_quote(under)
    spot = c2.number_input("Spot", min_value=0.0001, value=float(round(quote["price"], 2)) if quote else 100.0, key=f"spot_{under}")
    strategy = c3.selectbox("Strategy", ["Long call", "Long put", "Bull call spread", "Bear put spread", "Long straddle",
                                         "Long strangle", "Iron condor", "Call butterfly", "Covered call"],
                            index=6, key="strategy", bind="query-params")
    c1, c2, c3, c4 = st.columns(4)
    days = c1.slider("Days to expiry", 1, 365, 45)
    r = c2.number_input("Rate %", value=4.0) / 100
    q = c3.number_input("Dividend yield %", value=0.0) / 100
    size = c4.number_input("Contract multiplier × contracts", min_value=1, value=100)

    st.caption("Edit, add or delete legs. qty < 0 is short. Blank premium = model price at entry.")
    table = st.data_editor(option_template(strategy, spot), num_rows="dynamic", hide_index=True, width="stretch",
                           key=f"legs_{under}_{strategy}_{spot}",
                           column_config={"type": st.column_config.SelectboxColumn(options=["call", "put", "stock"], required=True),
                                          "premium": st.column_config.NumberColumn(min_value=0.0)})
    table = table.dropna(subset=["type", "qty", "strike"])
    if table.empty or (table.loc[table["type"] != "stock", "strike"] <= 0).any():
        st.info("Add at least one leg with a positive strike.")
        st.stop()
    legs = [{"type": x.type, "qty": float(x.qty), "strike": float(x.strike),
             "iv": float(x.iv_pct if pd.notna(x.iv_pct) else 25) / 100, "premium": x.premium} for x in table.itertuples()]

    T = days / 365
    cost = entry_cost(legs, spot, T, r, q)
    a, b = st.columns(2)
    elapsed = a.slider("Days passed", 0, days, 0)
    shift = b.slider("Implied volatility shift (points)", -30, 50, 0) / 100
    left = (days - elapsed) / 365

    strikes = [l["strike"] for l in legs if l["type"] != "stock"] or [spot]
    S = np.linspace(min(spot * 0.7, min(strikes) * 0.9), max(spot * 1.3, max(strikes) * 1.1), 241)
    now = option_value(legs, S, left, r, q, shift)
    expiry = option_value(legs, S, 0, r, q)
    max_p, max_l, breakevens = expiry_profile(legs, cost)
    here = option_value(legs, spot, left, r, q, shift)

    money = lambda v: "Unlimited" if np.isinf(v) else f"{v * size:+,.0f}"
    with st.grid(min_column_width=150):
        st.metric("Net premium", f"{abs(cost) * size:,.0f}", "debit" if cost > 0 else "credit", delta_color="off", border=True)
        st.metric("Max profit (expiry)", money(max_p), border=True)
        st.metric("Max loss (expiry)", money(max_l), border=True)
        st.metric("P&L in this scenario", f"{(float(here['price']) - cost) * size:+,.0f}", border=True)
    st.markdown("**Breakeven(s) at expiry:** " + (", ".join(f"{x:,.2f}" for x in breakevens) or "none"))
    with st.grid(min_column_width=150):
        for name, key, fmt in [("Delta", "delta", "{:+,.1f}"), ("Gamma", "gamma", "{:+,.3f}"),
                               ("Vega / vol pt", "vega", "{:+,.1f}"), ("Theta / day", "theta", "{:+,.1f}"),
                               ("Rho / 1%", "rho", "{:+,.1f}")]:
            st.metric(name, fmt.format(float(here[key]) * size), border=True)

    fig = go.Figure()
    fig.add_scatter(x=S, y=(expiry["price"] - cost) * size, name="At expiry", line=dict(color=UP, width=3))
    fig.add_scatter(x=S, y=(now["price"] - cost) * size, name=f"In scenario ({days - elapsed}d left)", line=dict(dash="dash"))
    fig.add_hline(y=0, line_color="gray")
    fig.add_vline(x=spot, line_dash="dot", annotation_text="spot")
    fig.update_layout(title="P&L vs spot", hovermode="x unified")
    chart(fig)

    greek = st.segmented_control("Greek across spot", ["delta", "gamma", "vega", "theta"], default="delta", required=True)
    fig = go.Figure(go.Scatter(x=S, y=now[greek] * size, line=dict(color="#4c9aff")))
    fig.update_layout(title=f"Position {greek}")
    chart(fig, height=300)

    moves = np.arange(-15, 16, 5) / 100
    shifts = np.arange(-10, 21, 5)
    grid = [[(float(option_value(legs, spot * (1 + m), left, r, q, shift + v / 100)["price"]) - cost) * size for m in moves]
            for v in shifts]
    heat = px.imshow(np.round(grid), x=[f"{m:+.0%}" for m in moves], y=[f"{v:+d} vol" for v in shifts], text_auto=",.0f",
                     color_continuous_scale="RdYlGn", color_continuous_midpoint=0, title="P&L: spot move × volatility shift")
    chart(heat)
    st.caption("Black-Scholes assumes European exercise and one flat volatility per leg.")


def page_journal():
    s = get_state()
    source = st.segmented_control("Source", ["Upload MT5 / CSV / JSON", "Simulator trades"],
                                  default="Upload MT5 / CSV / JSON", required=True)
    if source == "Simulator trades":
        trades = from_simulator(s["trade_history"])
        if trades.empty:
            st.info("No closed simulator trades with recorded P&L yet.")
            st.stop()
    else:
        file = st.file_uploader("Trade log (.csv or .json)", type=["csv", "json", "txt"])
        offset = st.number_input("Log time zone: hours ahead of UTC", -12.0, 14.0, 2.0, 0.5,
                                 help="MT5 shows broker server time, often UTC+2 or +3. Use 0 for UTC.")
        if not file:
            st.info("Accepted: closed-trade CSV, an MT5 history report saved as CSV, or MT5 deals "
                "(use tools/mt5_export.py). Add a `requested_price` column to measure slippage.")
            st.stop()
        try:
            data = file.getvalue()
            raw = read_table(data, file.name)
            mapping = None
            if not is_deals_format(raw):
                guess = guess_mapping(raw)
                with st.expander("Column mapping", expanded=not (guess["symbol"] and guess["profit"])):
                    choices = ["(none)", *raw.columns]
                    with st.grid(min_column_width=200):
                        mapping = {f: st.selectbox(f, choices, choices.index(guess[f]) if guess[f] else 0, key=f"map_{f}")
                                   for f in FIELDS}
                    mapping = {k: None if v == "(none)" else v for k, v in mapping.items()}
            trades = parse_log(data, file.name, offset, mapping)
        except Exception as err:     # user files can fail in many ways
            st.error(f"Could not read this file: {err}")
            st.stop()
        if trades.empty:
            st.warning("No closed trades found.")
            st.stop()

    m = trade_stats(trades)
    with st.grid(min_column_width=150):
        for label, val in [("Trades", f"{m['trades']}"), ("Net P&L", f"{m['net']:+,.2f}"),
                           ("Win rate", f"{m['win_rate']:.1%}"), ("Profit factor", f"{m['profit_factor']:.2f}"),
                           ("Expectancy / trade", f"{m['expectancy']:+,.2f}"), ("Payoff ratio", f"{m['payoff']:.2f}"),
                           ("Commission + swap", f"{m['costs']:+,.2f}"), ("Worst losing streak", f"{m['max_loss_streak']}")]:
            st.metric(label, val, border=True)
    if m["trades"] < 30:
        st.warning("Fewer than 30 trades: these statistics are not reliable yet.")
    st.caption("Amounts are in the log's account currency.")

    fig = go.Figure(go.Scatter(x=trades["close_time"], y=trades["net"].cumsum(), line=dict(color=UP)))
    fig.update_layout(title="Cumulative net P&L")
    chart(fig, height=320)

    cols = {"win_rate": st.column_config.NumberColumn(format="percent")}
    for tab, (name, by) in zip(st.tabs(["By session", "By symbol", "By weekday", "By hour (UTC)"]), [
            ("Session", trades["session"]), ("Symbol", trades["symbol"]),
            ("Weekday", trades["open_time"].dt.day_name()), ("Hour", trades["open_time"].dt.hour)]):
        with tab:
            g = group_stats(trades, by)
            fig = go.Figure(go.Bar(x=g["group"].astype(str), y=g["expectancy"],
                                   marker_color=[UP if v > 0 else DOWN for v in g["expectancy"]]))
            fig.update_layout(title=f"Expectancy per trade by {name.lower()}")
            chart(fig, height=280)
            st.dataframe(g[["group", "trades", "net", "win_rate", "profit_factor", "expectancy"]],
                         hide_index=True, width="stretch", column_config=cols)

    st.subheader("Slippage")
    slip = trades.dropna(subset=["slippage"])
    if slip.empty:
        st.info("Slippage needs the price you asked for: include a `requested_price` column.")
    else:
        a, b, c = st.columns(3)
        a.metric("Average (bps, + is cost)", f"{slip['slippage_bps'].mean():+.2f}")
        b.metric("Worst (bps)", f"{slip['slippage_bps'].max():+.2f}")
        c.metric("Trades measured", len(slip))
        st.dataframe(slip.groupby("session")["slippage_bps"].agg(["mean", "max", "count"]), width="stretch")
    with st.expander("All trades"):
        st.dataframe(trades, hide_index=True, width="stretch")
        st.download_button("Download cleaned trades", trades.to_csv(index=False), "trades_clean.csv", "text/csv")


def page_crisis():
    st.caption("Train the exact decision muscles a hedge-fund manager needs when markets break")

    mode = st.radio("Choose Training Mode", ["Hard Mode (Live Simulation)", "Decision Training Bank (Scenarios + Written Answers)"], horizontal=True)

    if "game" not in st.session_state:
        st.session_state.game = {
            "active": False, "round": 0, "capital": 1_000_000.0,
            "history": [], "max_rounds": 10, "peak": 1_000_000.0,
            "stress": 0, "consecutive_losses": 0, "process_score": 0
        }
    game = st.session_state.game

    # ========== DECISION TRAINING BANK ==========
    if mode == "Decision Training Bank (Scenarios + Written Answers)":
        st.subheader("Crisis Mindset & Decision Training Bank")
        st.markdown("""
These scenarios are deliberately incomplete — real crises never arrive with full information.  
Write your answer first, then reveal the professional teaching notes.
    """)

        # Training scenarios (selected high-value ones from the bank)
        TRAINING = [
            # Category A – Black Swan
            {"id": "A1", "cat": "Black Swan", "keywords": ["measure", "net", "gross", "beta", "reduce", "hedge", "futures", "etf", "order", "liquidity", "pre-committed"],
             "q": "Markets gap down 8% at the open on a geopolitical shock. Your equity long/short book is +35% net. What are your first three actions in the first 30 minutes, and why that order?",
             "ans": "1. Immediately measure current net, gross, beta and liquidity.\n2. Reduce net exposure toward target (or neutral) via index futures / liquid ETFs — fastest way to cut systemic risk.\n3. Only then review single-name stops.\n\nOrder matters: systemic beta risk kills faster than single-name risk in a gap. Pre-committed playbook beats improvisation."},
            {"id": "A3", "cat": "Black Swan", "keywords": ["cut", "scale", "vol", "risk", "stationarity", "budget", "leverage"],
             "q": "The S&P falls 12% in two sessions. Your quant equity book has a historically stable Sharpe of 1.4. Realised vol has tripled. Do you cut risk, hold, or add? Justify with numbers.",
             "ans": "Cut risk. A historically stable Sharpe assumes stationarity. When realised vol triples, position sizes calibrated to old vol now embed triple the risk. Scale positions so risk contribution returns to budget. Adding into a regime shift without evidence the edge still exists is usually leverage in disguise."},
            {"id": "A6", "cat": "Black Swan", "keywords": ["correlation", "diversification", "stressed", "gross", "hedge", "regime"],
             "q": "Correlations across every risk asset go to 0.95. Your “diversified” multi-strategy book loses 6% in a day. What does this tell you about your risk model, and what do you change tonight?",
             "ans": "Your diversification was conditional on a correlation regime that has disappeared. Tonight: re-estimate risk with stressed correlations (or a simple “all assets move together” scenario), cut gross exposure until the new risk numbers fit the budget, and review whether any “hedges” are actually the same bet."},
            {"id": "A7", "cat": "Black Swan", "keywords": ["pre-committed", "rules", "max", "gross", "net", "authority", "deputy", "automatic"],
             "q": "A black-swan event hits while you are on a plane with no reliable connection for 6 hours. What pre-committed rules should already be running so the fund survives without you?",
             "ans": "Pre-committed rules must already exist: max gross/net, max single-name, automatic reduction triggers, authority matrix for the risk officer or deputy CIO, and a short list of liquid hedges that can be executed without debate. If those rules are not written and tested, the fund is dependent on one person’s presence."},
            {"id": "A8", "cat": "Black Swan", "keywords": ["gamma", "delta", "hedge", "margin", "buy back", "priority"],
             "q": "You wake up to a 9% overnight drop in a market where you have significant gamma short. Describe the sequence of risk-reducing actions and the order of priority.",
             "ans": "Priority: reduce gamma and delta risk before the next move. Buy back short options or hedge delta aggressively while liquidity still exists. Margin will rise; cash and financing must be secured early. Short-gamma books die from gaps, not from slow trends."},
            # Category B – Liquidity
            {"id": "B11", "cat": "Liquidity", "keywords": ["cash", "collateral", "reduce", "gross", "communicate", "alternative", "financing"],
             "q": "Prime-broker margin terms tighten 30% with 24 hours’ notice. Your gross exposure is already near the old limit. What is the ordered plan?",
             "ans": "Immediate inventory of free cash and unencumbered collateral. Reduce gross to fit the new limits before the deadline. Communicate early with the PB. Parallel workstream: explore alternative financing so you are not hostage to one counterparty."},
            {"id": "B14", "cat": "Liquidity", "keywords": ["liquidity ladder", "raise cash", "early", "communicate", "protect", "fire-sale"],
             "q": "Your fund’s cash buffer is 4% of NAV. A large investor signals a possible 12% redemption in 20 days. Markets are illiquid. Plan the next 20 days.",
             "ans": "Build a daily liquidity ladder. Identify positions that can be exited with acceptable impact. Raise cash early rather than hoping markets improve. Communicate with the investor about timeline and process. Protect remaining LPs from fire-sale prices."},
            {"id": "B16", "cat": "Liquidity", "keywords": ["multi-day", "participation", "impact", "limit", "time"],
             "q": "A position that is 2% of NAV represents 40% of the average daily volume. You need to exit. Design the execution plan under stressed liquidity.",
             "ans": "Multi-day, low-participation execution with strict limits. Accept that exit will take time and will have cost. Do not try to “get it done today” unless survival requires it."},
            # Category C – Leverage
            {"id": "C21", "cat": "Leverage", "keywords": ["confirm", "liquidity", "reduce", "communicate", "early", "margin"],
             "q": "You receive a margin call that requires $18m in cash or securities by close of business. You have $11m free cash. Sequence of actions.",
             "ans": "1. Confirm exact requirement and deadline with the broker.\n2. Identify fastest sources of liquidity (unencumbered collateral, liquid longs that can be sold).\n3. Reduce risk in parallel to lower future margin.\n4. Communicate early — silence is read as distress.\nNever wait until the last hour."},
            {"id": "C24", "cat": "Leverage", "keywords": ["respect", "stop", "pre-committed", "emotion", "re-enter"],
             "q": "You are approaching a hard stop-loss on a leveraged macro position. The thesis still looks intact but price action is violent. Do you respect the stop? Why?",
             "ans": "Yes — respect the stop. Pre-committed risk limits exist precisely for moments when emotion and narrative are strongest. The thesis can be re-entered later at lower size if the opportunity remains. Violating a hard stop once makes every future stop negotiable."},
            {"id": "C25", "cat": "Leverage", "keywords": ["automatic", "rule", "discipline", "opportunity", "limit"],
             "q": "After a 9% fund drawdown, an internal rule requires automatic 25% risk reduction. A PM argues the opportunity set has never been better. How do you rule?",
             "ans": "Enforce the rule. Automatic risk-reduction rules exist to protect the franchise when emotions and narratives are strongest. The opportunity can be re-assessed after the mandatory de-risk. Selective suspension of rules destroys their value."},
            # Category D – Psychology
            {"id": "D31", "cat": "Psychology", "keywords": ["size", "risk", "thesis", "opportunity", "opportunity cost", "separate"],
             "q": "You have been wrong on a major macro view for six weeks. P&L is −4.5% on that theme. The data still support your original thesis. How do you decide whether to hold, cut or reverse?",
             "ans": "Separate the research question from the risk question. Ask: (1) Is the position size still appropriate for current volatility and fund-level drawdown? (2) Has the thesis been invalidated by new information or only by price? (3) What is the opportunity cost of capital locked in this idea? Size is usually the first thing to cut; the binary hold/cut decision comes after risk is under control."},
            {"id": "D34", "cat": "Psychology", "keywords": ["make back", "over-trade", "process", "rule", "revenge"],
             "q": "After a sharp recovery day you feel the urge to “make back” the remaining drawdown quickly. What process stops you from over-trading?",
             "ans": "Pre-committed daily/weekly risk budgets and a rule that recovery periods still obey normal position-sizing. The urge to “get back to even” is one of the most expensive psychological patterns. Process > P&L in the moment."},
            {"id": "D37", "cat": "Psychology", "keywords": ["stop", "rationalis", "fresh", "rule", "override"],
             "q": "A position hits your pre-defined stop. You immediately invent a new reason why “this time is different”. How do you catch and override that impulse?",
             "ans": "Recognise the rationalisation pattern. Pre-commit to a rule: once a stop is hit, the position is closed or reduced first; any new thesis must be written up as a fresh trade with fresh risk allocation. The urge to “explain away” a stop is one of the most expensive psychological patterns in markets."},
            # Category E – Investor Communication
            {"id": "E41", "cat": "Investor Communication", "keywords": ["factual", "calm", "actions", "liquidity", "honest", "process"],
             "q": "The fund is down 8% month-to-date in a violent market. An important allocator calls asking for an update. What do you say and what do you not say?",
             "ans": "Be factual, concise and calm. State current estimate of performance, the main drivers, what risk actions you have already taken, and the current liquidity/margin picture. Do not predict the bottom, do not over-promise recovery, and do not blame external factors excessively. Honesty + process builds long-term trust."},
            {"id": "E44", "cat": "Investor Communication", "keywords": ["honest", "drivers", "actions", "outlook", "process"],
             "q": "Your monthly letter is due in four days. Performance is poor and several positions look worse. Structure of an honest, professional letter.",
             "ans": "Open with the number. Explain the main drivers without excuses. Detail the risk actions already taken. Give a sober outlook and what would change the view. Close with process and discipline. Never hide the ball; allocators respect clarity under pressure."},
            # Category G – Capital Allocation
            {"id": "G63", "cat": "Capital Allocation", "keywords": ["staged", "rules", "dry powder", "trigger", "reserve"],
             "q": "You have dry powder. Markets are dislocated but you cannot tell whether this is the bottom or the middle of a larger cascade. Decision rules for staged deployment.",
             "ans": "Use staged, rules-based deployment: e.g. 30% of dry powder now, 30% on a further X% decline or after stabilisation signals, remainder reserved. Never deploy 100% of cash at the first moment of dislocation. Explicitly write the triggers in advance so fear or FOMO does not dictate the pace."},
            {"id": "G61", "cat": "Capital Allocation", "keywords": ["size", "liquidity", "probability", "margin of safety"],
             "q": "Forced selling has pushed a high-quality credit you know well to a price that implies a 35% probability of default. Your fundamental view is 8%. Sizing framework under residual liquidity risk.",
             "ans": "Size for the residual liquidity and gap risk, not just the expected value. Use a smaller position than the pure fundamental edge would suggest, leave dry powder for further weakness, and define an explicit exit if liquidity deteriorates further."},
            # Category J – Integrated / Post-Crisis
            {"id": "J96", "cat": "Integrated Crisis", "keywords": ["structure", "debate", "evidence", "process", "decide"],
             "q": "After a severe drawdown the investment committee is split between “de-risk completely and rebuild later” and “this is the opportunity we have trained for”. How do you structure the debate and decide?",
             "ans": "Force both sides to quantify: remaining risk budget, liquidity, correlation assumptions, and what would falsify each view. Decide with a pre-agreed framework (e.g. risk budget first, then opportunity). Document the decision and the review triggers. Process legitimacy matters as much as the call itself."},
            {"id": "J100", "cat": "Post-Crisis", "keywords": ["transparent", "letter", "counterpart", "after-action", "culture", "consistency"],
             "q": "Post-crisis: the fund has survived with capital intact but reputation is bruised. 90-day plan for restoring confidence with investors, counterparties and the team.",
             "ans": "1. Investors: transparent letter + calls explaining what happened, what was done, and what has changed in process/limits.\n2. Counterparties: proactive updates on liquidity and risk; strengthen key relationships.\n3. Team: after-action review focused on learning (not blame), recognition of disciplined behaviour, and reset of risk culture.\nConsistency over the next 90 days matters more than any single presentation."},
        ]

        def score_answer(user_text, keywords):
            if not user_text or len(user_text.strip()) < 20:
                return 0, "Answer too short – write a real decision process."
            text = user_text.lower()
            hits = sum(1 for kw in keywords if kw.lower() in text)
            score = min(100, int(30 + (hits / max(len(keywords), 1)) * 60 + min(len(user_text) / 40, 10)))
            if hits >= len(keywords) * 0.6:
                feedback = "Strong process coverage – you hit most of the critical concepts."
            elif hits >= len(keywords) * 0.3:
                feedback = "Partial – some key ideas present, but missing important risk/order/liquidity points."
            else:
                feedback = "Weak alignment with professional priorities. Re-read the teaching notes and focus on order of actions, survival, and pre-committed rules."
            return score, feedback

        if "training_idx" not in st.session_state:
            st.session_state.training_idx = 0
        if "training_answers" not in st.session_state:
            st.session_state.training_answers = {}
        if "show_answer" not in st.session_state:
            st.session_state.show_answer = False

        idx = st.session_state.training_idx
        item = TRAINING[idx]

        st.markdown(f"**Category:** {item['cat']}  |  **Scenario {idx+1} of {len(TRAINING)}**")
        st.info(item["q"])

        user_ans = st.text_area("Write your decision / answer here (process, order of actions, numbers where possible):", 
                                height=180, key=f"ans_{item['id']}")

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Submit & Show Teaching Notes", type="primary"):
                st.session_state.training_answers[item["id"]] = user_ans
                st.session_state.show_answer = True
                st.rerun()
        with col2:
            if st.button("← Previous") and idx > 0:
                st.session_state.training_idx -= 1
                st.session_state.show_answer = False
                st.rerun()
        with col3:
            if st.button("Next →") and idx < len(TRAINING)-1:
                st.session_state.training_idx += 1
                st.session_state.show_answer = False
                st.rerun()

        if st.session_state.show_answer or item["id"] in st.session_state.training_answers:
            user_text = st.session_state.training_answers.get(item["id"], user_ans)
            score, feedback = score_answer(user_text, item.get("keywords", []))
            st.metric("Process Score (auto)", f"{score}/100")
            st.info(feedback)
            st.success("Professional Teaching Notes")
            st.markdown(item["ans"])
            st.caption("These notes illustrate core principles. They are not the only correct path — they show the thinking that consistently separates funds that survive from those that do not.")

        st.progress((idx + 1) / len(TRAINING))
        st.caption(f"Completed answers: {len(st.session_state.training_answers)} / {len(TRAINING)}")

    # ========== HARD MODE (original simulation) ==========
    else:
        st.subheader("Hard Mode – Live Simulation")
        st.caption("Survive 10 rounds of escalating chaos. Decisions under rising stress.")

        SCENARIOS = [
            {"name": "Quiet Before the Storm", "desc": "Markets are calm... almost too calm.", "base_move": 0.015, "vol": 0.06, "pressure": 10,
             "lesson": "Low volatility is often the most dangerous time. Complacency kills."},
            {"name": "Sudden Liquidity Evaporation", "desc": "Bid-ask spreads explode. Exiting now costs extra.", "base_move": -0.06, "vol": 0.20, "pressure": 35,
             "lesson": "Always size for the exit, not the entry. Liquidity is a coward."},
            {"name": "Coordinated Sell-Off", "desc": "All risk assets fall together. Correlations → 1.0.", "base_move": -0.11, "vol": 0.22, "pressure": 45,
             "lesson": "Diversification fails exactly when you need it."},
            {"name": "FOMO Melt-Up", "desc": "Parabolic move higher. Everyone shouts 'this time is different'.", "base_move": 0.13, "vol": 0.18, "pressure": 40,
             "lesson": "The strongest urge to increase risk comes at the worst possible time."},
            {"name": "Central Bank Surprise", "desc": "Unexpected hawkish shift. Growth names gap down.", "base_move": -0.09, "vol": 0.19, "pressure": 50,
             "lesson": "Macro shocks hit fastest. Position sizing is your only real defense."},
            {"name": "Financing Rate Spike", "desc": "Overnight rates jump. Leveraged longs bleed daily.", "base_move": -0.03, "vol": 0.14, "pressure": 30,
             "lesson": "Financing is a silent killer in sideways markets."},
            {"name": "Cascade Liquidations", "desc": "Forced selling creates a vicious feedback loop.", "base_move": -0.16, "vol": 0.28, "pressure": 70,
             "lesson": "When others are forced to sell, your leverage becomes their problem too."},
            {"name": "Dead Cat Bounce", "desc": "Sharp rally after pain. Looks like the bottom... maybe.", "base_move": 0.07, "vol": 0.21, "pressure": 55,
             "lesson": "Revenge trading and 'getting back to even' are extremely expensive."},
            {"name": "Black Swan Event", "desc": "True tail event. Moves that 'could never happen'.", "base_move": -0.22, "vol": 0.45, "pressure": 90,
             "lesson": "You cannot fully hedge tail risk. Smaller size is the only reliable protection."},
            {"name": "The Reckoning", "desc": "Final test. One more mistake can end the pod.", "base_move": -0.04, "vol": 0.25, "pressure": 80,
             "lesson": "Surviving is the ultimate skill. Capital preservation compounds forever."}
        ]

        if not game["active"]:
            st.markdown("""
### Hard Mode – Decision Making Under Pressure
Manage a **$1,000,000** pod for **10 rounds**.

Every round you decide:
- Capital Deployment (0–100%)
- Leverage (1x–12x)
- Hedge Level (0–50%)
- Risk Stance (Stay Disciplined / Increase Risk / De-risk)

**Scoring prioritizes process over outcome.**
Revenge trading, FOMO and ignoring drawdowns are heavily punished.
        """)
            if st.button("🔥 Start Hard Mode Challenge", type="primary", width="stretch"):
                st.session_state.game = {
                    "active": True, "round": 0, "capital": 1_000_000.0,
                    "history": [], "max_rounds": 10, "peak": 1_000_000.0,
                    "stress": 0, "consecutive_losses": 0, "process_score": 0
                }
                st.rerun()
        else:
            round_num = game["round"]
            st.subheader(f"Round {round_num + 1} of {game['max_rounds']}  |  Stress: {game['stress']}/100")
            st.progress(min(game["stress"] / 100, 1.0))

            c1, c2, c3 = st.columns(3)
            c1.metric("Pod Capital", f"${game['capital']:,.0f}")
            c2.metric("Peak Capital", f"${game['peak']:,.0f}")
            dd = (game["capital"] - game["peak"]) / game["peak"] if game["peak"] > 0 else 0
            c3.metric("Current Drawdown", f"{dd*100:.1f}%")

            if round_num >= game["max_rounds"] or game["capital"] < 400_000:
                total_return = (game["capital"] / 1_000_000 - 1) * 100
                max_dd = 0.0
                peak = 1_000_000.0
                for h in game["history"]:
                    peak = max(peak, h["capital_after"])
                    dd = (h["capital_after"] - peak) / peak
                    max_dd = min(max_dd, dd)

                outcome_score = total_return * 8 - abs(max_dd) * 120
                final_score = outcome_score + game.get("process_score", 0)
                if game["capital"] < 550_000:
                    final_score -= 80
                if game["capital"] < 400_000:
                    final_score = min(final_score, -50)

                st.success("🏁 Challenge Finished")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Final Capital", f"${game['capital']:,.0f}")
                m2.metric("Total Return", f"{total_return:+.1f}%")
                m3.metric("Max Drawdown", f"{max_dd*100:.1f}%")
                m4.metric("Final Score", f"{final_score:.0f}")

                if final_score > 100:
                    st.balloons()
                    st.markdown("### 🏆 Elite Risk Manager")
                elif final_score > 40:
                    st.markdown("### 👍 Competent – Keep refining process")
                else:
                    st.markdown("### 💥 Hard lesson. Review decisions below.")

                st.markdown("### Decision Review")
                for h in game["history"]:
                    with st.expander(f"Round {h['round']}: {h['scenario']} → {h['pnl_pct']*100:+.1f}%"):
                        st.write(f"Deploy {h['deploy']*100:.0f}% | Leverage {h['leverage']:.1f}x | Hedge {h['hedge']*100:.0f}%")
                        st.write(f"Market: {h['market_move']*100:+.1f}%")
                        st.info(h["lesson"])
                        if h.get("process_note"):
                            st.warning(h["process_note"])

                if st.button("Play Again"):
                    st.session_state.game["active"] = False
                    st.rerun()
            else:
                scenario = SCENARIOS[round_num]
                vol_mult = 1.0 + (round_num * 0.06)
                actual_move = scenario["base_move"] + np.random.normal(0, scenario["vol"] * vol_mult * 0.45)
                actual_move = float(np.clip(actual_move, -0.35, 0.28))
                game["stress"] = min(100, scenario["pressure"] + game["consecutive_losses"] * 8 + round_num * 3)

                if scenario["pressure"] >= 60:
                    st.error(f"**SCENARIO: {scenario['name']}**")
                else:
                    st.warning(f"**SCENARIO: {scenario['name']}**")
                st.write(scenario["desc"])
                st.caption(f"Psychological stress: {game['stress']}/100")

                st.markdown("### Make Your Decisions")
                col1, col2 = st.columns(2)
                with col1:
                    deploy_pct = st.slider("Capital to Deploy", 0, 100, 40, key=f"dep_{round_num}") / 100
                    lev = st.slider("Leverage", 1.0, 12.0, 2.0, 0.5, key=f"lev_{round_num}")
                with col2:
                    hedge = st.slider("Hedge Protection (%)", 0, 50, 10, key=f"hedge_{round_num}") / 100
                    stance = st.selectbox("Risk Stance",
                                          ["Stay Disciplined", "Increase Risk (FOMO/Revenge)", "De-risk Aggressively"],
                                          key=f"stance_{round_num}")

                exposure = deploy_pct * lev
                st.metric("Net Exposure (after hedge)", f"{exposure * (1-hedge)*100:.0f}%")
                hedge_cost = exposure * hedge * 0.015

                if st.button("🔒 LOCK IN DECISION", type="primary", width="stretch"):
                    net_exposure = exposure * (1 - hedge)
                    pnl_pct = actual_move * net_exposure - hedge_cost
                    if lev >= 4:
                        pnl_pct -= 0.0015 * lev

                    process_note = ""
                    process_points = 0
                    if net_exposure > 3.5 and actual_move < -0.09:
                        pnl_pct *= 1.15
                        process_note += "Forced deleveraging amplified losses. "
                        process_points -= 15
                    elif net_exposure < 1.8 and abs(actual_move) > 0.10:
                        process_points += 8
                        process_note += "Good restraint in extreme conditions. "

                    if stance == "Stay Disciplined":
                        process_points += 12
                    elif stance == "Increase Risk (FOMO/Revenge)" and game["consecutive_losses"] > 0:
                        process_points -= 20
                        process_note += "Revenge trading detected. "
                    elif stance == "De-risk Aggressively" and game["capital"] > game["peak"] * 0.92:
                        process_points += 5

                    current_dd = (game["capital"] - game["peak"]) / game["peak"]
                    if current_dd < -0.12 and deploy_pct > 0.6:
                        process_points -= 12
                        process_note += "Increased risk while already in deep drawdown. "

                    new_capital = max(game["capital"] * (1 + pnl_pct), 50_000)
                    if pnl_pct < 0:
                        game["consecutive_losses"] += 1
                    else:
                        game["consecutive_losses"] = 0

                    game["history"].append({
                        "round": round_num + 1, "scenario": scenario["name"],
                        "deploy": deploy_pct, "leverage": lev, "hedge": hedge, "stance": stance,
                        "market_move": actual_move, "pnl_pct": pnl_pct,
                        "capital_after": new_capital, "lesson": scenario["lesson"],
                        "process_note": process_note
                    })
                    game["capital"] = new_capital
                    game["peak"] = max(game["peak"], new_capital)
                    game["process_score"] = game.get("process_score", 0) + process_points
                    game["round"] += 1
                    st.session_state.game = game
                    st.rerun()

                if game["history"]:
                    last = game["history"][-1]
                    st.markdown("---")
                    st.markdown(f"**Previous:** {last['scenario']} → Market {last['market_move']*100:+.1f}% → P&L {last['pnl_pct']*100:+.1f}%")
                    st.info(last["lesson"])
                    if last.get("process_note"):
                        st.warning(last["process_note"])


def page_lessons():
    settings = st.session_state.state["settings"]

    st.caption("Hedge fund structure, strategies & operations + OpenStax finance principles")

    # ========== HEDGE FUND KNOWLEDGE HUB ==========
    st.subheader("Hedge Fund Knowledge Hub")
    st.markdown("Deep practical knowledge — structure, strategies, operations, failure modes, and the mindset required to survive and compound.")

    with st.expander("1. What is a Hedge Fund? (Origins & Reality)", expanded=True):
        st.markdown("""
A **hedge fund** is a private, lightly regulated investment vehicle that pools capital from sophisticated investors and seeks **absolute returns** — positive performance regardless of whether markets are rising or falling.

**Historical root:** Alfred Winslow Jones (1949) created the first recognisable hedge fund by combining long stock positions with short positions to “hedge” market risk, while using leverage and charging a performance fee. The structure proved powerful because it aligned the manager’s incentives with returns and allowed flexibility that mutual funds could not match.

**Modern reality is broader:**
- Many funds are no longer “hedged” in the classic sense; they may run significant net exposure.
- Strategies range from pure market-neutral quant to highly directional global macro.
- The industry is dominated by multi-strategy platforms, large quant firms, and specialist credit/event funds.
- Barriers to entry are high: institutional investors demand track record, operational infrastructure, independent administration, and robust risk systems.

**Core economic difference vs long-only:**  
A long-only manager’s job is largely to decide *what* to own. A hedge-fund manager must also decide *how much* risk to take, *when* to take it, *what to short or hedge*, and *how to finance* the book — while surviving periods when the edge is not working.
    """)

    with st.expander("2. Legal Structure, Capital & Key Parties"):
        st.markdown("""
**Typical architecture:**
- **Management Company / GP** — employs the team, owns the IP, earns fees
- **Fund entity** (often a limited partnership or offshore company) — holds the assets
- **Master-Feeder** structures are common: onshore and offshore feeders invest into a single master fund for operational efficiency
- **Separate managed accounts** and **funds-of-one** are increasingly used by large allocators who want transparency and control

**Critical external parties:**
- **Prime Broker** — the single most important counterparty for most funds. Provides margin financing, stock borrow, custody, reporting, and capital introductions. Concentration risk with one PB is dangerous.
- **Administrator** — calculates official NAV, processes subscriptions/redemptions, and provides independent books and records. Investors treat a reputable administrator as non-negotiable.
- **Auditor** — annual audit; material control findings can destroy fundraising ability.
- **Legal counsel & Directors** — especially important for offshore funds and governance.

**Capital structure realities:**
- Lock-ups, gates, side-pockets, and notice periods exist to match asset liquidity with liability liquidity.
- A fund that offers generous liquidity on illiquid assets is structurally fragile.
    """)

    with st.expander("3. How Hedge Funds Make Money (Economics)"):
        st.markdown("""
**Revenue model:**
- **Management fee**: usually 1–2% of assets under management (AUM) per year — pays the lights and base salaries
- **Performance fee**: typically 15–20% of profits above a high-water mark (and sometimes a hurdle rate)
- **High-water mark**: the fund must recover previous losses before earning new performance fees on that capital

**Costs that matter:**
- Prime-broker financing & stock-borrow costs
- Trading commissions and market impact
- Operational costs (admin, audit, legal, technology, compliance)
- Research and data

Net returns to LPs = Gross trading P&L − financing − fees − expenses.
    """)

    with st.expander("4. Major Strategy Families (Deep Dive)"):
        st.markdown("""
**Equity Long/Short**  
The classic form. Managers express fundamental or quantitative views by owning stocks they like and shorting stocks they dislike. Critical variables: net exposure, gross exposure, factor bets (value, growth, momentum, quality), sector concentration, and short-borrow availability. Many “long/short” books are in practice net-long and rely on stock selection alpha to beat the market after fees.

**Global Macro**  
Bets on the big picture — interest rates, currencies, commodities, equity indices, and cross-asset relationships. Can be discretionary (strong views, concentrated) or systematic (rules-based, diversified). Success depends on correctly anticipating policy and economic regime shifts, and on rigorous risk sizing because macro moves can be violent.

**Event-Driven**  
Returns driven by corporate events: mergers (merger arbitrage), spin-offs, restructurings, distressed debt, activism. The edge is often informational and analytical — understanding deal probability, timing, and residual risks (break risk, regulatory risk, financing risk).

**Relative Value & Arbitrage**  
Attempts to isolate mispricings while hedging directional market risk. Includes convertible arbitrage, fixed-income relative value, statistical arbitrage, and volatility strategies. These strategies often use significant leverage; when the “spread” widens instead of converges, losses can escalate quickly (classic LTCM-style risk).

**Quant / Systematic**  
Rules-based strategies driven by data, signals, and models. Ranges from medium-frequency factor investing to high-frequency market-making. Capacity, overcrowding, and regime change are constant threats. The best quant firms treat research, data quality, and execution as core competencies equal to the signals themselves.

**Multi-Strategy Platforms**  
Firms that allocate capital to many independent pods or strategy teams under centralised risk management and financing. The platform provides permanent capital, infrastructure, and risk oversight; the pods compete for capital. This model has attracted enormous AUM because it can smooth returns and retain talent, but it creates its own risks (correlation across pods in a crisis, key-man risk at the platform level, and the challenge of allocating capital fairly).

**Credit & Distressed**  
Focus on corporate bonds, loans, structured products, and distressed situations. Requires deep legal, capital-structure, and operational analysis. Liquidity can disappear exactly when you need it; sizing and financing are critical.
    """)

    with st.expander("5. Leverage, Shorting & Financing"):
        st.markdown("""
Hedge funds routinely use:
- **Margin / prime-broker leverage**
- **Short selling** (stock borrow)
- **Derivatives** (futures, options, swaps, CFDs, total-return swaps)
- **Repo and securities financing**

**Critical realities:**
- Financing costs (especially for longs) and stock-borrow costs (for shorts) are real P&L items
- Margin terms can tighten suddenly in stress — this is why free cash and unencumbered collateral matter
- Gross and net exposure, plus beta and factor exposures, are watched daily
- A strategy that looks great on a back-test can be destroyed by financing drag or borrow recalls

This simulator deliberately models asymmetric CFD financing and margin calls so you feel these realities.
    """)

    with st.expander("6. Risk Management Practices (How Professionals Actually Think)"):
        st.markdown("""
Risk management in a real fund is multi-layered and deliberately boring until it is not.

**Position level**  
Every idea has a maximum size, a thesis, a list of what would invalidate it, and an exit plan. Liquidity is treated as a first-class constraint: “How many days to get out under stressed volume?” matters more than the spreadsheet Sharpe.

**Book / Portfolio level**  
Gross exposure, net exposure, beta, sector and factor concentrations are monitored continuously. Stress tests and scenario analysis (historical and hypothetical) are run regularly. Correlation is assumed to rise in crises; diversification is never taken for granted.

**Fund level**  
Hard and soft drawdown limits, leverage caps, and liquidity buckets exist. Redemption terms are designed to match the liquidity of the assets. Counterparty exposure (especially prime-broker concentration) is actively managed.

**Process over prediction**  
The best risk cultures treat pre-committed rules as more reliable than the manager’s real-time judgment under stress. Automatic de-risking triggers, authority matrices when the CIO is unavailable, and independent risk officers with real power are features, not bureaucracy.

**What actually kills funds**  
- Leverage + sudden margin or financing changes  
- Illiquid positions sized as if they were liquid  
- Crowded trades exiting simultaneously  
- Abandoning rules after a losing streak  
- Ignoring financing and borrow costs  

The Crisis Manager and Decision Training Bank exist to make these realities visceral.
    """)

    with st.expander("7. Operations, Liquidity & Redemptions"):
        st.markdown("""
**Liquidity management** is existential:
- Investor redemption terms (monthly, quarterly, gates, side-pockets, notice periods)
- Asset liquidity vs liability liquidity mismatch is a classic killer
- In a crisis, the ability to raise cash without destroying value separates survivors from failures

**Key operational functions:**
- Trade execution and best execution
- Middle office (confirmations, settlements)
- Fund accounting and independent NAV
- Compliance and regulatory reporting
- Cybersecurity and business continuity

Many historically famous blow-ups (LTCM, Archegos, etc.) combined high leverage, concentrated positions, and inadequate liquidity or margin planning.
    """)

    with st.expander("8. Performance Measurement & Investor Reporting"):
        st.markdown("""
Investors care about:
- **Absolute return** and consistency
- **Sharpe / Sortino / Calmar** ratios
- Maximum drawdown and recovery time
- Correlation to equity markets and other hedge funds
- Alpha vs simple factor exposures
- Transparency and operational quality

Monthly letters, risk reports, and annual audits are standard. In a drawdown, clear, honest, process-focused communication is more valuable than optimistic narratives.
    """)

    with st.expander("9. Common Failure Modes"):
        st.markdown("""
Recurring ways funds get into serious trouble:
1. Excessive leverage + sudden margin tightening
2. Illiquid positions sized as if they were liquid
3. Crowded trades that all try to exit at once
4. Style drift or abandoning risk limits after a losing streak
5. Overconfidence after a strong run → larger size at the worst time
6. Ignoring financing and borrow costs
7. Key-person dependency with no pre-committed rules
8. Poor investor communication that destroys trust even if capital survives

Survivorship bias is strong in the industry — many of the best-sounding strategies have large graveyards.
    """)

    with st.expander("10. Mindset & Reasoning of a Hedge Fund Manager", expanded=True):
        st.markdown("""
This is the most important section. Technical knowledge is necessary but not sufficient. The enduring edge is **how you think and decide under uncertainty and pressure**.

**Core mental models**

1. **Survival first, returns second**  
   Capital that is still alive can compound. Capital that is gone cannot. Every decision is filtered through “Does this keep us in the game?”

2. **Process > Outcome**  
   A good decision can lose money; a bad decision can make money. Evaluate the quality of the reasoning, the sizing, the risk controls, and the information used — not just the P&L of the last trade. Over a career, process compounds; outcome noise does not.

3. **Pre-commitment beats willpower**  
   In a crisis your brain will rationalise. Write the rules when you are calm (max size, stop discipline, de-risk triggers, authority when offline). Then obey them when you are not calm.

4. **Size is the real risk control**  
   Thesis quality matters, but position size determines whether being wrong is painful or fatal. Most professionals would rather be right at the wrong size than wrong at the right size? No — they would rather be roughly right at a size that lets them stay alive.

5. **Liquidity is a coward**  
   It disappears when you need it most. Always ask: “If I have to exit in a hostile market, who is on the other side and at what price?”

6. **Correlations go to 1 in a crisis**  
   Diversification that only works in calm markets is not diversification. Stress assumptions should include “everything moves together.”

7. **Financing and borrow are P&L items**  
   A trade that looks great on price action can be destroyed by carry and financing. Know the all-in cost of holding.

8. **Honesty under pressure**  
   With yourself first (is the thesis intact or am I attached?), then with partners and investors. Trust is the only asset that compounds faster than capital and can be destroyed faster than any position.

**Daily / weekly reasoning habits of strong managers**
- What is my current risk (gross, net, factor, liquidity)?
- What would have to be true for my largest positions to be wrong?
- Where is the financing and margin picture heading?
- What is the market regime, and is my playbook still appropriate?
- What am I not seeing because of recent P&L?

**In a fast crisis the order of thinking is usually:**
1. Can we fund and margin the book overnight/through the week?
2. What is the fastest way to reduce irreversible risk?
3. What information do we actually need before acting further?
4. Only then: is there opportunity?

The Decision Training Bank and Hard Mode in this app are designed to force exactly this order of reasoning under time pressure and emotional load.
    """)

    with st.expander("11. Practical Takeaways for This Simulator"):
        st.markdown("""
When you trade inside this terminal, deliberately practise the professional mindset:

- Size positions so that a normal adverse move is painful but survivable
- Respect financing costs on leveraged longs
- Keep a real cash / margin buffer
- Treat correlation spikes and liquidity evaporation as base cases in stress, not tails
- Judge yourself on process quality (order of actions, respect for rules, honest assessment) more than on any single P&L outcome
- Use the Decision Training Bank and Hard Mode repeatedly — the goal is to make the correct sequence of thinking automatic

The simulator is not about “beating the market.” It is about internalising the habits that keep capital alive long enough for skill and edge to compound.
    """)

    st.markdown("---")
    st.subheader("OpenStax Principles of Finance – Chapter Knowledge")

    # ----- Full Book Access -----
    st.markdown("""
**Full Official Textbook (Free)**  
- Web version: [openstax.org/details/books/principles-finance](https://openstax.org/details/books/principles-finance)  
- Free PDF available on the same page (CC BY-NC-SA 4.0)
""")

    with st.expander("What this terminal simulates", expanded=True):
        st.markdown("""
This is a **multi-strategy hedge fund style simulator**:
- **Spot / Physical book** → Real ownership of stocks & crypto (full capital outlay)
- **CFD book** → Leveraged long & short, margin-based synthetic exposure
- Different overnight financing rates for Long vs Short CFDs
- Automatic margin-call position reduction
- Full trade & financing history
- **Crisis Manager Hard Mode** for decision training under pressure
    """)

    with st.expander("Chapter 1 – Introduction to Finance"):
        st.markdown("""
Finance is the study of managing, moving, and raising money. It centers on the **risk–return trade-off**.

Three main areas:
1. **Business Finance** – working capital management, capital budgeting, capital structure
2. **Investments** – building and managing portfolios of securities
3. **Financial Markets & Institutions** – the system that moves capital between savers and users

Key idea: Investors are risk-averse. Higher expected returns require accepting higher risk.
    """)

    with st.expander("Chapters 7–9 – Time Value of Money"):
        st.markdown("""
A dollar today is worth more than a dollar in the future because of:
- Earning potential (interest / returns)
- Inflation
- Risk of not receiving the future cash flow

Core tools:
- Future Value & Present Value of single sums
- Ordinary annuities and annuities due
- Uneven cash flow streams
- NPV and IRR for investment decisions

These concepts underpin position sizing, performance evaluation, and every discounting calculation used in professional finance.
    """)

    with st.expander("Chapter 10 – Bonds & Bond Valuation"):
        st.markdown("""
Bonds are fixed-income securities. Key features: face value, coupon rate, maturity, and yield to maturity (YTM).

Bond price moves **inversely** with interest rates.  
Main risks: interest-rate risk, default (credit) risk, reinvestment risk, and call risk.

Understanding duration and yield curves is essential for any fixed-income or multi-asset portfolio.
    """)

    with st.expander("Chapter 11 – Stocks & Stock Valuation"):
        st.markdown("""
Common stock represents ownership. Valuation approaches include:
- Dividend Discount Models (zero-growth, constant-growth, multi-stage)
- Preferred stock valuation (essentially a perpetuity)
- Relative valuation (multiples)

Intrinsic value vs market price is the foundation of active investment decisions.
    """)

    with st.expander("Chapter 12 – Historical Performance of Markets"):
        st.markdown("""
Long-term data show:
- Equities have delivered higher average returns than bonds or cash
- Higher returns come with higher volatility
- Inflation significantly erodes purchasing power over long periods

This historical perspective helps set realistic return expectations and risk budgets.
    """)

    with st.expander("Chapter 15 – Risk & Return / Portfolio Theory"):
        st.markdown(r"""
**Diversification** reduces unsystematic (firm-specific) risk.  
**Systematic risk** (market risk) cannot be diversified away.

Key measures:
- Standard deviation → total risk
- Beta → systematic risk
- Correlation → how assets move together

**CAPM** formula for required return:

$$R_e = R_f + \beta \times (R_m - R_f)$$

Portfolio construction is about maximizing return per unit of risk taken.
    """)

    with st.expander("Chapter 16 – Capital Budgeting"):
        st.markdown("""
Companies (and traders) decide which projects/trades to accept using:
- Net Present Value (NPV) – preferred method
- Internal Rate of Return (IRR)
- Payback period (simple but flawed)
- Profitability index

Rule: Accept projects/trades with positive NPV when evaluated at the appropriate risk-adjusted discount rate.
    """)

    with st.expander("Chapter 17 – How Firms Raise Capital / Cost of Capital"):
        st.markdown("""
Firms raise capital through debt, equity, and hybrid securities.  
The **Weighted Average Cost of Capital (WACC)** is the blended cost of that financing.

Leverage amplifies both returns and risk. Too much debt increases the probability of financial distress.

In this simulator, CFD financing rates play a similar role to the cost of leverage.
    """)

    with st.expander("Chapter 18–19 – Forecasting & Working Capital"):
        st.markdown("""
Financial forecasting starts with sales projections and builds pro-forma statements.  
Working capital management (cash, receivables, inventory, payables) keeps the firm liquid and efficient.

In trading terms: cash and margin management are the working-capital equivalent for a fund.
    """)

    with st.expander("Chapter 20 – Risk Management"):
        st.markdown("""
Risk management is the process of identifying, measuring, and mitigating uncertainty.

Tools include:
- Diversification
- Hedging with futures, forwards, options, and swaps
- Position sizing and stop-loss rules
- Stress testing and scenario analysis

The Crisis Manager game in this app deliberately trains the decision-making side of risk management under pressure.
    """)

    with st.expander("Practical Hedge-Fund Rules (Synthesized)"):
        st.markdown(f"""
1. Risk only **0.5–2%** of equity on any single idea  
2. Maintain a real free-cash / margin buffer  
3. Size positions for the exit, not just the entry  
4. Respect financing costs — especially on leveraged longs  
5. Correlations rise in crises — true diversification is harder than it looks  
6. Process > Outcome: judge decisions by quality, not just result  

Current simulator financing rates:  
- Long CFD: **{settings['cfd_long_rate']*100:.1f}%**  
- Short CFD: **{settings['cfd_short_rate']*100:.1f}%**
    """)

    with st.expander("Attribution & License"):
        st.markdown("""
Educational summaries in this tab are adapted from:

**OpenStax Principles of Finance**  
Senior Contributing Authors: Julie Dahlquist (Texas Christian University) and Rainford Knight (Florida Atlantic University)  
© Rice University / OpenStax  

Licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**.

Full original textbook (free):  
https://openstax.org/details/books/principles-finance

This simulator is an independent educational project and is **not** affiliated with or endorsed by OpenStax or Rice University.
    """)


def page_settings():
    s = get_state()
    settings = s["settings"]
    pct = lambda label, key, lo, hi, step: st.slider(label, lo, hi, float(round(settings[key] * 100, 2)), step) / 100

    settings["max_position_pct"] = pct("Max position size (% of equity)", "max_position_pct", 5.0, 100.0, 5.0)
    settings["max_class_pct"] = pct("Max asset-class gross (%)", "max_class_pct", 10.0, 300.0, 10.0)
    settings["max_sector_pct"] = pct("Max sector gross (%)", "max_sector_pct", 10.0, 300.0, 10.0)
    settings["max_currency_pct"] = pct("Max currency gross (%)", "max_currency_pct", 10.0, 500.0, 10.0)
    settings["max_gross_leverage"] = st.slider("Max gross leverage (x)", 1.0, 20.0, float(settings["max_gross_leverage"]), 0.5)
    settings["default_risk_pct"] = pct("Default risk per trade (%)", "default_risk_pct", 0.25, 3.0, 0.25)
    settings["margin_call_threshold"] = st.slider("Margin call free-margin threshold", 0.05, 0.60,
                                                  float(settings["margin_call_threshold"]), 0.05)
    st.markdown("### CFD financing rates (annualised)")
    a, b = st.columns(2)
    settings["cfd_long_rate"] = a.number_input("Long CFD rate (%)", value=float(settings["cfd_long_rate"] * 100), step=0.25) / 100
    settings["cfd_short_rate"] = b.number_input("Short CFD rate (%)", value=float(settings["cfd_short_rate"] * 100), step=0.25) / 100
    if st.button("💾 Save settings", type="primary"):
        save_state(s)
        st.success("Settings saved")

    st.divider()
    st.subheader("Backup & export")
    st.caption("Streamlit Community Cloud erases local files when the app restarts. Download a backup regularly.")
    st.download_button("📦 Full backup (JSON)", json.dumps(s, indent=2), "hf_terminal_backup.json", "application/json")
    upload = st.file_uploader("Restore from a backup", type=["json"])
    if upload and st.button("Restore backup"):
        try:
            data = json.loads(upload.getvalue())
            assert {"cash", "positions", "trade_history", "equity_curve"} <= data.keys()
            st.session_state.state = merge_state(data)
            save_state(st.session_state.state)
            st.rerun()
        except (ValueError, AssertionError, AttributeError):
            st.error("That is not a valid terminal backup file.")

    a, b, c = st.columns(3)
    if s["trade_history"]:
        a.download_button("📥 Trade journal", pd.DataFrame(s["trade_history"]).to_csv(index=False), "trade_journal.csv", "text/csv")
    if s.get("financing_history"):
        b.download_button("📥 Financing log", pd.DataFrame(s["financing_history"]).to_csv(index=False), "financing_history.csv", "text/csv")
    equity = portfolio_value(s)
    summary = {"Starting Capital": STARTING_CAPITAL, "Current Equity": equity,
               "Total Return %": round((equity / STARTING_CAPITAL - 1) * 100, 2), "Realized P&L": s.get("realized_pnl", 0),
               "Financing Paid": s.get("financing_paid", 0), "Open Positions": len(s["positions"]),
               "Total Trades": len(s["trade_history"])}
    c.download_button("📥 Performance summary", pd.DataFrame([summary]).to_csv(index=False), "performance_summary.csv", "text/csv")

    st.subheader("Financing history")
    history = s.get("financing_history", [])
    if history:
        st.dataframe(pd.DataFrame(history[::-1]), hide_index=True, width="stretch")
        paid = sum(e["cost"] for e in history if e["cost"] > 0)
        received = sum(-e["cost"] for e in history if e["cost"] < 0)
        x, y, z = st.columns(3)
        x.metric("Total paid", f"${paid:,.2f}")
        y.metric("Total received", f"${received:,.2f}")
        z.metric("Net financing cost", f"${s.get('financing_paid', 0):+,.2f}")
    else:
        st.info("No financing events yet. CFD positions are charged from the day after opening.")

    with st.expander("Clear the recorded equity curve"):
        st.caption("Points saved by the previous version overstated equity whenever CFDs were open.")
        if st.button("Clear equity history"):
            s["equity_curve"] = []
            update_equity_curve(s)
            save_state(s)
            st.success("Equity history restarted from today.")


# ============================================================================
# 12. APP: NAVIGATION, SIDEBAR AND ORDER TICKET
# ============================================================================
if "state" not in st.session_state:
    st.session_state.state = load_state()
state = st.session_state.state
settings = state["settings"]

financing, called = apply_financing_and_margin_call(state)
if daily_snapshot(state):
    save_state(state)
if called:
    st.session_state.margin_call_triggered = True

page = st.navigation({
    "Terminal": [
        st.Page(page_overview, url_path="overview", title="Overview", icon="📊", default=True),
        st.Page(page_positions, url_path="positions", title="Positions & Exposure", icon="💼"),
    ],
    "Risk & Portfolio": [
        st.Page(page_risk_lab, url_path="risk_lab", title="Risk Lab", icon="🛡️"),
        st.Page(page_optimizer, url_path="optimizer", title="Portfolio Optimizer", icon="⚖️"),
        st.Page(page_attribution, url_path="attribution", title="Attribution", icon="🧩"),
        st.Page(page_sizer, url_path="sizer", title="Position Sizer", icon="🧮"),
    ],
    "Markets": [
        st.Page(page_macro, url_path="macro", title="Macro Regime", icon="🌍"),
        st.Page(page_valuation, url_path="valuation", title="Valuation", icon="🏷️"),
        st.Page(page_options, url_path="options", title="Options Lab", icon="🎯"),
    ],
    "Journal & Training": [
        st.Page(page_journal, url_path="journal", title="Trade Journal & TCA", icon="📓"),
        st.Page(page_crisis, url_path="crisis", title="Crisis Manager", icon="🎮"),
        st.Page(page_lessons, url_path="lessons", title="Lessons", icon="📚"),
        st.Page(page_settings, url_path="settings", title="Settings & Export", icon="⚙️"),
    ],
}, expanded=True)

# On a page switch, drop URL-bound widget state so bound() rebuilds it from our kept copy.
if st.session_state.get("_page") != page.url_path:
    for name in [k.removeprefix("_keep_") for k in st.session_state if str(k).startswith("_keep_")]:
        st.session_state.pop(name, None)
    st.session_state["_page"] = page.url_path

# ---------- Sidebar: account + order ticket ----------
with st.sidebar:
    equity = portfolio_value(state)
    pnl = equity - STARTING_CAPITAL
    st.metric("Total Equity", f"${equity:,.0f}", f"{pnl:+,.0f} ({pnl / STARTING_CAPITAL:+.2%})")
    c1, c2 = st.columns(2)
    c1.metric("Cash", f"${state['cash'] / 1e3:,.0f}k")
    c2.metric("Margin", f"${total_margin_used(state) / 1e3:,.0f}k")
    if financing:
        st.metric("Financing charged today", f"${financing:+,.2f}")
    if st.session_state.get("margin_call_triggered"):
        st.error("⚠️ MARGIN CALL: CFD positions were reduced")

    st.subheader("⚡ Place Order")
    symbol = st.text_input("Symbol", "AAPL").upper()
    side = st.radio("Side", ["BUY", "SELL"], horizontal=True)
    qty = st.number_input("Quantity (units)", min_value=0.0001, value=10.0, format="%.4f")
    ptype = st.selectbox("Position Type", ["SPOT (Cash / Physical)", "CFD (Leveraged)"])
    leverage = 1.0
    if "CFD" in ptype:
        leverage = st.slider("Leverage", 1.0, 20.0, 5.0, 0.5)
        st.caption(f"Long rate: {settings['cfd_long_rate']:.1%} | Short rate: {settings['cfd_short_rate']:.1%}")
    if st.button("Submit Order", type="primary", width="stretch"):
        q = get_quote(symbol)
        try:
            fx = fx_to_usd(q["currency"]) if q else None
        except LookupError:
            fx = None
        if not q or fx is None:
            st.error("Could not fetch price")
        else:
            ok, msg = execute_order(state, symbol, side, qty, q["price"],
                                            "CFD" if "CFD" in ptype else "SPOT", leverage, fx)
            if ok:
                save_state(state)
                st.session_state.flash = f"{side} {qty:g} {q['symbol']} @ {q['price']:,.4f}"
                st.rerun()
            st.error(msg)
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))

    with st.expander("Reset portfolio"):
        sure = st.checkbox("I understand this erases all positions and history")
        if st.button("Reset", disabled=not sure):
            st.session_state.state = default_state()
            st.session_state.pop("margin_call_triggered", None)
            save_state(st.session_state.state)
            st.rerun()

st.title(f"{page.icon} {page.title}")
page.run()
st.caption("Educational multi-asset simulator • Data: Yahoo Finance & FRED, may be delayed • Not financial advice")
