import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from datetime import datetime, date
import json
import os
import sqlite3
import threading

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Hedge Fund Terminal Pro",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# THEME – Professional terminal (slate + green accent)
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
}

.stApp {
    background-color: #0b0f14;
    color: #e6edf3;
}

section[data-testid="stSidebar"] {
    background-color: #0e1319 !important;
    border-right: 1px solid #1e2a36;
}
section[data-testid="stSidebar"] * {
    color: #c9d4de !important;
}

div[data-testid="stMetric"] {
    background: #121a22;
    padding: 14px 16px;
    border-radius: 8px;
    border: 1px solid #243140;
}
div[data-testid="stMetric"] label {
    color: #8b9cab !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #e6edf3 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid #1e2a36;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 6px 6px 0 0;
    color: #8b9cab;
    padding: 8px 14px;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: #121a22 !important;
    color: #3ddc97 !important;
    border-bottom: 2px solid #3ddc97 !important;
}

div[data-testid="stExpander"] {
    background: #121a22;
    border: 1px solid #243140;
    border-radius: 8px;
    margin-bottom: 6px;
}

.stButton > button {
    background: #1a3d32 !important;
    color: #3ddc97 !important;
    border: 1px solid #2a5c4a !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}
.stButton > button:hover {
    background: #214a3d !important;
    border-color: #3ddc97 !important;
}
.stButton > button[kind="primary"] {
    background: #0f766e !important;
    color: #ecfdf5 !important;
    border: 1px solid #14b8a6 !important;
}

.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stTextArea textarea {
    background: #0e1319 !important;
    border: 1px solid #2a3a4a !important;
    border-radius: 6px !important;
    color: #e6edf3 !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

h1, h2, h3 {
    color: #e6edf3 !important;
    font-weight: 600 !important;
}
h1 {
    border-left: 3px solid #3ddc97;
    padding-left: 12px;
}

.stDataFrame {
    border: 1px solid #243140;
    border-radius: 8px;
}

.stProgress > div > div > div {
    background: #3ddc97 !important;
}
.stSlider > div > div > div {
    background: #3ddc97 !important;
}

hr { border-color: #1e2a36 !important; }

.js-plotly-plot {
    border-radius: 8px;
    border: 1px solid #243140;
}

/* Tighter main padding */
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# STATE MANAGEMENT – SQLITE DATABASE PERSISTENCE
# ============================================================
STARTING_CAPITAL = 1_000_000.0
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd(),
                       "hf_terminal.db")
_db_lock = threading.Lock()

def default_state():
    return {
        "cash": STARTING_CAPITAL,
        "positions": {},
        "trade_history": [],
        "equity_curve": [{"date": datetime.now().isoformat(), "equity": STARTING_CAPITAL}],
        "realized_pnl": 0.0,
        "financing_paid": 0.0,
        "financing_history": [],
        "training_answers": {},
        "training_idx": 0,
        "last_saved": None,
        "settings": {
            "max_position_pct": 0.30,
            "default_risk_pct": 0.01,
            "commission_pct": 0.0005,
            "cfd_long_rate": 0.085,
            "cfd_short_rate": -0.015,
            "margin_call_threshold": 0.15
        }
    }

def _get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Create tables if they do not exist."""
    with _db_lock:
        conn = _get_conn()
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                key TEXT PRIMARY KEY,
                symbol TEXT,
                type TEXT,
                shares REAL,
                avg_cost REAL,
                leverage REAL,
                margin REAL,
                open_date TEXT,
                last_financing_date TEXT,
                data_json TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                time TEXT,
                symbol TEXT,
                side TEXT,
                qty REAL,
                price REAL,
                type TEXT,
                leverage REAL,
                commission REAL,
                data_json TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS financing (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                time TEXT,
                symbol TEXT,
                days INTEGER,
                rate REAL,
                notional REAL,
                cost REAL,
                data_json TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS equity_curve (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                equity REAL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS training (
                scenario_id TEXT PRIMARY KEY,
                answer TEXT,
                updated_at TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS tutor_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT,
                content TEXT,
                sources_json TEXT,
                created_at TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS tutor_memory (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TEXT
            )
        """)
        conn.commit()
        conn.close()

def load_state():
    """Load full fund state from SQLite. Falls back to default if empty/missing."""
    init_db()
    state = default_state()
    try:
        with _db_lock:
            conn = _get_conn()
            c = conn.cursor()

            # Meta / scalar fields
            for row in c.execute("SELECT key, value FROM meta"):
                k, v = row["key"], row["value"]
                if k == "settings":
                    state["settings"].update(json.loads(v))
                elif k == "training_answers":
                    state["training_answers"] = json.loads(v)
                elif k in ("cash", "realized_pnl", "financing_paid", "training_idx"):
                    state[k] = float(v) if k != "training_idx" else int(float(v))
                elif k == "last_saved":
                    state["last_saved"] = v

            # Positions
            positions = {}
            for row in c.execute("SELECT * FROM positions"):
                data = json.loads(row["data_json"]) if row["data_json"] else {}
                positions[row["key"]] = {
                    "symbol": row["symbol"],
                    "type": row["type"],
                    "shares": row["shares"],
                    "avg_cost": row["avg_cost"],
                    "leverage": row["leverage"] or 1.0,
                    "margin": row["margin"] or 0.0,
                    "open_date": row["open_date"],
                    "last_financing_date": row["last_financing_date"],
                    **{k: v for k, v in data.items() if k not in ("symbol", "type", "shares", "avg_cost", "leverage", "margin", "open_date", "last_financing_date")}
                }
            state["positions"] = positions

            # Trades
            trades = []
            for row in c.execute("SELECT * FROM trades ORDER BY id"):
                t = {
                    "time": row["time"], "symbol": row["symbol"], "side": row["side"],
                    "qty": row["qty"], "price": row["price"], "type": row["type"],
                    "leverage": row["leverage"] or 1.0, "commission": row["commission"] or 0.0
                }
                if row["data_json"]:
                    t.update(json.loads(row["data_json"]))
                trades.append(t)
            state["trade_history"] = trades

            # Financing history
            fin = []
            for row in c.execute("SELECT * FROM financing ORDER BY id"):
                f = {
                    "time": row["time"], "symbol": row["symbol"], "days": row["days"],
                    "rate": row["rate"], "notional": row["notional"], "cost": row["cost"]
                }
                if row["data_json"]:
                    f.update(json.loads(row["data_json"]))
                fin.append(f)
            state["financing_history"] = fin

            # Equity curve
            curve = []
            for row in c.execute("SELECT date, equity FROM equity_curve ORDER BY id"):
                curve.append({"date": row["date"], "equity": row["equity"]})
            if curve:
                state["equity_curve"] = curve

            # Training answers table (also stored in meta for simplicity)
            training = {}
            for row in c.execute("SELECT scenario_id, answer FROM training"):
                training[row["scenario_id"]] = row["answer"]
            if training:
                state["training_answers"] = training

            conn.close()
    except Exception as e:
        st.warning(f"DB load issue (using defaults): {e}")
    return state

def save_state(state):
    """Write the full fund state into SQLite (atomic replace of logical state)."""
    try:
        state["last_saved"] = datetime.now().isoformat()
        if "training_answers" in st.session_state:
            state["training_answers"] = dict(st.session_state.get("training_answers", {}))
        if "training_idx" in st.session_state:
            state["training_idx"] = st.session_state.get("training_idx", 0)

        init_db()
        with _db_lock:
            conn = _get_conn()
            c = conn.cursor()

            # Meta scalars
            meta_items = {
                "cash": str(state.get("cash", STARTING_CAPITAL)),
                "realized_pnl": str(state.get("realized_pnl", 0.0)),
                "financing_paid": str(state.get("financing_paid", 0.0)),
                "training_idx": str(state.get("training_idx", 0)),
                "last_saved": state.get("last_saved") or "",
                "settings": json.dumps(state.get("settings", {})),
                "training_answers": json.dumps(state.get("training_answers", {})),
            }
            for k, v in meta_items.items():
                c.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (k, v))

            # Positions – full replace
            c.execute("DELETE FROM positions")
            for key, pos in state.get("positions", {}).items():
                c.execute("""
                    INSERT INTO positions (key, symbol, type, shares, avg_cost, leverage, margin, open_date, last_financing_date, data_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    key,
                    pos.get("symbol"),
                    pos.get("type"),
                    pos.get("shares", 0),
                    pos.get("avg_cost", 0),
                    pos.get("leverage", 1.0),
                    pos.get("margin", 0),
                    pos.get("open_date"),
                    pos.get("last_financing_date"),
                    json.dumps(pos)
                ))

            # Trades – keep append-only growth; rebuild for simplicity & consistency
            c.execute("DELETE FROM trades")
            for t in state.get("trade_history", []):
                c.execute("""
                    INSERT INTO trades (time, symbol, side, qty, price, type, leverage, commission, data_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    t.get("time"), t.get("symbol"), t.get("side"), t.get("qty"),
                    t.get("price"), t.get("type"), t.get("leverage", 1.0),
                    t.get("commission", 0.0), json.dumps(t)
                ))

            # Financing
            c.execute("DELETE FROM financing")
            for f in state.get("financing_history", []):
                c.execute("""
                    INSERT INTO financing (time, symbol, days, rate, notional, cost, data_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    f.get("time"), f.get("symbol"), f.get("days"), f.get("rate"),
                    f.get("notional"), f.get("cost"), json.dumps(f)
                ))

            # Equity curve
            c.execute("DELETE FROM equity_curve")
            for pt in state.get("equity_curve", []):
                c.execute("INSERT INTO equity_curve (date, equity) VALUES (?, ?)",
                          (pt.get("date"), pt.get("equity")))

            # Training answers
            c.execute("DELETE FROM training")
            for sid, ans in state.get("training_answers", {}).items():
                c.execute("INSERT INTO training (scenario_id, answer, updated_at) VALUES (?, ?, ?)",
                          (sid, ans, state.get("last_saved")))

            conn.commit()
            conn.close()
    except Exception as e:
        st.warning(f"Could not save to database: {e}")

# One-time migration from old JSON files if DB is empty
def _migrate_json_if_needed():
    if os.path.exists(DB_PATH):
        try:
            conn = _get_conn()
            n = conn.execute("SELECT COUNT(*) FROM meta").fetchone()[0]
            conn.close()
            if n > 0:
                return
        except Exception:
            pass
    for path in ["hf_terminal_memory.json", "hf_terminal_final.json"]:
        if os.path.exists(path):
            try:
                with open(path) as f:
                    data = json.load(f)
                base = default_state()
                settings = data.pop("settings", {})
                base.update(data)
                base["settings"].update(settings)
                save_state(base)
                break
            except Exception:
                continue

_migrate_json_if_needed()

if "state" not in st.session_state:
    st.session_state.state = load_state()
    st.session_state.training_answers = st.session_state.state.get("training_answers", {})
    st.session_state.training_idx = st.session_state.state.get("training_idx", 0)

state = st.session_state.state
settings = state["settings"]

# ============================================================
# LIVE TUTOR – WEB RESEARCH + MEMORY
# ============================================================
def load_tutor_messages(limit=80):
    init_db()
    msgs = []
    try:
        with _db_lock:
            conn = _get_conn()
            rows = conn.execute(
                "SELECT id, role, content, sources_json, created_at FROM tutor_messages ORDER BY id DESC LIMIT ?",
                (limit,)
            ).fetchall()
            conn.close()
        for r in reversed(rows):
            msgs.append({
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "sources": json.loads(r["sources_json"] or "[]"),
                "created_at": r["created_at"],
            })
    except Exception:
        pass
    return msgs

def save_tutor_message(role, content, sources=None):
    init_db()
    try:
        with _db_lock:
            conn = _get_conn()
            conn.execute(
                "INSERT INTO tutor_messages (role, content, sources_json, created_at) VALUES (?, ?, ?, ?)",
                (role, content, json.dumps(sources or []), datetime.now().isoformat())
            )
            conn.commit()
            conn.close()
    except Exception as e:
        st.warning(f"Could not save tutor message: {e}")

def clear_tutor_messages():
    init_db()
    with _db_lock:
        conn = _get_conn()
        conn.execute("DELETE FROM tutor_messages")
        conn.commit()
        conn.close()

def load_tutor_memory():
    init_db()
    mem = {}
    try:
        with _db_lock:
            conn = _get_conn()
            for row in conn.execute("SELECT key, value FROM tutor_memory"):
                mem[row["key"]] = row["value"]
            conn.close()
    except Exception:
        pass
    return mem

def save_tutor_memory_fact(key, value):
    init_db()
    with _db_lock:
        conn = _get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO tutor_memory (key, value, updated_at) VALUES (?, ?, ?)",
            (key, value, datetime.now().isoformat())
        )
        conn.commit()
        conn.close()

def _relevance_score(text, question):
    """Score how related a snippet is to the question (simple keyword overlap)."""
    if not text or not question:
        return 0.0
    stop = {"the", "a", "an", "is", "are", "of", "to", "in", "on", "for", "and", "or", "what", "how", "why", "do", "does", "can", "i", "my", "me", "it", "this", "that", "with", "about"}
    q_words = {w for w in "".join(ch.lower() if ch.isalnum() else " " for ch in question).split() if len(w) > 2 and w not in stop}
    t_words = set("".join(ch.lower() if ch.isalnum() else " " for ch in text).split())
    if not q_words:
        return 0.0
    hit = len(q_words & t_words)
    return hit / max(len(q_words), 1)

def local_finance_knowledge(question):
    """Accurate built-in answers for common finance/HF topics (used before web)."""
    q = (question or "").lower()
    kb = [
        (["margin call", "margin calls"],
         "**Margin call** means your broker requires more cash or collateral because losses reduced equity below the required margin. "
         "If you cannot meet it, positions are reduced or closed. Prevention: lower leverage, keep free cash buffer, size for stressed moves."),
        (["cfd financing", "overnight financing", "swap rate", "long vs short cfd", "cfd long", "cfd short"],
         "**CFD financing** is the overnight cost (or credit) of holding a leveraged CFD. "
         "Long CFDs usually **pay** a financing rate (borrow-like cost). Short CFDs may **receive** a smaller credit or still pay, depending on the broker and the underlying. "
         "Cost ≈ notional × (annual rate / 365) × days held. It is real P&L — not a fee you can ignore."),
        (["what is a cfd", "contract for difference", "cfds"],
         "A **CFD (Contract for Difference)** lets you trade price moves of an asset without owning it. You post margin, not full notional. "
         "Pros: leverage, long/short flexibility. Cons: financing costs, counterparty risk, gap risk, and possible margin calls."),
        (["sharpe ratio", "sharpe"],
         "The **Sharpe ratio** measures excess return per unit of volatility: (Return − Risk-free rate) / StdDev of returns. "
         "Higher is better, but it assumes roughly stable volatility and does not capture crash/tail risk well."),
        (["sortino"],
         "**Sortino ratio** is like Sharpe but divides by *downside* volatility only (penalises harmful volatility, not upside swings). "
         "Useful when return distribution is asymmetric."),
        (["value at risk", "var ", " var", "what is var", "cvar", "expected shortfall"],
         "**VaR (Value at Risk)** estimates a loss threshold you do not expect to exceed with a given confidence (e.g. 95%) over a horizon. "
         "**Expected Shortfall (CVaR)** is the average loss *beyond* VaR — better for tail awareness. "
         "Neither is a maximum loss: real crises can exceed model VaR. Use alongside stress tests and drawdown limits."),
        (["drawdown", "max drawdown"],
         "**Drawdown** is the peak-to-trough decline in equity. **Max drawdown** is the worst such decline over a period. "
         "Professionals manage size and hedges to keep drawdowns survivable for LPs and for their own decision quality."),
        (["position sizing", "how much to risk", "risk per trade", "kelly", "size a position", "position size"],
         "Common **position sizing**: risk a small fixed % of equity (e.g. 0.5–1%) to your stop/invalidation. "
         "Size = (equity × risk%) / |entry − invalidation|. "
         "If volatility rises, cut size. Fractional Kelly is a more advanced approach; full Kelly is usually too aggressive for funds."),
        (["risk management", "manage risk", "risk control", "risk limit", "risk framework"],
         "**Risk management** is a system, not a feeling. Core pieces: "
         "(1) position limits and invalidation-based sizing, "
         "(2) portfolio limits on gross/net/sector/factor exposure, "
         "(3) fund-level drawdown and leverage caps, "
         "(4) liquidity and financing stress tests, "
         "(5) pre-committed de-risk rules when losses mount. "
         "Order in a crisis: fund/margin the book → cut irreversible risk → communicate → only then seek opportunity."),
        (["market risk"],
         "**Market risk** is loss from market price moves — direction, beta, factors, rates, FX, etc. "
         "Controls: net/gross exposure limits, hedges, beta caps, scenario stress tests."),
        (["liquidity risk"],
         "**Liquidity risk** is the danger you cannot exit (or fund redemptions) without severe slippage. "
         "Controls: days-to-exit under stress, ADV limits, cash buffers, redemption terms matched to asset liquidity. "
         "In crises, liquidity disappears first for crowded and complex positions."),
        (["idiosyncratic risk", "single name", "concentration risk"],
         "**Idiosyncratic / concentration risk** is damage from one name or one theme. "
         "Controls: max position size, max theme exposure, explicit thesis + exit, avoid correlating the whole book to one story."),
        (["tail risk", "black swan", "gap risk"],
         "**Tail / gap risk** is large discontinuous loss (overnight gaps, halts, crashes). Stops may not fill at the stop. "
         "Controls: smaller size into events, options hedges where appropriate, avoid all-in binary bets, stress test 2× your normal stop."),
        (["gross exposure", "net exposure"],
         "**Gross exposure** = long % + short % (total footprint). **Net exposure** = long % − short % (directional bias). "
         "A book can be market-neutral (net ≈ 0) yet still very risky if gross is high and correlations spike."),
        (["hedge fund", "what is a hedge fund"],
         "A **hedge fund** is a private investment vehicle for sophisticated investors that seeks absolute returns using flexible strategies "
         "(long/short, macro, arb, etc.), often with leverage and less disclosure than mutual funds. Fees historically followed “2 and 20” structures (varies widely now)."),
        (["leverage"],
         "**Leverage** amplifies gains and losses. In CFDs/futures it is built into margin. Risk is not just “% move × size” — "
         "include financing, gaps, and forced deleveraging. High leverage in crises is a primary failure mode."),
        (["correlation", "diversification"],
         "**Diversification** helps only when correlations stay low. In crises, correlations often rise toward 1 — so calm-market diversification can fail when you need it most."),
        (["stop loss", "invalidation"],
         "A **stop** is a price (or rule) that exits the trade. Better practice: define **invalidation** (price, time, or event) before entry, and size so a stop-out is tolerable."),
        (["counterparty risk", "prime broker"],
         "**Counterparty risk** is loss if your broker, prime broker, or OTC counterparty fails or suddenly changes terms (haircuts, financing). "
         "Controls: diversify primes where possible, monitor collateral, avoid excessive concentration with one PB."),
    ]
    for keys, ans in kb:
        if any(k in q for k in keys):
            return ans
    return None

def web_research(query, max_results=5):
    """Fetch on-topic web snippets; filter low-relevance noise."""
    results = []
    q = (query or "").strip()
    if not q:
        return results

    # Prefer duckduckgo_search text results (usually more relevant than Instant Answer)
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            for r in ddgs.text(q, max_results=max_results + 3):
                results.append({
                    "title": r.get("title") or "",
                    "snippet": r.get("body") or r.get("snippet") or "",
                    "url": r.get("href") or r.get("link") or "",
                })
    except Exception:
        pass

    # DuckDuckGo Instant Answer only if still thin
    if len(results) < 2:
        try:
            import urllib.parse, urllib.request
            url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode({
                "q": q, "format": "json", "no_html": 1, "skip_disambig": 1
            })
            req = urllib.request.Request(url, headers={"User-Agent": "HFTerminalTutor/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if data.get("AbstractText"):
                results.append({
                    "title": data.get("Heading") or "Overview",
                    "snippet": data.get("AbstractText"),
                    "url": data.get("AbstractURL") or "",
                })
        except Exception:
            pass

    # Wikipedia only for short definition-style queries
    words = q.split()
    if len(results) < 2 and len(words) <= 6:
        try:
            import urllib.parse, urllib.request
            # Prefer finance-flavored title if needed
            wiki_q = q
            title = urllib.parse.quote(wiki_q.replace(" ", "_"))
            wurl = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
            req = urllib.request.Request(wurl, headers={"User-Agent": "HFTerminalTutor/1.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                w = json.loads(resp.read().decode("utf-8", errors="ignore"))
            extract = w.get("extract") or ""
            if extract and _relevance_score(extract, q) >= 0.2:
                results.append({
                    "title": w.get("title") or "Wikipedia",
                    "snippet": extract,
                    "url": (w.get("content_urls") or {}).get("desktop", {}).get("page") or "",
                })
        except Exception:
            pass

    # Relevance filter + de-dupe
    scored = []
    seen = set()
    for r in results:
        text = f"{r.get('title','')} {r.get('snippet','')}"
        key = (r.get("snippet") or "")[:50]
        if not key or key in seen:
            continue
        score = _relevance_score(text, q)
        if score < 0.15 and len(results) > 2:
            continue
        seen.add(key)
        scored.append((score, r))
    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored[:max_results]]

def portfolio_context_blurb(state):
    try:
        eq = portfolio_value(state)
        pos_n = len(state.get("positions") or {})
        names = [f"{p.get('symbol')}({p.get('type')})" for p in list((state.get("positions") or {}).values())[:6]]
        return (
            f"Your book: equity ≈ ${eq:,.0f} · cash ≈ ${state.get('cash',0):,.0f} · "
            f"positions = {pos_n}" + (f" ({', '.join(names)})" if names else "")
        )
    except Exception:
        return ""

def extract_memory_facts(question, answer):
    facts = []
    q = (question + " " + answer).upper()
    for sym in ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOG", "BTC", "ETH", "SPY", "QQQ"]:
        if sym in q:
            facts.append(("interest_symbol_" + sym, sym))
    for topic in ["CFD", "MARGIN", "SHARPE", "DRAWDOWN", "LEVERAGE", "CAPM", "OPTIONS", "MACRO", "HEDGE"]:
        if topic in q:
            facts.append(("interest_topic_" + topic.lower(), topic.lower()))
    return facts

def _finance_search_query(question):
    """Rewrite user questions into sharper finance-oriented search queries."""
    q = (question or "").strip()
    ql = q.lower()
    # Definition / how-it-works
    if any(w in ql for w in ["what is", "what's", "define", "meaning of", "explain"]):
        return q + " finance investing definition"
    if any(w in ql for w in ["how does", "how do", "how to"]):
        return q + " finance trading"
    if any(w in ql for w in ["difference between", "vs", "versus", "compared"]):
        return q + " finance comparison"
    if any(w in ql for w in ["should i", "is it good", "advice", "recommend"]):
        return q + " risk management investing considerations"
    # Already finance-flavoured
    finance_terms = ["finance", "invest", "market", "stock", "trading", "fund", "cfd", "option",
                     "bond", "fed", "rate", "margin", "leverage", "hedge", "portfolio", "risk",
                     "equity", "volatility", "drawdown", "sharpe", "liquidity", "macro"]
    if any(t in ql for t in finance_terms):
        return q
    return q + " finance markets"

def _extract_relevant_sentences(question, sources, max_points=5):
    """Pull the most question-relevant sentences from web snippets."""
    scored = []
    for s in sources:
        text = f"{s.get('title', '')}. {s.get('snippet', '')}"
        # Split roughly into sentences
        parts = []
        buf = ""
        for ch in text:
            buf += ch
            if ch in ".!?" and len(buf.strip()) > 30:
                parts.append(buf.strip())
                buf = ""
        if buf.strip():
            parts.append(buf.strip())
        for sent in parts:
            sc = _relevance_score(sent, question)
            if sc >= 0.18 and len(sent) > 25:
                scored.append((sc, sent, s.get("url") or "", s.get("title") or ""))
    scored.sort(key=lambda x: -x[0])
    # de-dupe similar starts
    out, seen = [], set()
    for sc, sent, url, title in scored:
        key = sent[:50].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"sentence": sent, "url": url, "title": title, "score": sc})
        if len(out) >= max_points:
            break
    return out

def tutor_build_answer(question, history, state, use_portfolio=True):
    """Finance-smart tutor: answer the question, then support with filtered research."""
    q = (question or "").strip()
    if not q:
        return "Ask a specific finance or markets question (e.g. risk, CFDs, sizing, macro).", []

    ql = q.lower()
    lines = []
    sources = []

    # --- Local knowledge (authoritative for core concepts) ---
    local = local_finance_knowledge(q)

    # --- Web research with finance-aware query ---
    search_q = _finance_search_query(q)
    web = web_research(search_q, max_results=6)
    # second pass if thin
    if len(web) < 2:
        web = web_research(q + " risk management investing", max_results=6)
    sources.extend(web)
    points = _extract_relevant_sentences(q, web, max_points=5)

    # === ANSWER SECTION (always lead with a real answer) ===
    lines.append("### Answer")
    if local:
        lines.append(local)
        if points:
            lines.append("")
            lines.append("**Additional points from current research:**")
            for p in points[:3]:
                lines.append(f"- {p['sentence']}")
    elif points:
        # Synthesize from research: lead sentence + bullets
        lines.append(points[0]["sentence"])
        if len(points) > 1:
            lines.append("")
            lines.append("**Key points:**")
            for p in points[1:]:
                lines.append(f"- {p['sentence']}")
        lines.append("")
        lines.append(
            "_Synthesized from open-web sources related to your question. "
            "Cross-check important decisions with primary data._"
        )
    else:
        lines.append(
            "I could not build a reliable on-topic answer from available sources for that wording.\n\n"
            "Try asking more specifically, for example:\n"
            "- What is a margin call and how do I avoid one?\n"
            "- How does CFD long vs short financing work?\n"
            "- How should I size a position for 1% equity risk?\n"
            "- What is the difference between VaR and max drawdown?\n"
            "- Explain liquidity risk for a hedge fund"
        )
    lines.append("")

    # === SOURCES (collapsed detail, not the main answer) ===
    useful_web = [s for s in web if _relevance_score((s.get("title") or "") + " " + (s.get("snippet") or ""), q) >= 0.12]
    if useful_web:
        lines.append("### Sources")
        for i, s in enumerate(useful_web[:4], 1):
            title = (s.get("title") or f"Source {i}").strip()
            url = s.get("url") or ""
            snip = (s.get("snippet") or "").strip()[:220]
            lines.append(f"**{i}. {title}**")
            if snip:
                lines.append(f"_{snip}_")
            if url:
                lines.append(f"[Open source]({url})")
            lines.append("")

    # === Live quote when asked ===
    tokens = [t.strip(".,?$!").upper() for t in q.replace(",", " ").split()]
    wants_price = any(w in ql for w in ["price", "quote", "trading at", "how much is", "last price", "worth"])
    for t in tokens:
        if wants_price and 2 <= len(t) <= 5 and t.isalpha():
            try:
                qq = get_quote(t)
                if qq and qq.get("price"):
                    lines.append(f"**Live quote ({qq.get('symbol', t)}):** ≈ **${qq['price']:,.4f}**")
                    sources.append({"title": f"Live {t}", "snippet": str(qq["price"]), "url": "yfinance"})
                    break
            except Exception:
                pass

    # === Decision support (only when relevant) ===
    decision_mode = any(w in ql for w in [
        "should i", "decide", "my portfolio", "my position", "size", "risk",
        "enter", "exit", "hedge", "margin", "cut", "add to", "advice"
    ])
    if use_portfolio and decision_mode:
        blurb = portfolio_context_blurb(state)
        if blurb:
            lines.append("### Your book (context)")
            lines.append(blurb)
        lines.append("")
        lines.append("### Decision checklist")
        lines.append("1. **Survival** — free cash / margin if the move gaps against you")
        lines.append("2. **Size** — risk a small % of equity to your invalidation")
        lines.append("3. **Liquidity** — can you exit under stress?")
        lines.append("4. **Thesis + invalidation** — written before you click")
        lines.append("5. **Process** — rule-based, not FOMO/revenge")
        lines.append("")

    # === Memory recall only when referenced ===
    if any(w in ql for w in ["earlier", "before", "last time", "we discussed", "you said", "remember"]):
        lines.append("### From earlier in this tutor chat")
        prior = [m for m in history if m["role"] in ("user", "assistant")][-6:]
        if prior:
            for m in prior:
                who = "You" if m["role"] == "user" else "Tutor"
                snippet = m["content"].replace("\n", " ")[:200]
                lines.append(f"- **{who}:** {snippet}")
        else:
            lines.append("No earlier tutor messages stored yet.")
        lines.append("")

    lines.append("---")
    lines.append("_Educational finance tutor — not investment advice._")
    answer = "\n".join(lines).strip()
    for k, v in extract_memory_facts(q, answer):
        save_tutor_memory_fact(k, v)
    return answer, sources

# ============================================================
# MARKET DATA HELPERS
# ============================================================
def normalize_symbol(symbol: str) -> str:
    symbol = symbol.upper().strip()
    crypto = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "BNB": "BNB-USD",
              "XRP": "XRP-USD", "ADA": "ADA-USD", "DOGE": "DOGE-USD", "AVAX": "AVAX-USD"}
    forex = {"EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "USDJPY=X",
             "AUDUSD": "AUDUSD=X", "USDCAD": "USDCAD=X", "USDCHF": "USDCHF=X"}
    return crypto.get(symbol, forex.get(symbol, symbol))

def get_quote(symbol: str):
    try:
        symbol = normalize_symbol(symbol)
        t = yf.Ticker(symbol)
        info = t.info
        price = (info.get("regularMarketPrice") or info.get("currentPrice") or
                 info.get("previousClose") or info.get("ask") or info.get("bid"))
        if price is None:
            hist = t.history(period="5d")
            if not hist.empty:
                price = float(hist["Close"].iloc[-1])
        if price is None:
            return None
        return {
            "symbol": symbol,
            "price": float(price),
            "name": info.get("shortName") or info.get("longName") or symbol,
            "currency": info.get("currency", "USD"),
            "change_pct": float(info.get("regularMarketChangePercent") or 0),
            "asset_type": "Crypto" if "-USD" in symbol else ("Forex" if symbol.endswith("=X") else "Equity")
        }
    except Exception:
        return None

def portfolio_value(state):
    total = state["cash"]
    for pos in state["positions"].values():
        q = get_quote(pos["symbol"])
        if q and q["price"]:
            total += pos["shares"] * q["price"]
    return total

def update_equity_curve(state):
    eq = portfolio_value(state)
    state["equity_curve"].append({"date": datetime.now().isoformat(), "equity": eq})
    state["equity_curve"] = state["equity_curve"][-2000:]

def pos_key(symbol, pos_type):
    return f"{normalize_symbol(symbol)}_{pos_type.upper()}"

def total_margin_used(state):
    return sum(pos.get("margin", 0) for pos in state["positions"].values() if pos.get("type") == "CFD")

# ============================================================
# AUTOMATED CFD FINANCING + MARGIN CALL
# ============================================================
def apply_cfd_financing_and_margin_call(state):
    today = date.today()
    long_rate = settings.get("cfd_long_rate", 0.085)
    short_rate = settings.get("cfd_short_rate", -0.015)
    total_financing = 0.0
    updated = False

    for key, pos in list(state["positions"].items()):
        if pos.get("type") != "CFD":
            continue

        last_date_str = pos.get("last_financing_date") or pos.get("open_date")
        if not last_date_str:
            pos["last_financing_date"] = today.isoformat()
            pos["open_date"] = today.isoformat()
            updated = True
            continue

        last_date = date.fromisoformat(last_date_str)
        days = (today - last_date).days
        if days <= 0:
            continue

        q = get_quote(pos["symbol"])
        if not q or not q["price"]:
            continue

        notional = abs(pos["shares"] * q["price"])
        rate = long_rate if pos["shares"] > 0 else short_rate
        financing_cost = notional * (rate / 365) * days

        state["cash"] -= financing_cost
        state["financing_paid"] = state.get("financing_paid", 0.0) + financing_cost
        total_financing += financing_cost

        event = {
            "date": today.isoformat(),
            "symbol": pos["symbol"],
            "side": "LONG" if pos["shares"] > 0 else "SHORT",
            "days": days,
            "notional": round(notional, 2),
            "rate_pct": round(rate * 100, 2),
            "cost": round(financing_cost, 2)
        }
        state.setdefault("financing_history", []).append(event)
        pos["last_financing_date"] = today.isoformat()
        updated = True

    # Margin Call Protection
    margin_used = total_margin_used(state)
    free_cash = state["cash"]
    threshold = settings.get("margin_call_threshold", 0.15)

    if margin_used > 0 and free_cash < margin_used * threshold:
        st.session_state.margin_call_triggered = True
        cfd_positions = [(k, p) for k, p in state["positions"].items() if p.get("type") == "CFD"]
        cfd_positions.sort(
            key=lambda x: abs(x[1]["shares"] * (get_quote(x[1]["symbol"])["price"] if get_quote(x[1]["symbol"]) else 0)),
            reverse=True
        )

        for key, pos in cfd_positions:
            if state["cash"] >= margin_used * threshold:
                break
            q = get_quote(pos["symbol"])
            if not q:
                continue
            reduce_qty = abs(pos["shares"]) * 0.5
            if reduce_qty < 0.0001:
                continue
            price = q["price"]
            direction = 1 if pos["shares"] > 0 else -1
            signed_reduce = reduce_qty * direction
            margin_release = pos["margin"] * 0.5
            state["cash"] += margin_release
            pos["margin"] *= 0.5
            pos["shares"] -= signed_reduce
            state["trade_history"].append({
                "time": datetime.now().isoformat(),
                "symbol": pos["symbol"],
                "side": "SELL" if direction > 0 else "BUY",
                "qty": reduce_qty,
                "price": price,
                "type": "CFD",
                "leverage": pos.get("leverage", 1),
                "commission": 0,
                "note": "MARGIN CALL REDUCTION"
            })
            if abs(pos["shares"]) < 0.0001:
                del state["positions"][key]
            margin_used = total_margin_used(state)
            updated = True

    if updated:
        state["financing_history"] = state.get("financing_history", [])[-300:]
        update_equity_curve(state)
        save_state(state)

    return total_financing

financing_today = apply_cfd_financing_and_margin_call(state)

# ============================================================
# ORDER EXECUTION (Spot + CFD)
# ============================================================
def execute_order(state, symbol, side, qty, price, pos_type="SPOT", leverage=1.0):
    symbol = normalize_symbol(symbol)
    key = pos_key(symbol, pos_type)
    commission = abs(qty * price * settings["commission_pct"])
    notional = qty * price
    today_str = date.today().isoformat()

    if pos_type == "SPOT":
        if side == "BUY":
            cost = notional + commission
            if cost > state["cash"]:
                return False, "Insufficient cash for Spot purchase"
            state["cash"] -= cost
            if key in state["positions"]:
                pos = state["positions"][key]
                new_qty = pos["shares"] + qty
                new_avg = (pos["shares"] * pos["avg_cost"] + notional) / new_qty
                state["positions"][key].update({"shares": new_qty, "avg_cost": new_avg})
            else:
                state["positions"][key] = {
                    "symbol": symbol, "type": "SPOT", "shares": qty,
                    "avg_cost": price, "leverage": 1.0, "margin": 0,
                    "open_date": today_str
                }
        else:
            if key not in state["positions"] or state["positions"][key]["shares"] < qty - 1e-9:
                return False, "Not enough shares to sell"
            proceeds = notional - commission
            avg = state["positions"][key]["avg_cost"]
            realized = (price - avg) * qty - commission
            state["positions"][key]["shares"] -= qty
            if state["positions"][key]["shares"] <= 1e-9:
                del state["positions"][key]
            state["cash"] += proceeds
            state["realized_pnl"] = state.get("realized_pnl", 0) + realized
    else:  # CFD
        margin_required = notional / leverage
        if margin_required + commission > state["cash"]:
            return False, "Insufficient margin for CFD"
        state["cash"] -= (margin_required + commission)
        signed_qty = qty if side == "BUY" else -qty
        if key in state["positions"]:
            old_margin = state["positions"][key].get("margin", 0)
            state["cash"] += old_margin
            del state["positions"][key]
        state["positions"][key] = {
            "symbol": symbol, "type": "CFD", "shares": signed_qty,
            "avg_cost": price, "leverage": leverage, "margin": margin_required,
            "open_date": today_str, "last_financing_date": today_str
        }

    state["trade_history"].append({
        "time": datetime.now().isoformat(),
        "symbol": symbol, "side": side, "qty": abs(qty),
        "price": price, "type": pos_type,
        "leverage": leverage if pos_type == "CFD" else 1.0,
        "commission": commission
    })
    update_equity_curve(state)
    save_state(state)   # persistent memory – survives app restart
    return True, "Order executed successfully"

# ============================================================
# SIDEBAR – clean fund snapshot
# ============================================================
current_equity = portfolio_value(state)
pnl = current_equity - STARTING_CAPITAL
pnl_pct = pnl / STARTING_CAPITAL * 100

st.sidebar.markdown("## 🏦 HF Terminal")
st.sidebar.caption("Paper fund · real market data")

st.sidebar.markdown("##### Portfolio")
st.sidebar.metric("Equity", f"${current_equity:,.0f}", f"{pnl_pct:+.2f}%")
st.sidebar.metric("Cash", f"${state['cash']:,.0f}")
st.sidebar.metric("Margin used", f"${total_margin_used(state):,.0f}")
st.sidebar.metric("Financing paid", f"${state.get('financing_paid', 0):,.2f}")

if financing_today != 0:
    st.sidebar.caption(f"Today's financing: ${financing_today:+,.2f}")
if st.session_state.get("margin_call_triggered"):
    st.sidebar.error("Margin call — positions reduced")

st.sidebar.markdown("---")
st.sidebar.markdown("##### Quick guide")
st.sidebar.markdown(
    "1. **Trade** on Dashboard  \n"
    "2. Check **Positions** & **Financing**  \n"
    "3. Train in **Crisis** / **Tutor**  \n"
    "4. Study **Lessons** on risk"
)
st.sidebar.markdown("---")
st.sidebar.caption(f"{len(state.get('trade_history', []))} trades logged")
if state.get("last_saved"):
    st.sidebar.caption(f"Saved {state['last_saved'][:16].replace('T', ' ')}")
with st.sidebar.expander("Reset fund"):
    reset_confirm = st.checkbox("Wipe all history", value=False)
    if st.button("Reset portfolio", type="secondary", disabled=not reset_confirm):
        st.session_state.state = default_state()
        st.session_state.training_answers = {}
        st.session_state.training_idx = 0
        save_state(st.session_state.state)
        st.rerun()

# ============================================================
# MAIN HEADER + TABS
# ============================================================
h1, h2 = st.columns([3, 1])
with h1:
    st.markdown("# Hedge Fund Terminal")
    st.caption("Trade · manage risk · train under pressure · research with the Live Tutor")
with h2:
    st.metric("Equity", f"${current_equity:,.0f}", f"{pnl_pct:+.2f}%")

tabs = st.tabs([
    "Home",
    "Positions",
    "Financing",
    "Performance",
    "Sizer",
    "Crisis",
    "Lessons",
    "Tutor",
    "Settings"
])

# -------------------- HOME (trade + overview) --------------------
with tabs[0]:
    if financing_today != 0:
        st.info(f"Overnight financing applied: **${financing_today:+,.2f}**")
    if st.session_state.get("margin_call_triggered"):
        st.error("Margin call — some CFD positions were reduced automatically.")

    # Compact KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Equity", f"${current_equity:,.0f}")
    k2.metric("Cash", f"${state['cash']:,.0f}")
    k3.metric("Open positions", f"{len(state.get('positions', {}))}")
    k4.metric("Margin used", f"${total_margin_used(state):,.0f}")
    k5.metric("Trades", f"{len(state.get('trade_history', []))}")

    st.markdown("### Trade")
    st.caption("Spot (full cash) or CFD (margin + financing). Orders save to the database.")

    td1, td2, td3, td4 = st.columns([1.2, 1, 1, 1.2])
    with td1:
        trade_symbol = st.text_input("Symbol", "AAPL", key="deck_symbol").upper()
    with td2:
        trade_side = st.radio("Side", ["BUY", "SELL"], horizontal=True, key="deck_side")
    with td3:
        trade_qty = st.number_input("Quantity", min_value=0.0001, value=10.0, format="%.4f", key="deck_qty")
    with td4:
        pos_type = st.selectbox("Position Type", ["SPOT (Cash / Physical)", "CFD (Leveraged)"], key="deck_type")

    leverage = 1.0
    q_preview = get_quote(trade_symbol)
    prev1, prev2, prev3 = st.columns(3)
    with prev1:
        if q_preview:
            st.metric("Last Price", f"${q_preview['price']:,.4f}")
        else:
            st.metric("Last Price", "—")
    with prev2:
        if "CFD" in pos_type:
            leverage = st.slider("Leverage", 1.0, 20.0, 5.0, 0.5, key="deck_lev")
            st.caption(f"Long {settings['cfd_long_rate']*100:.1f}% · Short {settings['cfd_short_rate']*100:.1f}%")
        else:
            st.caption("Spot uses full cash · no leverage")
    with prev3:
        if q_preview:
            notional = trade_qty * q_preview["price"]
            if "CFD" in pos_type:
                st.metric("Margin Required", f"${notional/leverage:,.0f}")
            else:
                st.metric("Cash Required", f"${notional:,.0f}")

    if st.button("Submit Order", type="primary", key="deck_submit"):
        q = get_quote(trade_symbol)
        if not q:
            st.error("Could not fetch price — check symbol.")
        else:
            ptype = "CFD" if "CFD" in pos_type else "SPOT"
            success, msg = execute_order(state, trade_symbol, trade_side, trade_qty, q["price"], ptype, leverage)
            if success:
                save_state(state)
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    st.markdown("---")
    st.markdown("### Portfolio Snapshot")

    if len(state["equity_curve"]) > 2:
        eq_df = pd.DataFrame(state["equity_curve"])
        eq_df["date"] = pd.to_datetime(eq_df["date"])
        eq_df = eq_df.sort_values("date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=eq_df["date"], y=eq_df["equity"], mode="lines", name="Equity",
            line=dict(color="#3ddc97", width=2.6),
            fill="tozeroy", fillcolor="rgba(61, 220, 151, 0.12)"
        ))
        fig.add_hline(y=STARTING_CAPITAL, line_dash="dot", line_color="#8b9cab",
                      annotation_text="Starting Capital", annotation_position="bottom right")
        fig.update_layout(
            title="Fund Equity Curve", height=400,
            template="plotly_dark",
            paper_bgcolor="#0b0f14",
            plot_bgcolor="#0e1319",
            font=dict(color="#e6edf3"),
            margin=dict(l=20, r=20, t=50, b=20),
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)

    if state["positions"]:
        alloc_data = []
        for pos in state["positions"].values():
            q = get_quote(pos["symbol"])
            if q:
                value = abs(pos["shares"] * q["price"])
                alloc_data.append({"Symbol": f"{pos['symbol']} ({pos['type']})", "Value": value})
        if alloc_data:
            alloc_df = pd.DataFrame(alloc_data)
            fig_pie = px.pie(
                alloc_df, values="Value", names="Symbol", title="Current Allocation",
                hole=0.42,
                color_discrete_sequence=["#3ddc97", "#14b8a6", "#2dd4bf", "#5eead4", "#99f6e4", "#6ee7b7", "#34d399"]
            )
            fig_pie.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b0f14",
                font=dict(color="#e6edf3"),
                height=360, margin=dict(t=40, b=20, l=20, r=20)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

# -------------------- POSITIONS --------------------
with tabs[1]:
    st.subheader("Open Positions – Spot & CFD Books")
    if not state["positions"]:
        st.info("No open positions yet. Place a trade on the **Home** tab.")
    else:
        rows = []
        for key, pos in state["positions"].items():
            q = get_quote(pos["symbol"])
            price = q["price"] if q else 0
            mv = pos["shares"] * price
            upnl = mv - (pos["shares"] * pos["avg_cost"])
            rows.append({
                "Symbol": pos["symbol"],
                "Type": pos["type"],
                "Side": "LONG" if pos["shares"] > 0 else "SHORT",
                "Qty": abs(round(pos["shares"], 4)),
                "Leverage": f"{pos.get('leverage',1):.1f}x",
                "Avg Cost": f"{pos['avg_cost']:.4f}",
                "Last": f"{price:.4f}",
                "Value": f"${abs(mv):,.0f}",
                "Unrealized P&L": f"${upnl:+,.0f}",
                "Margin": f"${pos.get('margin',0):,.0f}"
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# -------------------- FINANCING HISTORY --------------------
with tabs[2]:
    st.subheader("Detailed Financing History")
    history = state.get("financing_history", [])
    if not history:
        st.info("No financing events yet. Open CFD positions and return tomorrow (or change system date to test).")
    else:
        df = pd.DataFrame(history[::-1])
        st.dataframe(df, use_container_width=True, hide_index=True)
        paid = sum(e["cost"] for e in history if e["cost"] > 0)
        received = sum(-e["cost"] for e in history if e["cost"] < 0)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Paid (Longs)", f"${paid:,.2f}")
        c2.metric("Total Received (Shorts)", f"${received:,.2f}")
        c3.metric("Net Financing Cost", f"${state.get('financing_paid',0):+,.2f}")

# -------------------- PERFORMANCE --------------------
with tabs[3]:
    st.subheader("Performance Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Return", f"{pnl_pct:+.2f}%")
    c2.metric("Realized P&L", f"${state.get('realized_pnl',0):+,.2f}")
    c3.metric("Net Financing", f"${state.get('financing_paid',0):+,.2f}")
    c4.metric("Current Equity", f"${current_equity:,.0f}")
    st.write(f"Total trades recorded: **{len(state['trade_history'])}**")

# -------------------- POSITION SIZER --------------------
with tabs[4]:
    st.subheader("Professional Position Size Calculator")
    st.caption("Classic hedge fund rule: risk only 0.5–2% of equity per idea")
    col1, col2 = st.columns(2)
    with col1:
        eq = st.number_input("Fund Equity ($)", value=float(current_equity), step=10000.0)
        risk_pct = st.number_input("Risk per Trade (%)", value=1.0, step=0.25) / 100
    with col2:
        entry = st.number_input("Entry Price", value=100.0, format="%.4f")
        stop = st.number_input("Stop-Loss Price", value=95.0, format="%.4f")
    risk_amount = eq * risk_pct
    risk_per_unit = abs(entry - stop)
    size = risk_amount / risk_per_unit if risk_per_unit > 0 else 0
    pos_value = size * entry
    m1, m2, m3 = st.columns(3)
    m1.metric("Recommended Size", f"{size:.4f}")
    m2.metric("Position Value", f"${pos_value:,.0f}")
    m3.metric("Capital at Risk", f"${risk_amount:,.0f}")
    if eq > 0 and pos_value / eq > settings["max_position_pct"]:
        st.warning(f"This size exceeds your max position limit ({settings['max_position_pct']*100:.0f}% of equity)")

# -------------------- CRISIS MANAGER --------------------
with tabs[5]:
    st.header("🎮 Crisis Manager")
    st.caption("Train the exact decision muscles a hedge-fund manager needs when markets break")

    mode = st.radio(
        "Choose Training Mode",
        ["Hard Mode (Live Simulation)", "Decision Training Bank (Scenarios + Written Answers)", "QNT Drill (EV / Probability / Market Making)"],
        horizontal=True
    )

    if "game" not in st.session_state:
        st.session_state.game = {
            "active": False, "round": 0, "capital": 1_000_000.0,
            "history": [], "max_rounds": 10, "peak": 1_000_000.0,
            "stress": 0, "consecutive_losses": 0, "process_score": 0
        }
    game = st.session_state.game

    # ========== QNT DRILL ==========
    if mode == "QNT Drill (EV / Probability / Market Making)":
        st.subheader("⚡ QNT Drill — Market Making & Quantitative Reasoning")
        st.caption("Timed drills used in real quant / prop trading interviews. Think in EV, update beliefs, and make markets.")

        QNT_QUESTIONS = [
            {
                "id": "D1", "cat": "MARKET MAKING", "diff": "MD",
                "prompt": "You roll a fair 6-sided die. You can take the dollar amount shown, or pay $1 to re-roll once. What is the fair value of this game?",
                "answer": "3.83",
                "solution": "EV of a single roll = $3.50. Re-roll only if you see 1 or 2 (EV of re-roll = 3.50 − 1 = 2.50).\nOptimal policy EV = (4/6)×4.5 + (2/6)×2.50 = 3.00 + 0.833 = **$3.83**.",
                "type": "numeric"
            },
            {
                "id": "D2", "cat": "PROBABILITY", "diff": "MD",
                "prompt": "You have two coins: fair (50/50) and biased (75% Heads). You pick one at random and flip Heads twice. Probability you picked the biased coin?",
                "answer": "0.6923",
                "solution": "Bayes: P(Biased|HH) = [0.5×0.75²] / [0.5×0.75² + 0.5×0.5²] = 0.28125 / (0.28125+0.125) = 0.28125/0.40625 = **9/13 ≈ 69.23%**.",
                "type": "numeric"
            },
            {
                "id": "D3", "cat": "LOGIC", "diff": "MD",
                "prompt": "Secretary problem with 100 candidates. You must hire or reject immediately. Strategy that maximises chance of hiring the single best? Approximate success probability?",
                "answer": "37 / 36.8%",
                "solution": "Reject the first n/e ≈ **37** candidates (set benchmark). Hire the next candidate better than all seen so far. Success probability → **1/e ≈ 36.8%**.",
                "type": "text"
            },
            {
                "id": "D4", "cat": "LOGIC", "diff": "POD LEAD",
                "prompt": "5 rational greedy pirates split 100 gold coins. Most senior proposes; needs ≥50% yes votes (incl. self) or is thrown overboard. What does the most senior propose?",
                "answer": "[98, 0, 1, 0, 1]",
                "solution": "Backward induction:\n- 2 pirates: senior takes 100.\n- 3: needs 1 more vote → gives 1 to the poorest, keeps 99.\n- 4: gives 1 to the one who would get 0 next, keeps 99.\n- 5: needs 2 votes → gives 1 each to the two who would get 0 in the 4-pirate game → **[98, 0, 1, 0, 1]**.",
                "type": "text"
            },
            {
                "id": "D5", "cat": "OPTIONS", "diff": "MD",
                "prompt": "Stock at $100, μ=0, σ=50% annual. As t→∞ under GBM, what happens to the stock price almost surely? Why does E[S_t] still equal 100?",
                "answer": "Goes to 0 a.s.",
                "solution": "S_t = 100 × exp(−½σ²t + σW_t). Median path decays at −½σ²t → **S_t → 0 almost surely**. Expectation remains 100 because the distribution is heavily right-skewed (rare huge paths pull the mean up).",
                "type": "text"
            },
            {
                "id": "D6", "cat": "OPTIONS", "diff": "POD LEAD",
                "prompt": "Why does a desk hedge a short Digital Call with a tight Call Spread? What happens to Gamma if the underlying pins at the strike near expiry?",
                "answer": "Bounded gamma / infinite gamma",
                "solution": "A digital has a discontinuous payoff → **Gamma → ∞** at the strike as T→0. A tight call spread (K−ε to K+ε) approximates the digital, **caps max payout and bounds Gamma**, so delta-hedging remains feasible and slippage is controlled.",
                "type": "text"
            },
            {
                "id": "D7", "cat": "MARKET MAKING", "diff": "MD",
                "prompt": "You are making a market on the sum of 3 fair 6-sided dice. After the first roll lands on 6, what is your new fair value? Quote a 2-point wide market around it.",
                "answer": "13.5 / 12.5-14.5",
                "solution": "Two remaining dice: EV = 3.5 + 3.5 = 7. Plus the 6 already showing → **fair value = 13.5**.\nA clean 2-point market: **12.5 / 14.5** (or 13–15 if integer constrained).",
                "type": "text"
            },
            {
                "id": "D8", "cat": "PROBABILITY", "diff": "MD",
                "prompt": "A standard 52-card deck is shuffled. Cards flipped one by one. Before each flip you may bet any amount up to bankroll on Red or Black (even money). Start with $100. What is the maximum *guaranteed* amount you can finish with by perfect play?",
                "answer": "~908.13",
                "solution": "By betting to equalise both colour paths at every step you can guarantee:\n100 × 2^52 / C(52,26) ≈ **$908.13**.\nThis is the classic combinatorial hedging / Kelly-style path-equalisation result.",
                "type": "numeric"
            },
            {
                "id": "D9", "cat": "MENTAL MATH", "diff": "JD",
                "prompt": "What is the cube root of 438,976? (60-second drill)",
                "answer": "76",
                "solution": "Last digit 6 → unit digit of root is 6.\nDrop last three digits → 438 lies between 7³=343 and 8³=512 → tens digit 7.\n**76** (check: 76³ = 438,976).",
                "type": "numeric"
            },
            {
                "id": "D10", "cat": "MENTAL MATH", "diff": "JD",
                "prompt": "A $45M notional position moves by 17 bps. Exact dollar P&L?",
                "answer": "76500",
                "solution": "1 bp on $1M = $100.\n1 bp on $45M = $4,500.\n17 bp × $4,500 = **$76,500**.",
                "type": "numeric"
            },
            {
                "id": "D11", "cat": "MARKET MAKING", "diff": "POD LEAD",
                "prompt": "Fair value of a game: roll a die, take the face value in dollars. You may re-roll once for free if you dislike the first result. Fair value?",
                "answer": "4.25",
                "solution": "Keep 4,5,6 (avg 5). Re-roll 1,2,3 (then expect 3.5).\nEV = (3/6)×5 + (3/6)×3.5 = 2.5 + 1.75 = **$4.25**.",
                "type": "numeric"
            },
            {
                "id": "D12", "cat": "PROBABILITY", "diff": "MD",
                "prompt": "You flip a fair coin until you see HH. What is the expected number of flips?",
                "answer": "6",
                "solution": "Classic states method: E₀ = 1 + 0.5 E₀ + 0.5 E_H; E_H = 1 + 0.5 E₀ + 0.5·0 → **E₀ = 6**.",
                "type": "numeric"
            },
        ]

        # Session state for drill
        if "qnt" not in st.session_state:
            st.session_state.qnt = {
                "idx": 0, "streak": 0, "best_streak": 0,
                "score": 0.0, "answered": {}, "show_sol": False,
                "filter_cat": "ALL"
            }
        qnt = st.session_state.qnt

        # Filters
        cats = ["ALL", "PROBABILITY", "MARKET MAKING", "OPTIONS", "LOGIC", "MENTAL MATH"]
        qnt["filter_cat"] = st.selectbox("Category", cats, index=cats.index(qnt.get("filter_cat", "ALL")))
        pool = [q for q in QNT_QUESTIONS if qnt["filter_cat"] == "ALL" or q["cat"] == qnt["filter_cat"]]
        if not pool:
            pool = QNT_QUESTIONS
        idx = qnt["idx"] % len(pool)
        q = pool[idx]

        # Scoreboard
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("STREAK", f"{qnt['streak']:02d}")
        c2.metric("BEST STREAK", f"{qnt['best_streak']:02d}")
        c3.metric("EV SCORE", f"${qnt['score']:+,.0f}")
        c4.metric("PROGRESS", f"{len(qnt['answered'])}/{len(QNT_QUESTIONS)}")

        st.markdown("---")
        st.markdown(f"**[{q['cat']}]** · Difficulty: **{q['diff']}** · Prompt #{q['id']}")
        st.info(q["prompt"])

        user_input = st.text_input("Your answer (number or short text)", key=f"qnt_in_{q['id']}")
        # Optional market-making fields for relevant questions
        if q["cat"] == "MARKET MAKING":
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                bid = st.number_input("BID", value=0.0, step=0.25, key=f"bid_{q['id']}")
            with mc2:
                ask = st.number_input("ASK", value=0.0, step=0.25, key=f"ask_{q['id']}")
            with mc3:
                mid = st.number_input("EXACT EV / MID", value=0.0, step=0.25, key=f"mid_{q['id']}")

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Submit Answer", type="primary", key="qnt_submit"):
                # Simple scoring heuristic
                correct = False
                ans_clean = str(q["answer"]).lower().replace(" ", "")
                user_clean = (user_input or "").lower().replace(" ", "")
                if ans_clean in user_clean or user_clean in ans_clean:
                    correct = True
                # numeric tolerance
                try:
                    if abs(float(user_input) - float(q["answer"])) / max(abs(float(q["answer"])), 1e-9) < 0.03:
                        correct = True
                except Exception:
                    pass
                if correct:
                    qnt["streak"] += 1
                    qnt["best_streak"] = max(qnt["best_streak"], qnt["streak"])
                    qnt["score"] += 250 * (1.2 if q["diff"] == "POD LEAD" else 1.0)
                    st.success(f"Correct · Streak {qnt['streak']} · +EV")
                else:
                    qnt["streak"] = 0
                    qnt["score"] -= 100
                    st.error("Incorrect or incomplete — study the solution.")
                qnt["answered"][q["id"]] = {"user": user_input, "correct": correct}
                qnt["show_sol"] = True
                st.session_state.qnt = qnt
                st.rerun()
        with b2:
            if st.button("Show Solution", key="qnt_sol"):
                qnt["show_sol"] = True
                st.session_state.qnt = qnt
                st.rerun()
        with b3:
            if st.button("Next →", key="qnt_next"):
                qnt["idx"] = (idx + 1) % len(pool)
                qnt["show_sol"] = False
                st.session_state.qnt = qnt
                st.rerun()

        if qnt.get("show_sol") or q["id"] in qnt["answered"]:
            st.success("Solution")
            st.markdown(q["solution"])
            st.caption(f"Reference answer: **{q['answer']}**")

        st.progress(len(qnt["answered"]) / max(len(QNT_QUESTIONS), 1))

    # ========== DECISION TRAINING BANK ==========
    elif mode == "Decision Training Bank (Scenarios + Written Answers)":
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
                # Persist training progress into fund memory
                state["training_answers"] = st.session_state.training_answers
                state["training_idx"] = st.session_state.training_idx
                save_state(state)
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
            ### Hard Mode – Unlimited Crisis Simulation
            Manage a **$1,000,000** pod for **as many rounds as you want**.

            Every round you decide:
            - Capital Deployment (0–100%)
            - Leverage (1x–12x)
            - Hedge Level (0–50%)
            - Risk Stance (Stay Disciplined / Increase Risk / De-risk)

            **Scoring prioritizes process over outcome.**  
            Revenge trading, FOMO and ignoring drawdowns are heavily punished.

            Click **End Simulation & Get Teaching Notes** anytime to stop and receive a full debrief.
            Simulation also ends if capital falls below $400,000 (effective blow-up).
            """)
        if st.button("🔥 Start Unlimited Simulation", type="primary", use_container_width=True):
            st.session_state.game = {
                "active": True, "round": 0, "capital": 1_000_000.0,
                "history": [], "max_rounds": 10**9, "peak": 1_000_000.0,
                "stress": 0, "consecutive_losses": 0, "process_score": 0,
                "ended": False
            }
            st.rerun()
        else:
            round_num = game["round"]
            st.subheader(f"Round {round_num + 1}  |  Stress: {game['stress']}/100  |  Unlimited")
            st.progress(min(game["stress"] / 100, 1.0))

            c1, c2, c3 = st.columns(3)
            c1.metric("Pod Capital", f"${game['capital']:,.0f}")
            c2.metric("Peak Capital", f"${game['peak']:,.0f}")
            dd = (game["capital"] - game["peak"]) / game["peak"] if game["peak"] > 0 else 0
            c3.metric("Current Drawdown", f"{dd*100:.1f}%")

        user_ended = game.get("ended", False)
        if user_ended or game["capital"] < 400_000:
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

            st.success("🏁 Simulation Ended — Teaching Debrief")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Final Capital", f"${game['capital']:,.0f}")
            m2.metric("Total Return", f"{total_return:+.1f}%")
            m3.metric("Max Drawdown", f"{max_dd*100:.1f}%")
            m4.metric("Final Score", f"{final_score:.0f}")
            st.caption(f"Rounds completed: {len(game.get('history', []))}")

            if final_score > 100:
                st.balloons()
                st.markdown("### 🏆 Elite Risk Manager")
            elif final_score > 40:
                st.markdown("### 👍 Competent – Keep refining process")
            else:
                st.markdown("### 💥 Hard lesson. Study the notes below carefully.")

            # ----- AUTO TEACHING NOTES -----
            st.markdown("### 📘 Teaching Notes for This Run")
            notes = []
            hist = game.get("history", [])
            if not hist:
                notes.append("No rounds played — start a simulation and make decisions under stress to generate personalised notes.")
            else:
                avg_lev = np.mean([h["leverage"] for h in hist])
                avg_deploy = np.mean([h["deploy"] for h in hist])
                revenge = sum(1 for h in hist if "Revenge" in h.get("process_note", ""))
                forced = sum(1 for h in hist if "Forced deleveraging" in h.get("process_note", ""))
                good_restraint = sum(1 for h in hist if "Good restraint" in h.get("process_note", ""))
                deep_dd_risk = sum(1 for h in hist if "deep drawdown" in h.get("process_note", ""))

                avg_reason = np.mean([h.get("reason_score", 0) for h in hist]) if hist else 0
                weak_reason = sum(1 for h in hist if h.get("reason_score", 0) < 1)
                strong_reason = sum(1 for h in hist if h.get("reason_score", 0) >= 3)
                all_rectify = []
                for h in hist:
                    all_rectify.extend(h.get("rectify", []))

                notes.append(f"**Rounds played:** {len(hist)}. Average deploy {avg_deploy*100:.0f}%, average leverage {avg_lev:.1f}x.")
                notes.append(f"**Reasoning quality:** average keyword depth {avg_reason:.1f}/5 · strong rounds {strong_reason} · weak rounds {weak_reason}.")
                if weak_reason:
                    notes.append("**Reasoning gap:** Several rounds lacked risk/survival/process language. Train yourself to write the hierarchy *before* touching size.")
                if strong_reason and weak_reason == 0:
                    notes.append("**Reasoning strength:** Consistently multi-dimensional reasoning — maintain that standard under higher stress.")
                if avg_lev >= 5:
                    notes.append("**Leverage:** Your average leverage was high. In real crises, financing and gap risk punish high leverage first. Practice surviving with lower leverage before scaling.")
                elif avg_lev <= 2.5:
                    notes.append("**Leverage:** Conservative leverage helped survival. Next skill: when (if ever) to selectively increase risk after the storm passes — never during the storm.")
                if revenge:
                    notes.append(f"**Revenge trading:** Detected in {revenge} round(s). This is one of the most expensive habits. Rule: after a loss, mandatory neutral stance for the next decision.")
                if forced:
                    notes.append(f"**Forced deleveraging:** Appeared {forced} time(s). When net exposure is too high into a crash, losses accelerate. Cut beta early; do not wait for clarity.")
                if deep_dd_risk:
                    notes.append(f"**Risk while in drawdown:** You increased risk while already in a deep hole ({deep_dd_risk} time(s)). Professional rule: drawdown → smaller size, not larger.")
                if good_restraint:
                    notes.append(f"**Restraint:** Good restraint noted {good_restraint} time(s). Keep reinforcing that muscle — it is rare and valuable.")
                if max_dd < -0.25:
                    notes.append("**Drawdown depth:** Max drawdown exceeded 25%. Institutional LPs often redeem or lose confidence well before that. Train to keep DD shallower via earlier de-risking.")
                if total_return > 0 and game.get("process_score", 0) < 0:
                    notes.append("**Process vs outcome:** You finished up on P&L but process score was weak. Lucky outcomes that reward bad process are dangerous — they teach the wrong lesson.")
                if total_return < 0 and game.get("process_score", 0) > 20:
                    notes.append("**Process vs outcome:** Capital was down but process score was solid. That is a successful training run — you practiced correct behaviour under fire.")
                if all_rectify:
                    notes.append("**Top corrections from this run:**")
                    for item in list(dict.fromkeys(all_rectify))[:6]:
                        notes.append(f"→ {item}")
                notes.append("**Crisis hierarchy to memorise:** (1) Can we fund/margin the book? (2) Cut irreversible risk. (3) Communicate facts. (4) Only then hunt opportunity.")
                notes.append("**Next practice focus:** Run another unlimited simulation; force every reasoning box to name survival + size + the rule you are following.")

            for n in notes:
                st.markdown(f"- {n}")

            st.markdown("### Round-by-Round Decision Review (with reasoning grade)")
            for h in hist:
                with st.expander(f"Round {h['round']}: {h['scenario']} → {h['pnl_pct']*100:+.1f}% · reason {h.get('reason_score',0)}/5"):
                    st.write(f"Deploy {h['deploy']*100:.0f}% | Leverage {h['leverage']:.1f}x | Hedge {h['hedge']*100:.0f}% | Stance: {h.get('stance','')}")
                    st.write(f"Market: {h['market_move']*100:+.1f}%")
                    if h.get("reasoning"):
                        st.markdown(f"**Your reasoning:** {h['reasoning']}")
                    for fb in h.get("reasoning_feedback", []):
                        st.markdown(f"- {fb}")
                    if h.get("rectify"):
                        st.error("Rectify")
                        for r in h["rectify"]:
                            st.markdown(f"- {r}")
                    st.info(h["lesson"])
                    if h.get("process_note"):
                        st.warning(h["process_note"])

            if st.button("🔄 New Simulation"):
                st.session_state.game = {
                    "active": False, "round": 0, "capital": 1_000_000.0,
                    "history": [], "max_rounds": 10**9, "peak": 1_000_000.0,
                    "stress": 0, "consecutive_losses": 0, "process_score": 0,
                    "ended": False
                }
                st.rerun()
        else:
            # End simulation control
            if st.button("📋 End Simulation & Get Teaching Notes", type="secondary"):
                game["ended"] = True
                st.session_state.game = game
                st.rerun()

            scenario = SCENARIOS[round_num % len(SCENARIOS)]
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

            st.markdown("### Why this decision? (required)")
            st.caption("State your reasoning *before* you lock in. Good answers mention risk, survival, size, liquidity, or process — not just direction.")
            reasoning = st.text_area(
                "Entry / applied reasoning",
                height=110,
                placeholder="Example: Stress is elevated and we are in drawdown, so I am cutting deploy and leverage to protect margin and avoid forced selling. Opportunity comes after survival.",
                key=f"reason_{round_num}"
            )

            lock_disabled = len((reasoning or "").strip()) < 25
            if lock_disabled:
                st.warning("Write at least a short reasoning (≈25+ characters) before locking the decision.")

            if st.button("🔒 LOCK IN DECISION", type="primary", use_container_width=True, disabled=lock_disabled):
                net_exposure = exposure * (1 - hedge)
                pnl_pct = actual_move * net_exposure - hedge_cost
                if lev >= 4:
                    pnl_pct -= 0.0015 * lev

                process_note = ""
                process_points = 0
                rectify = []
                reasoning_feedback = []
                rlow = (reasoning or "").lower()

                # --- Reasoning quality assessment ---
                reason_keywords = {
                    "survival": ["surviv", "margin", "fund the book", "cash", "blow", "ruin"],
                    "risk_size": ["size", "expos", "leverage", "deploy", "risk budget", "drawdown"],
                    "liquidity": ["liquid", "exit", "gap", "slippage", "financing", "borrow"],
                    "process": ["rule", "pre-commit", "discipline", "process", "playbook", "limit"],
                    "regime": ["stress", "correlation", "crisis", "volatil", "regime", "panic"],
                }
                hits = {k: any(w in rlow for w in words) for k, words in reason_keywords.items()}
                reason_score = sum(hits.values())
                if reason_score >= 3:
                    process_points += 15
                    reasoning_feedback.append("Strong reasoning: you addressed multiple professional dimensions (risk/survival/process).")
                elif reason_score >= 1:
                    process_points += 5
                    reasoning_feedback.append("Partial reasoning: some risk language present — go deeper on survival hierarchy and size next time.")
                else:
                    process_points -= 10
                    reasoning_feedback.append("Weak reasoning: little focus on risk, size, liquidity, or process. Directional stories without risk control are not enough.")
                    rectify.append("Before each lock-in, explicitly answer: What can kill the book? What size keeps us alive? What rule am I following?")

                if hits.get("survival"):
                    process_points += 3
                if game["stress"] >= 55 and not (hits.get("survival") or hits.get("risk_size")):
                    process_points -= 8
                    reasoning_feedback.append("High-stress scenario but reasoning barely mentioned survival or size — mismatch.")
                    rectify.append("In high stress, first sentence should be about margin/cash/net exposure, not about 'buying the dip'.")

                # --- Outcome / stance process checks ---
                if net_exposure > 3.5 and actual_move < -0.09:
                    pnl_pct *= 1.15
                    process_note += "Forced deleveraging amplified losses. "
                    process_points -= 15
                    rectify.append("Cap net exposure in violent regimes; hedge or cut beta before the move, not after.")
                elif net_exposure < 1.8 and abs(actual_move) > 0.10:
                    process_points += 8
                    process_note += "Good restraint in extreme conditions. "

                if stance == "Stay Disciplined":
                    process_points += 12
                elif stance == "Increase Risk (FOMO/Revenge)" and game["consecutive_losses"] > 0:
                    process_points -= 20
                    process_note += "Revenge trading detected. "
                    rectify.append("After losses, mandatory discipline stance for the next round — no size increases to 'win it back'.")
                elif stance == "De-risk Aggressively" and game["capital"] > game["peak"] * 0.92:
                    process_points += 5

                current_dd = (game["capital"] - game["peak"]) / game["peak"]
                if current_dd < -0.12 and deploy_pct > 0.6:
                    process_points -= 12
                    process_note += "Increased risk while already in deep drawdown. "
                    rectify.append("When DD < −12%, default to lower deploy — recover the right to take risk first.")

                # Align reasoning with action
                if stance == "Increase Risk (FOMO/Revenge)" and (hits.get("survival") or hits.get("process")):
                    reasoning_feedback.append("Your words mentioned survival/process but your stance increased risk — actions and reasoning conflicted.")
                    process_points -= 8
                    rectify.append("Make stance match the written reasoning. Inconsistency is a red flag in real risk reviews.")
                if stance == "De-risk Aggressively" and deploy_pct > 0.7 and lev >= 4:
                    reasoning_feedback.append("Stance says de-risk but deploy/leverage still high — incomplete application.")
                    rectify.append("De-risk means lower deploy *and* leverage, not only a label.")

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
                    "process_note": process_note,
                    "reasoning": reasoning.strip(),
                    "reasoning_feedback": reasoning_feedback,
                    "rectify": rectify,
                    "reason_score": reason_score,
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
                if last.get("reasoning"):
                    st.markdown(f"**Your reasoning was:** _{last['reasoning'][:300]}{'…' if len(last['reasoning'])>300 else ''}_")
                for fb in last.get("reasoning_feedback", []):
                    st.markdown(f"- {fb}")
                if last.get("rectify"):
                    st.error("**Where you went wrong / what to rectify**")
                    for r in last["rectify"]:
                        st.markdown(f"- {r}")
                elif last.get("reason_score", 0) >= 3 and not last.get("process_note"):
                    st.success("Reasoning and process aligned well this round — repeat that standard.")

# -------------------- LESSONS --------------------
with tabs[6]:
    st.header("📚 Hedge Fund Knowledge Base")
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

    with st.expander("6. Risk Management Practices (How Professionals Actually Think)", expanded=True):
        st.markdown("""
Risk management in a real fund is multi-layered and deliberately boring until it is not.  
**Edge is optional. Survival is not.**

**Three layers of risk control**

**1) Position level**  
Every idea needs: thesis, invalidation, max size, exit plan, and a liquidity estimate under stress.  
Ask: *“If this gaps 15% against me overnight, do I still exist?”*

**2) Book / portfolio level**  
Monitor gross exposure, net exposure, beta, sector and factor concentrations continuously.  
Run stress tests and scenarios. Assume correlations rise in crises — calm-market diversification is not a guarantee.

**3) Fund level**  
Hard/soft drawdown limits, leverage caps, liquidity buckets, redemption design matched to asset liquidity, and prime-broker / counterparty limits.

**Process over prediction**  
Pre-committed rules beat real-time judgment under adrenaline. Automatic de-risk triggers, clear authority when the CIO is offline, and an independent risk function with real power are strengths — not bureaucracy.

**What actually kills funds**
- Leverage + sudden margin or financing changes  
- Illiquid positions sized as if liquid  
- Crowded trades exiting together  
- Abandoning rules after a losing streak  
- Ignoring financing, borrow, and gap risk  

Use **Crisis Manager** and the **Decision Training Bank** to rehearse these failures before markets force the lesson.
        """)

    with st.expander("6b. Types of Risk a Hedge Fund Must Manage", expanded=True):
        st.markdown("""
Professionals name risks so they can measure and limit them. Vague “being careful” is not a system.

| Risk type | Meaning | Typical controls |
|-----------|---------|------------------|
| **Market risk** | Loss from price moves (beta, factors, directional bets) | Net/gross limits, beta caps, hedges, stop/invalidation rules |
| **Idiosyncratic / single-name risk** | One position blows up | Max position %, name concentration limits, thesis + exit plan |
| **Liquidity risk** | Cannot exit without large slippage | Days-to-exit under stress, ADV limits, liquidity buckets |
| **Leverage / financing risk** | Margin calls, rate spikes, borrow recall | Leverage caps, free-cash buffer, financing stress tests |
| **Credit / counterparty risk** | PB, broker, OTC counterparty fails or tightens terms | Diversify PBs, collateral monitoring, exposure limits |
| **Operational risk** | Errors, fraud, system failure, bad settlement | Controls, reconciliation, dual authority, disaster recovery |
| **Model risk** | Wrong model, bad assumptions, regime break | Simple fallback rules, stress beyond the model, human override |
| **Crowding risk** | Everyone holds the same trade | Positioning awareness, capacity limits, exit plan for herd exits |
| **Gap / event risk** | Overnight or halt moves past your stop | Smaller size into events, options hedges, avoid binary-all-in bets |
| **Behavioural risk** | FOMO, revenge, denial under P&L stress | Pre-commitment, loss limits, cool-downs, process journals |
| **Redemption / liability risk** | Investors withdraw when assets are illiquid | Gates, notice periods, cash buffer, asset-liability matching |

**Practical rule:** If you cannot name the dominant risk of a position in one sentence, you are not ready to size it.
        """)

    with st.expander("6c. Core Risk Metrics & How to Read Them"):
        st.markdown("""
Metrics are tools, not truth. Use them to constrain behaviour.

**Exposure metrics**
- **Gross exposure** = long % + short % (total risk-on footprint)  
- **Net exposure** = long % − short % (directional bias)  
- **Beta-adjusted exposure** = exposure scaled by sensitivity to the market  

**Volatility & path metrics**
- **Volatility (σ)** — dispersion of returns; higher σ → smaller size for same risk budget  
- **Drawdown** — peak-to-trough equity decline; max drawdown is the worst historical hole  
- **VaR (Value at Risk)** — estimated loss not expected to be exceeded with X% confidence over a horizon  
  - Useful for scale; **dangerous** if treated as a maximum loss (tails are fatter than models)  
- **Expected Shortfall / CVaR** — average loss *beyond* VaR; better for tail awareness  

**Efficiency metrics (after the fact)**
- **Sharpe** = excess return / volatility (does not capture crash risk well)  
- **Sortino** = excess return / downside volatility  
- **Calmar** ≈ return / max drawdown  

**Liquidity metrics**
- **ADV participation** — % of average daily volume your exit would need  
- **Days to liquidate** under normal vs stressed volume assumptions  

**How professionals use metrics**
1. Set **limits** (hard/soft) on gross, net, name, sector, drawdown  
2. **Stress** the book: −10% / −20% market, factor shocks, liquidity freeze  
3. Compare risk **taken** vs risk **budgeted** every day  
4. Never let a pretty Sharpe justify an unbounded left tail  

**Remember:** A strategy can look great on Sharpe and still die on one gap. Path and leverage matter as much as average return.
        """)

    with st.expander("6d. Risk Limits Framework (Building Your Own Rules)"):
        st.markdown("""
A real risk framework is written *before* stress, not during it.

**Example personal / pod limits (illustrative — tune to your mandate)**

| Limit | Example soft limit | Example hard limit |
|-------|--------------------|--------------------|
| Risk per idea | 0.5–1.0% of equity to invalidation | 1.5–2.0% max |
| Single-name gross | 5–8% of equity | 10–12% |
| Net market exposure | ±30–50% | ±70% |
| Gross exposure | 150–250% | 300%+ only with explicit approval |
| Daily loss | −1% to −1.5% → stop new risk | −2% to −3% → mandatory flat/reduce |
| Drawdown from peak | −5% review | −10% to −15% auto de-risk / capital cut |
| Liquidity | Exit ≤ 1–2 days ADV under stress for core book | No “hope” exits on illiquids without side-pocket logic |

**Soft vs hard limits**
- **Soft:** triggers review, reduced size, mandatory journal  
- **Hard:** system or process forces cut — no debate in the moment  

**Position sizing formula (practical)**  
$$
\\text{Size} = \\frac{\\text{Equity} \\times \\text{Risk \\%}}{\\text{Entry} - \\text{Invalidation}}
$$  
If volatility doubles, either widen the risk budget (usually no) or **cut size**.

**Pre-trade checklist (risk lens)**
1. Max loss in $ and % if invalidation hits  
2. Gap scenario 2× normal stop — still survivable?  
3. Portfolio impact: correlated names already large?  
4. Financing / margin if held through stress?  
5. Exit liquidity if volume halves?  

**Post-loss protocol**
1. No increase in risk for N hours/days  
2. Re-mark the thesis from scratch  
3. Reduce size if volatility regime changed  
4. Log the bias that tried to appear (revenge, denial, FOMO)  

Write your limits once. Obey them when P&L hurts. That is the job.
        """)

    with st.expander("6e. Liquidity, Leverage & Tail Risk (Deep Dive)"):
        st.markdown("""
These three interact. Most fund deaths are a combination, not a single factor.

**Liquidity risk**
- Assets are liquid until many holders sell at once  
- Your exit *is* the market impact if the trade is crowded  
- Match **investor redemption terms** to **asset liquidity** or prepare gates/side pockets  
- Always hold a **cash / margin buffer** sized for a bad week, not a normal day  

**Leverage risk**
- Leverage shortens the time you have to be right  
- Financing rates and haircuts can change overnight  
- Forced deleveraging turns a manageable loss into a spiral  
- Rule of thumb: if you need high leverage for the return to look acceptable, the edge is probably too thin  

**Tail risk**
- Markets gap; stops do not always fill at the stop  
- “100-year” events cluster more often than Gaussian models imply  
- Options, smaller size, and diversification of *failure modes* (not just tickers) are the real hedges  
- Ask: *What is the scenario that kills the fund in 48 hours?* Size so that scenario is uncomfortable, not fatal  

**Integrated stress questions (run weekly)**
1. Market −15%, credit spreads wide, volume −50%: remaining free margin?  
2. Top 3 longs gap −20% overnight: equity impact?  
3. PB raises haircuts 20%: what must you sell first?  
4. 20% of capital redeems with 30 days notice: can you pay without fire sale?  

**Crisis hierarchy (again, on purpose)**  
1. Fund / margin the book  
2. Cut irreversible risk  
3. Communicate facts  
4. Only then hunt opportunity  

If you remember nothing else about risk management, remember that order.
        """)

    with st.expander("6f. Risk Management Playbook for This Simulator"):
        st.markdown("""
Translate theory into habits inside **HF Terminal Pro**.

**When placing Spot or CFD trades**
- Use **Position Sizer** with a fixed risk % (start 0.5–1%)  
- Prefer clear invalidation; do not size on hope  
- For CFDs: account for **financing** and higher gap risk from leverage  

**Daily**
- Check free cash vs margin used  
- Note open CFD financing drift  
- If equity is −3% or worse from recent peak, cut new risk until review  

**Weekly**
- Review concentration (top names, sector)  
- One stress: “What if my largest 3 positions gap 10% against me?”  
- Journal one process win and one process miss  

**In Crisis Manager**
- Practice writing *why* before lock-in (survival + size + rule)  
- Treat blow-ups as tuition — read the teaching notes  
- Run unlimited simulations until de-risking under stress feels automatic  

**Tutor prompts for risk study**
- “Explain liquidity risk vs market risk”  
- “How do I size a trade for 1% equity risk?”  
- “What is a margin call and how do I avoid one?”  
- “Difference between VaR and max drawdown”  

Risk skill is a muscle. This app is a gym — use it on purpose.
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
Technical skill is necessary but not sufficient. The enduring edge is **how you think and decide under uncertainty and pressure**.

**Core mental models**

1. **Survival first, returns second** — Dead capital cannot compound. Filter every decision through: “Does this keep us in the game?”
2. **Process > Outcome** — Good decisions can lose money; bad decisions can make money. Judge reasoning, sizing, and risk controls — not the last trade’s P&L.
3. **Pre-commitment beats willpower** — Write rules when calm (max size, stops, de-risk triggers). Obey them when not calm.
4. **Size is the real risk control** — Thesis quality matters; size decides whether being wrong is painful or fatal.
5. **Liquidity is a coward** — It vanishes when needed. Always ask who is on the other side of your exit and at what price.
6. **Correlations go to 1 in a crisis** — Calm-market diversification is not real diversification.
7. **Financing and borrow are P&L** — Carry can destroy a trade that looks good on price alone.
8. **Honesty under pressure** — With yourself first, then with partners and investors. Trust compounds faster than capital and dies faster than any position.

**How a professional thinks (default stance)**
- Start from risk, not from the story of the trade
- Prefer reversible decisions when information is incomplete
- Update beliefs when evidence changes; do not update size only when P&L hurts
- Treat calm markets as the exception; design for stress
- Ask “what is priced in?” before “what do I believe?”
- Separate forecasting (what might happen) from decision policy (what I will do if it happens)
        """)

    with st.expander("10b. Crisis Mentality — How to Think When Markets Break", expanded=True):
        st.markdown("""
Crisis is not “more of the same.” It is a different regime: liquidity drops, correlations spike, financing tightens, and your brain’s threat system starts driving decisions.

**The mentality you need**

1. **Slow the decision rate**  
   Speed is required for *execution of a plan*, not for inventing a new plan under adrenaline. Use pre-written playbooks.

2. **Survival hierarchy (memorise)**  
   - Can we fund / margin the book for the next open / week?  
   - What risk can kill us permanently (gap risk, margin call, single-name hole)?  
   - Cut that first.  
   - Only then optimise.

3. **Accept incomplete information**  
   You will never have the full picture in real time. Decide with ranges and scenarios, not false certainty.

4. **Emotion is data, not a driver**  
   Fear, anger, shame, and FOMO will appear. Notice them, name them, and route the decision back through the checklist. Do not trade to relieve the feeling.

5. **Humility without paralysis**  
   You can be wrong and still act. Reduce size, hedge, or exit — those are actions. Freezing or doubling down to “prove” the thesis are the failure modes.

6. **Protect decision quality**  
   Sleep, food, and short breaks matter. Exhausted managers make permanent capital errors.

**Internal script during a crash**
- “What is the irreversible risk right now?”
- “What does the pre-committed rule say?”
- “Who needs to know, and what is the factual update?”
- “What will I wish I had done when I review this in a week?”

**What not to do in a crisis**
- Average down without a fresh risk budget
- Increase leverage to “recover faster”
- Hide problems from risk / partners / investors
- Abandon process because “this time is different”
- Search for opportunity before survival is secured
        """)

    with st.expander("10c. Step-by-Step Thinking Protocols"):
        st.markdown("""
Use these protocols until they become automatic.

---

**Protocol A — Before any new risk**
1. Write the thesis in one or two sentences  
2. Write the invalidation (price, event, or time)  
3. Compute max loss in $ and % of equity  
4. Check liquidity (days to exit under stress)  
5. Check portfolio impact (beta, sector, factor, correlation to existing book)  
6. Check financing / borrow / carry  
7. Only then: size the position inside the risk budget  

If any step fails, pass on the trade.

---

**Protocol B — When a position is going against you**
1. Is the thesis broken, or only the mark-to-market?  
2. Is the size still appropriate for *current* volatility and fund drawdown?  
3. Are you holding because of analysis — or because of ego / sunk cost?  
4. If size is too large: reduce first, think second  
5. Log the decision and the reason while it is fresh  

---

**Protocol C — First 30–60 minutes of a market shock**
1. Snapshot: cash, margin, gross, net, top concentrations, overnight gaps  
2. Secure financing / margin (communicate with PB if needed)  
3. Reduce systemic beta risk (index hedges / liquid futures) before fine-tuning single names  
4. Address illiquid or halted positions with a contingency plan  
5. Team alignment: who does what, next check-in time  
6. Opportunity search only after steps 1–5 are stable  

---

**Protocol D — End-of-day review (10 minutes)**
1. What did I decide today and why?  
2. Which bias tried to show up?  
3. Did I follow pre-committed rules?  
4. What is the one risk I am carrying overnight that I must respect?  

---

**Protocol E — After a large win or large loss**
1. Mandatory pause before changing risk  
2. Re-run position sizes using the *rules*, not the emotion  
3. Ask: is the edge still the same, or did regime change?  
4. Write one process lesson regardless of P&L sign  
        """)

    with st.expander("10d. Mental Models Library for Managers"):
        st.markdown("""
Carry these models; apply the right one at the right time.

| Model | Use when | Core idea |
|-------|----------|-----------|
| **Expected value** | Every trade | Probability-weighted outcomes; size to EV and ruin constraint |
| **Base rates** | Forecasting | Start from historical frequencies; adjust only with real evidence |
| **Bayesian updating** | New information | Prior → evidence → posterior; don’t ignore base rates |
| **Margin of safety** | Valuation / credit | Demand a buffer for being wrong |
| **Path dependence** | Drawdowns & leverage | Sequence of returns + leverage can kill even positive-EV strategies |
| **Liquidity cycle** | Stress | Assets are liquid until they are not; size for the exit |
| **Reflexivity** | Crowded markets | Prices change the fundamentals and behaviour that drive prices |
| **Optionality** | Uncertainty | Prefer positions with limited downside and open upside when cheap |
| **Kelly / fractional Kelly** | Sizing | Edge and odds drive optimal bet size; never full Kelly in practice |
| **Second-order effects** | Macro / policy | What happens after the first reaction? |
| **Inversion** | Risk | “How do we fail?” then avoid those paths |
| **Red team / devil’s advocate** | Conviction positions | Force the strongest counter-argument before adding risk |

**Training tip:** Pick one model per week and consciously apply it to every decision in the simulator and in the Decision Training Bank.
        """)

    with st.expander("10e. Building a Crisis-Ready Character"):
        st.markdown("""
Skills can be taught quickly. Character under pressure is trained slowly.

**Traits that separate long-term survivors**
- **Discipline** — rules hold when feelings don’t  
- **Intellectual honesty** — ability to say “I was wrong” without collapse  
- **Emotional regulation** — feel fear without being ruled by it  
- **Responsibility** — own outcomes without toxic self-blame or external blame  
- **Patience** — willingness to wait for the right risk/reward  
- **Courage** — willingness to act (cut, hedge, or enter) when the process demands it  
- **Stewardship** — treat LP capital as more sacred than ego  

**Daily / weekly practices that build that character**
- Written pre-commitments reviewed every Monday  
- Decision journal graded on *process*, not P&L  
- One deliberate “do nothing” when FOMO is high  
- One deliberate cut when a rule is hit, even if the story still sounds good  
- After-action review after every material stress event  
- Physical health baseline (sleep, exercise) — decision quality is physiological  

**Identity shift**  
Amateur identity: “I need to be right.”  
Professional identity: “I need to follow a process that keeps capital alive and compounds edge over time.”

When identity is process-based, a losing trade is information. When identity is ego-based, a losing trade is a threat — and threats produce the worst trading behaviour.
        """)

    with st.expander("10f. Full Crisis Playbook — Minute by Minute", expanded=True):
        st.markdown("""
Use this as a mental checklist when something violent starts.

**Minute 0–5 — Situational snapshot**
- What moved (index, factors, your top 10 positions)?
- Cash, free margin, financing lines — green / amber / red?
- Any halted names, broken feeds, or PB messages?
- Write one sentence: “The irreversible risk right now is ___.”

**Minute 5–20 — Survival actions**
- Execute pre-committed de-risk rules (do not invent new policy under adrenaline)
- Hedge systemic beta with the most liquid instruments first
- Free margin / cash if utilisation is rising
- Assign owners: who watches margin, who trades, who communicates

**Minute 20–60 — Stabilise**
- Re-estimate risk under stressed correlations (assume diversification is weaker)
- Address single-name / liquidity holes with explicit plans
- Short factual update to partners / risk / key LPs if needed
- Ban “recovery trades” until the book is inside risk limits

**Hours 1–24 — Regime assessment**
- Is this a liquidity event, a solvency event, a policy shock, or a structural break?
- Which of our edges still work in this regime?
- What must be true for us to *add* risk again? Write the triggers in advance

**Days 2–7 — Process integrity**
- After-action notes while memory is fresh
- Check for revenge, FOMO, or rule-breaking in the tape of decisions
- Adjust limits only through a calm review, not mid-panic

**Golden rule:** Opportunity is the last chapter of a crisis playbook, never the first.
        """)

    with st.expander("10g. How Elite Managers Think Differently"):
        st.markdown("""
Patterns observed across durable multi-strategy and macro managers:

1. **They start from ruin, not from upside**  
   “How does this position kill the fund?” is asked before “How much can we make?”

2. **They separate prediction from policy**  
   Prediction: what might happen. Policy: what we do if it happens. Policy is written in advance.

3. **They love boring risk reports**  
   Concentration, liquidity, financing, and scenario grids are checked religiously even when P&L is quiet.

4. **They cut losers as a professional habit**  
   Not because the thesis is always wrong — because size and uncertainty must stay matched.

5. **They communicate early**  
   Silence in a crisis is interpreted as distress. Facts + actions beat narratives.

6. **They train under load**  
   Simulations, fire drills, and post-mortems are part of the job, not optional culture.

7. **They protect the franchise**  
   One heroic year that risks the firm is not success; multi-decade compounding is.

**Trainable implication for you**  
Every session in this Crisis Simulator is practice for the first 60 minutes of a real shock. Treat it that way: same seriousness, same hierarchy (survival → process → opportunity).
        """)

    with st.expander("10h. Mentality Drills You Can Repeat Weekly"):
        st.markdown("""
1. **Pre-mortem drill** — Assume a major position failed. Write the three most likely reasons. Adjust size or structure today.

2. **Rule obedience drill** — Pick one hard rule (e.g. max 1.5% equity risk, or no adding in a −10% DD). Obey it for a full week with zero exceptions.

3. **Crisis hierarchy drill** — In Hard Mode, narrate out loud (or write) the four steps: fund/margin → cut irreversible risk → communicate → then opportunity.

4. **Bias naming drill** — After each decision, label one bias that almost influenced you (FOMO, loss aversion, overconfidence, narrative fallacy).

5. **Process-only scoring** — Grade three decisions per week *without looking at P&L*. Only thesis clarity, size, and rule adherence.

6. **Unlimited Hard Mode** — Run long simulations; end deliberately; study the auto teaching notes; change one behaviour next run.

Consistency beats intensity. Small weekly drills compound into crisis-ready character.
        """)

    with st.expander("12. Cognitive Biases That Destroy P&L"):
        st.markdown("""
Hedge fund managers are not immune to bias — they build systems to contain it.

| Bias | How it shows up | Counter-measure |
|------|-----------------|-----------------|
| **Loss aversion / disposition effect** | Cut winners early, hold losers hoping to “get back to even” | Pre-defined stops and targets; journal why you exit |
| **Anchoring** | Stuck on entry price or old thesis | Re-underwrite the position as if seeing it for the first time |
| **Confirmation bias** | Only seek data that supports the view | Assign a devil’s advocate; list what would falsify the thesis |
| **Overconfidence** | Size up after a winning streak | Risk budgets fixed in advance; ignore recent P&L when sizing |
| **Recency bias** | Overweight the last month’s regime | Maintain base-rate and multi-year stress scenarios |
| **Sunk cost** | “We’ve already lost 3% — can’t exit now” | Evaluate only forward expected value and risk |
| **FOMO** | Chase moves already extended | Require a fresh thesis and risk slot; no “me too” trades |
| **Revenge trading** | Increase risk after a loss to “make it back” | Mandatory cool-down; daily loss limits |
| **Narrative fallacy** | Beautiful story substitutes for edge | Demand quantified edge, catalysts, and invalidation points |
| **Herding** | Comfort in crowded consensus | Track positioning; ask who is left to buy/sell |

**Training habit:** After every meaningful P&L day, write one sentence: “Which bias almost (or did) influence me today?”
        """)

    with st.expander("13. Decision Framework Under Uncertainty"):
        st.markdown("""
Professionals rarely “know” what happens next. They structure decisions.

**Before entering a trade**
1. What is the explicit thesis (1–3 sentences)?
2. What is the edge — information, analysis, or behavioural?
3. What is the invalidation level or condition?
4. What is the max loss in dollars and % of equity if wrong?
5. How liquid is the exit under stress (days/ADV)?
6. How does this change portfolio beta, sector, and factor exposure?
7. What is the all-in cost of holding (financing, borrow, theta)?

**While in the trade**
- Has new information changed the thesis, or only the price?
- Is position size still appropriate for current volatility?
- Are financing/margin conditions stable?

**Crisis sequence (memorise this order)**
1. Can we fund and margin the book through the stress window?
2. What is the fastest way to cut irreversible risk?
3. What information do we need before further action?
4. Only then: is there opportunity?

**Kelly-inspired intuition (not literal Kelly)**  
Bet more when edge is high and odds are favourable; bet less (or nothing) when edge is unclear. Never bet a size that risks ruin. Most practitioners use fractional Kelly or fixed fractional risk (e.g. 0.5–1.5% of equity per idea).
        """)

    with st.expander("14. Portfolio Construction Philosophy"):
        st.markdown("""
**Risk budgeting, not idea collection**  
Capital and risk are scarce. Every position must earn its slot.

**Gross vs net**  
- Gross exposure ≈ total long % + total short % (activity / leverage)  
- Net exposure ≈ long % − short % (directional bet)  
A book can be market-neutral (low net) but still blow up on high gross if spreads widen.

**Diversification that matters**  
- Across uncorrelated return drivers, not just names  
- Assume correlations rise in crises  
- Concentration: many funds limit single-name risk to 2–5% of NAV

**Factor awareness**  
You may think you are stock-picking while actually being long momentum, short value, or loaded on a sector. Know your factor exposures.

**Capacity**  
Strategies that work at $50M may fail at $500M. Market impact and crowdedness grow with size.

**Playbooks by regime**  
Have different stance for low-vol grind, high-vol crisis, policy shock, and liquidity drought. Regime mis-match is a common silent killer.
        """)

    with st.expander("15. Risk Culture & Limits"):
        st.markdown("""
**Hard limits vs soft guidelines**  
Hard limits (e.g. max drawdown, max leverage, max single name) are non-negotiable. Soft guidelines guide normal behaviour. Culture dies when hard limits become negotiable after a losing streak.

**Independent risk function**  
Someone with authority to reduce risk who does not share the PM’s P&L incentive. On multi-strat platforms this is institutionalised; in smaller funds it must be deliberate.

**Drawdown protocols**  
Example ladder:  
- −3%: review all theses, tighten new risk  
- −5%: mandatory 25–50% risk reduction  
- −8–10%: deep de-risk, possible strategy freeze  

**After-action reviews**  
After stress events: What worked in the process? What failed? What rule do we add or change? Focus on process, not blame.
        """)

    with st.expander("16. Psychology of Drawdowns & Winning Streaks"):
        st.markdown("""
**In drawdown**
- Shrink size before “thinking harder”
- Avoid increasing risk to recover faster (classic path to ruin)
- Separate “thesis still valid” from “size still appropriate”
- Protect decision quality: sleep, reduce noise, fewer new ideas
- Communicate early and factually with stakeholders

**In a winning streak**
- Watch for overconfidence and size creep
- Re-check that returns are coming from the intended edge, not accidental factor bets
- Do not change the process just because it is working — change it when evidence says the edge has shifted

**Emotional regulation tools used by professionals**
- Pre-written if-then rules  
- Position-size calculators that ignore emotion  
- Mandatory pauses after large wins or losses  
- Journals that record *decision quality*, not just P&L  
        """)

    with st.expander("17. Investor Communication & Professionalism"):
        st.markdown("""
Allocators watch *how* you behave under stress as much as your returns.

**Principles**
- Be factual and concise — numbers first, narrative second  
- Explain what you did and why, not only what the market did  
- Never hide risk or liquidity problems  
- Do not predict the bottom or promise recovery  
- Equal treatment of LPs matters for long-term franchise value  

**Monthly letter structure (simple and effective)**  
1. Performance number and attribution  
2. Main drivers (what worked / what hurt)  
3. Risk actions taken  
4. Current posture and what would change it  
5. Operational or liquidity notes if relevant  

In a crisis call: calm tone, clear process, no blame, no over-promising.
        """)

    with st.expander("18. Building Skill — Deliberate Practice"):
        st.markdown("""
Talent is overrated; structured practice is not.

**What to practise**
- Position sizing under different vol regimes  
- Writing clear theses and invalidation criteria  
- Rapid risk reduction drills (what do you sell first and why?)  
- Updating beliefs with new information (Bayes, not stubbornness)  
- Market-making / EV problems (see QNT Drill)  
- Crisis scenarios (see Decision Training Bank & Hard Mode)  

**Feedback loops**
- Keep a decision journal: thesis, size, risks, outcome, process grade  
- Review weekly: where did process break?  
- Review monthly: which edges are real vs noise?  

**Skills that compound**
- Probability and expected value fluency  
- Accounting and capital-structure literacy  
- Macro and policy awareness (even for micro traders)  
- Communication clarity  
- Emotional control under P&L pressure  

**Skills that fake competence**
- Flashy narratives without quantified edge  
- Overfitting backtests  
- Ignoring financing, borrow, and liquidity  
- Blaming “the market” for process failures  
        """)

    with st.expander("19. Career Path & How Managers Actually Operate"):
        st.markdown("""
**Common paths**
- Prop trading / market-making desks → pod shops or own book  
- Sell-side research or banking → long/short or event-driven funds  
- Quant research / PhD → systematic funds  
- Multi-strat analyst → PM pod with capital allocation  

**Day in the life (discretionary PM, simplified)**
- Pre-market: risk snapshot, overnight news, financing/margin checks  
- Morning: adjust hedges, work orders, team huddle  
- Day: research, meetings, manage live risk  
- Close: mark book, review P&L drivers, prepare for next session  
- Weekly: deeper portfolio review, factor exposures, pipeline of ideas  

**What superiors and allocators actually evaluate**
- Consistency of process  
- Risk awareness and drawdown behaviour  
- Honesty and communication  
- Ability to scale or cut without ego  
- Operational reliability (no surprises on liquidity or errors)  

**Capital allocation inside multi-strats**  
Pods earn and lose capital based on performance and risk usage. Survive first; earn the right to size up.
        """)

    with st.expander("20. Checklists You Can Use Immediately"):
        st.markdown("""
**New position checklist**
- [ ] Thesis written in plain language  
- [ ] Invalidation defined  
- [ ] Max loss in $ and % of equity set  
- [ ] Liquidity under stress estimated  
- [ ] Portfolio impact (beta, sector, factor) checked  
- [ ] Financing / borrow cost known  
- [ ] Size fits risk budget  

**Daily risk checklist**
- [ ] Gross / net / margin / cash known  
- [ ] Top concentrations identified  
- [ ] Any limit close to breach?  
- [ ] Overnight event risk?  
- [ ] Financing conditions stable?  

**Drawdown checklist**
- [ ] Automatic size reduction rules triggered?  
- [ ] Theses re-validated or cut  
- [ ] No revenge trades  
- [ ] Stakeholders informed if material  
- [ ] Process notes written while memory is fresh  

**Crisis first-hour checklist**
- [ ] Funding and margin secure  
- [ ] Reduce systemic (beta) risk first  
- [ ] Then address single-name / liquidity holes  
- [ ] Communicate with PB / risk / team  
- [ ] Opportunity search only after survival is secured  
        """)

    with st.expander("21. How to Use This Simulator as a Training Tool"):
        st.markdown("""
Treat the terminal as a flight simulator, not a casino.

1. **Enforce real rules** — max risk per idea, margin buffer, financing awareness  
2. **Journal decisions** — especially the ones that lose money  
3. **Run Crisis Manager Hard Mode** until the survival sequence is automatic  
4. **Work the Decision Training Bank** under time pressure; write full answers before revealing notes  
5. **Use QNT Drill** to build EV, probability, and market-making fluency  
6. **Review weekly** — process score matters more than whether the virtual NAV is up  

The goal is not a high score on one day. The goal is habits that keep capital alive for decades.
        """)

    with st.expander("22. Practical Takeaways (Summary)"):
        st.markdown("""
- Survival first; returns second  
- Process over outcome  
- Pre-commit rules; do not negotiate them mid-crisis  
- Size kills or saves more often than thesis quality alone  
- Liquidity and financing are first-class risks  
- Correlations and crowdedness spike when it hurts most  
- Bias is permanent — systems must contain it  
- Communicate clearly and early  
- Practise deliberately: drills, journals, after-action reviews  

Use every module in this app — trading, financing, Crisis Manager, Decision Bank, QNT Drill — to rehearse the mindset of a professional hedge fund manager.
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

# -------------------- LIVE TUTOR --------------------
with tabs[7]:
    st.subheader("Live Finance Tutor")
    st.caption("Ask a clear finance question. Gets a direct answer first (built-in knowledge + web research), then sources. Remembers this chat.")

    if "tutor_messages" not in st.session_state:
        st.session_state.tutor_messages = load_tutor_messages()

    # Controls
    tc1, tc2, tc3 = st.columns([2, 1, 1])
    with tc1:
        st.markdown("**Modes:** Research · Decision support · Memory-aware follow-ups")
    with tc2:
        if st.button("🔄 Reload history"):
            st.session_state.tutor_messages = load_tutor_messages()
            st.rerun()
    with tc3:
        if st.button("🗑️ Clear tutor memory"):
            clear_tutor_messages()
            st.session_state.tutor_messages = []
            st.success("Tutor chat cleared (portfolio data untouched).")
            st.rerun()

    # Show remembered interests
    mem = load_tutor_memory()
    if mem:
        interests = sorted({v for v in mem.values()})[:10]
        st.info("**Remembered interests:** " + ", ".join(interests))

    # Chat history display
    st.markdown("### Conversation")
    chat_box = st.container()
    with chat_box:
        if not st.session_state.tutor_messages:
            st.markdown("_No messages yet. Try: “What is a margin call?”, “Research NVDA catalysts”, “Should I cut risk after a 10% drawdown?”_")
        else:
            for m in st.session_state.tutor_messages[-30:]:
                if m["role"] == "user":
                    st.markdown(f"**You** · `{m.get('created_at','')[:19]}`")
                    st.markdown(m["content"])
                else:
                    st.markdown(f"**Tutor** · `{m.get('created_at','')[:19]}`")
                    st.markdown(m["content"])
                    if m.get("sources"):
                        with st.expander("Sources used"):
                            for s in m["sources"][:6]:
                                st.markdown(f"- **{s.get('title','Source')}** — {s.get('url','')}")
                st.markdown("---")

    # Input
    with st.form("tutor_form", clear_on_submit=True):
        user_q = st.text_area(
            "Your question",
            height=100,
            placeholder="Ask about finance, markets, risk, or a decision you're considering… You can say “as we discussed earlier…” to reference past chats."
        )
        colx, coly = st.columns([1, 3])
        with colx:
            include_portfolio = st.checkbox("Use my portfolio context", value=True)
        submitted = st.form_submit_button("Ask Tutor", type="primary", use_container_width=True)

    if submitted and user_q and user_q.strip():
        # Persist user message
        save_tutor_message("user", user_q.strip(), [])
        hist = load_tutor_messages()
        with st.spinner("Researching the web and composing an answer…"):
            answer, sources = tutor_build_answer(user_q.strip(), hist, state, use_portfolio=include_portfolio)
        save_tutor_message("assistant", answer, sources)
        st.session_state.tutor_messages = load_tutor_messages()
        st.rerun()

    st.markdown("### Quick prompts")
    qp1, qp2, qp3, qp4 = st.columns(4)
    prompts = [
        ("What is a margin call?", qp1),
        ("Explain CFD long vs short financing", qp2),
        ("How should I size risk at 2% equity?", qp3),
        ("Research latest inflation / rates themes", qp4),
    ]
    # Quick prompts only show as captions (forms can't be nested easily); user can copy
    for text, col in prompts:
        with col:
            st.code(text, language=None)

    st.caption("Tutor uses open-web research (DuckDuckGo / Wikipedia) plus optional live quotes. Educational only — not investment advice. Conversations are stored in hf_terminal.db.")

# -------------------- SETTINGS & EXPORT --------------------
with tabs[8]:
    st.subheader("Settings")
    settings["max_position_pct"] = st.slider("Max Position Size (% of equity)", 5, 50, int(settings["max_position_pct"]*100)) / 100
    settings["default_risk_pct"] = st.slider("Default Risk per Trade (%)", 0.25, 3.0, float(settings["default_risk_pct"]*100), 0.25) / 100
    settings["margin_call_threshold"] = st.slider("Margin Call Free-Cash Threshold", 0.05, 0.40, float(settings.get("margin_call_threshold", 0.15)), 0.05)

    st.markdown("### CFD Financing Rates (Annualized)")
    c1, c2 = st.columns(2)
    with c1:
        settings["cfd_long_rate"] = st.number_input("Long CFD Rate (%)", value=float(settings.get("cfd_long_rate", 0.085)*100), step=0.25) / 100
    with c2:
        settings["cfd_short_rate"] = st.number_input("Short CFD Rate (%)", value=float(settings.get("cfd_short_rate", -0.015)*100), step=0.25) / 100

    if st.button("💾 Save Settings", type="primary"):
        state["settings"] = settings
        save_state(state)
        st.success("Settings saved")

    st.markdown("---")
    st.subheader("Export Data")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if state["trade_history"]:
            st.download_button("📥 Trade Journal", pd.DataFrame(state["trade_history"]).to_csv(index=False),
                               "trade_journal.csv", "text/csv", use_container_width=True)
    with col_b:
        if state.get("financing_history"):
            st.download_button("📥 Financing Log", pd.DataFrame(state["financing_history"]).to_csv(index=False),
                               "financing_history.csv", "text/csv", use_container_width=True)
    with col_c:
        summary = {
            "Starting Capital": STARTING_CAPITAL,
            "Current Equity": current_equity,
            "Total Return %": round(pnl_pct, 2),
            "Realized P&L": state.get("realized_pnl", 0),
            "Financing Paid": state.get("financing_paid", 0),
            "Open Positions": len(state["positions"]),
            "Total Trades": len(state["trade_history"])
        }
        st.download_button("📥 Performance Summary", pd.DataFrame([summary]).to_csv(index=False),
                           "performance_summary.csv", "text/csv", use_container_width=True)

st.markdown("---")
st.caption("Educational multi-asset hedge fund simulator • Spot + CFD • Asymmetric financing • Margin protection • Crisis Manager Hard Mode • Not financial advice")
