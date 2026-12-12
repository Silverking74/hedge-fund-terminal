import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from datetime import datetime, date
import json
import os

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
# THEME
# ============================================================
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

def apply_theme():
    if st.session_state.theme == "dark":
        st.markdown("""
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #1b0f2e 0%, #09070e 45%, #050408 100%);
            color: #f3efff;
        }
        h1, h2, h3 {
            color: #e9d5ff !important;
            letter-spacing: -0.01em;
        }
        .stMetric {
            background: linear-gradient(145deg, #130d21 0%, #0c0914 100%);
            padding: 14px;
            border-radius: 12px;
            border: 1px solid #581c87;
            box-shadow: 0 4px 18px rgba(126, 34, 206, 0.16);
        }
        div[data-testid="stMetricValue"] {
            color: #f5d0fe !important;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d0917 0%, #07050c 100%);
            border-right: 1px solid #3b0764;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #130d21;
            border: 1px solid #3b0764;
            border-radius: 8px;
            color: #d8b4fe;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, #6b21a8 0%, #4c1d95 100%) !important;
            border-color: #eab308 !important;
            color: #ffffff !important;
        }
        div[data-testid="stExpander"] {
            background-color: #110b1d;
            border: 1px solid #4c1d95;
            border-radius: 10px;
        }
        button[kind="primary"] {
            background: linear-gradient(90deg, #7e22ce 0%, #581c87 100%) !important;
            border: 1px solid #eab308 !important;
            color: #ffffff !important;
        }
        button[kind="primary"]:hover {
            box-shadow: 0 0 14px rgba(168, 85, 247, 0.55);
        }
        </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <style>
        .stApp { background-color: #faf7ff; color: #1e1035; }
        .stMetric { background-color: #ffffff; padding: 14px; border-radius: 12px; border: 1px solid #d8b4fe; }
        section[data-testid="stSidebar"] { background-color: #f3e8ff; }
        </style>
        """, unsafe_allow_html=True)

apply_theme()

# ============================================================
# STATE MANAGEMENT
# ============================================================
STARTING_CAPITAL = 1_000_000.0
DATA_FILE = "hf_terminal_final.json"

def default_state():
    return {
        "cash": STARTING_CAPITAL,
        "positions": {},
        "trade_history": [],
        "equity_curve": [{"date": datetime.now().isoformat(), "equity": STARTING_CAPITAL}],
        "realized_pnl": 0.0,
        "financing_paid": 0.0,
        "financing_history": [],
        "settings": {
            "max_position_pct": 0.30,
            "default_risk_pct": 0.01,
            "commission_pct": 0.0005,
            "cfd_long_rate": 0.085,      # 8.5% annual - you pay
            "cfd_short_rate": -0.015,    # -1.5% annual - you receive credit
            "margin_call_threshold": 0.15
        }
    }

def load_state():
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE) as f:
                data = json.load(f)
                base = default_state()
                base.update(data)
                return base
        except Exception:
            pass
    return default_state()

def save_state(state):
    with open(DATA_FILE, "w") as f:
        json.dump(state, f, indent=2)

if "state" not in st.session_state:
    st.session_state.state = load_state()

state = st.session_state.state
settings = state["settings"]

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
    return True, "Order executed successfully"

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🏦 HF Terminal Pro")
st.sidebar.caption("Spot + CFD • Financing • Crisis Manager")

if st.sidebar.button("☀️ / 🌙 Theme", use_container_width=True):
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
    st.rerun()

current_equity = portfolio_value(state)
pnl = current_equity - STARTING_CAPITAL
pnl_pct = pnl / STARTING_CAPITAL * 100

st.sidebar.metric("Total Equity", f"${current_equity:,.0f}", f"{pnl:+,.0f} ({pnl_pct:+.2f}%)")
st.sidebar.metric("Available Cash", f"${state['cash']:,.0f}")
st.sidebar.metric("Financing Paid", f"${state.get('financing_paid', 0):,.2f}")
st.sidebar.metric("Margin Used", f"${total_margin_used(state):,.0f}")

if financing_today != 0:
    st.sidebar.metric("Today's Financing", f"${financing_today:+,.2f}")

if st.session_state.get("margin_call_triggered"):
    st.sidebar.error("⚠️ MARGIN CALL – Positions reduced")

st.sidebar.markdown("---")
st.sidebar.subheader("⚡ Place Order")

trade_symbol = st.sidebar.text_input("Symbol", "AAPL").upper()
trade_side = st.sidebar.radio("Side", ["BUY", "SELL"], horizontal=True)
trade_qty = st.sidebar.number_input("Quantity", min_value=0.0001, value=10.0, format="%.4f")
pos_type = st.sidebar.selectbox("Position Type", ["SPOT (Cash / Physical)", "CFD (Leveraged)"])
leverage = 1.0
if "CFD" in pos_type:
    leverage = st.sidebar.slider("Leverage", 1.0, 20.0, 5.0, 0.5)
    st.sidebar.caption(f"Long rate: {settings['cfd_long_rate']*100:.1f}% | Short rate: {settings['cfd_short_rate']*100:.1f}%")

if st.sidebar.button("Submit Order", type="primary", use_container_width=True):
    q = get_quote(trade_symbol)
    if not q:
        st.sidebar.error("Could not fetch price")
    else:
        ptype = "CFD" if "CFD" in pos_type else "SPOT"
        success, msg = execute_order(state, trade_symbol, trade_side, trade_qty, q["price"], ptype, leverage)
        if success:
            save_state(state)
            st.sidebar.success(msg)
            st.rerun()
        else:
            st.sidebar.error(msg)

st.sidebar.markdown("---")
if st.sidebar.button("Reset Portfolio", type="secondary"):
    st.session_state.state = default_state()
    save_state(st.session_state.state)
    st.rerun()

# ============================================================
# MAIN TABS
# ============================================================
st.title("🏦 Hedge Fund Terminal Pro")
st.caption("Spot + CFD • Asymmetric Financing • Margin Protection • Crisis Manager Hard Mode")

tabs = st.tabs([
    "📊 Dashboard",
    "💼 Positions",
    "📜 Financing History",
    "📈 Performance",
    "🧮 Position Sizer",
    "🎮 Crisis Manager",
    "📚 Lessons",
    "🧠 Quant & Risk Lab",
    "⚙️ Settings & Export"
])

# -------------------- DASHBOARD --------------------
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Equity", f"${current_equity:,.0f}")
    c2.metric("Cash", f"${state['cash']:,.0f}")
    c3.metric("Financing Paid", f"${state.get('financing_paid',0):,.2f}")
    c4.metric("Margin Used", f"${total_margin_used(state):,.0f}")

    if financing_today != 0:
        st.info(f"Overnight financing applied: **${financing_today:+,.2f}**")
    if st.session_state.get("margin_call_triggered"):
        st.error("Margin call triggered — some CFD positions were automatically reduced.")

    if len(state["equity_curve"]) > 2:
        eq_df = pd.DataFrame(state["equity_curve"])
        eq_df["date"] = pd.to_datetime(eq_df["date"])
        eq_df = eq_df.sort_values("date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=eq_df["date"], y=eq_df["equity"], mode="lines", name="Equity",
            line=dict(color="#a855f7", width=2.8),
            fill="tozeroy", fillcolor="rgba(168,85,247,0.16)"
        ))
        fig.add_hline(y=STARTING_CAPITAL, line_dash="dot", line_color="gray",
                      annotation_text="Starting Capital", annotation_position="bottom right")
        fig.update_layout(title="Fund Equity Curve", height=420,
                          template="plotly_dark" if st.session_state.theme == "dark" else "plotly_white",
                          margin=dict(l=20, r=20, t=50, b=20), hovermode="x unified")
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
            fig_pie = px.pie(alloc_df, values="Value", names="Symbol", title="Current Allocation",
                             hole=0.4, color_discrete_sequence=px.colors.qualitative.Set2)
            fig_pie.update_layout(template="plotly_dark" if st.session_state.theme == "dark" else "plotly_white",
                                  height=380, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_pie, use_container_width=True)

# -------------------- POSITIONS --------------------
with tabs[1]:
    st.subheader("Open Positions – Spot & CFD Books")
    if not state["positions"]:
        st.info("No open positions. Place trades from the sidebar.")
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

    mode = st.radio("Choose Training Mode", ["Hard Mode (Live Simulation)", "Decision Training Bank (Scenarios + Written Answers)"], horizontal=True)

    if "game" not in st.session_state:
        st.session_state.game = {
            "active": False, "round": 0, "capital": 1_000_000.0,
            "history": [], "max_rounds": 15, "peak": 1_000_000.0,
            "stress": 0, "consecutive_losses": 0, "process_score": 0,
            "campaign": "15-Round Full Multi-Asset Gauntlet"
        }
    game = st.session_state.game

    # ========== DECISION TRAINING BANK ==========
    if mode == "Decision Training Bank (Scenarios + Written Answers)":
        st.subheader("Crisis Mindset & Decision Training Bank (35 Institutional Scenarios)")
        st.markdown("""
These scenarios are deliberately incomplete — real crises never arrive with full information.  
Filter by category or jump to a random drill. Write your answer first, then reveal the professional teaching notes.
        """)

        TRAINING = [
            # Category A – Black Swan & Tail Gaps
            {"id": "A1", "cat": "Black Swan", "keywords": ["measure", "net", "gross", "beta", "reduce", "hedge", "futures", "etf", "order", "liquidity", "pre-committed"],
             "q": "Markets gap down 8% at the open on a geopolitical shock. Your equity long/short book is +35% net. What are your first three actions in the first 30 minutes, and why that order?",
             "ans": "1. Immediately measure current net, gross, beta and liquidity.\n2. Reduce net exposure toward target (or neutral) via index futures / liquid ETFs — fastest way to cut systemic risk.\n3. Only then review single-name stops.\n\nOrder matters: systemic beta risk kills faster than single-name risk in a gap. Pre-committed playbook beats improvisation."},
            {"id": "A3", "cat": "Black Swan", "keywords": ["cut", "scale", "vol", "risk", "stationarity", "budget", "leverage"],
             "q": "The S&P falls 12% in two sessions. Your quant equity book has a historically stable Sharpe of 1.4. Realised vol has tripled. Do you cut risk, hold, or add? Justify with numbers.",
             "ans": "Cut risk. A historically stable Sharpe assumes stationarity. When realised vol triples, position sizes calibrated to old vol now embed triple the risk. Scale positions so risk contribution returns to budget. Adding into a regime shift without evidence the edge still exists is usually leverage in disguise."},
            {"id": "A6", "cat": "Black Swan", "keywords": ["correlation", "diversification", "stressed", "gross", "hedge", "regime"],
             "q": "Correlations across every risk asset go to 0.95. Your 'diversified' multi-strategy book loses 6% in a day. What does this tell you about your risk model, and what do you change tonight?",
             "ans": "Your diversification was conditional on a correlation regime that has disappeared. Tonight: re-estimate risk with stressed correlations (or a simple 'all assets move together' scenario), cut gross exposure until the new risk numbers fit the budget, and review whether any 'hedges' are actually the same bet."},
            {"id": "A7", "cat": "Black Swan", "keywords": ["pre-committed", "rules", "max", "gross", "net", "authority", "deputy", "automatic"],
             "q": "A black-swan event hits while you are on a plane with no reliable connection for 6 hours. What pre-committed rules should already be running so the fund survives without you?",
             "ans": "Pre-committed rules must already exist: max gross/net, max single-name, automatic reduction triggers, authority matrix for the risk officer or deputy CIO, and a short list of liquid hedges that can be executed without debate. If those rules are not written and tested, the fund is dependent on one person's presence."},
            {"id": "A8", "cat": "Black Swan", "keywords": ["gamma", "delta", "hedge", "margin", "buy back", "priority"],
             "q": "You wake up to a 9% overnight drop in a market where you have significant gamma short. Describe the sequence of risk-reducing actions and the order of priority.",
             "ans": "Priority: reduce gamma and delta risk before the next move. Buy back short options or hedge delta aggressively while liquidity still exists. Margin will rise; cash and financing must be secured early. Short-gamma books die from gaps, not from slow trends."},
            {"id": "A9", "cat": "Black Swan", "keywords": ["circuit", "halt", "proxy", "futures", "cross-hedge", "basis"],
             "q": "Cash equity markets hit a Level-2 circuit breaker and halt for 15 minutes while index futures continue sliding. Your book is long single-name equities. How do you manage the reopen risk?",
             "ans": "Assess basis risk between halted cash names and live index futures. Do not panic-sell at market-on-open orders into an illiquid auction. Use liquid futures or correlated ETFs selectively only if net beta exceeds survival limits, and stagger limit orders for the reopen."},

            # Category B – Liquidity & Counterparty
            {"id": "B11", "cat": "Liquidity", "keywords": ["cash", "collateral", "reduce", "gross", "communicate", "alternative", "financing"],
             "q": "Prime-broker margin terms tighten 30% with 24 hours' notice. Your gross exposure is already near the old limit. What is the ordered plan?",
             "ans": "Immediate inventory of free cash and unencumbered collateral. Reduce gross to fit the new limits before the deadline. Communicate early with the PB. Parallel workstream: explore alternative financing so you are not hostage to one counterparty."},
            {"id": "B14", "cat": "Liquidity", "keywords": ["liquidity ladder", "raise cash", "early", "communicate", "protect", "fire-sale"],
             "q": "Your fund's cash buffer is 4% of NAV. A large investor signals a possible 12% redemption in 20 days. Markets are illiquid. Plan the next 20 days.",
             "ans": "Build a daily liquidity ladder. Identify positions that can be exited with acceptable impact. Raise cash early rather than hoping markets improve. Communicate with the investor about timeline and process. Protect remaining LPs from fire-sale prices."},
            {"id": "B16", "cat": "Liquidity", "keywords": ["multi-day", "participation", "impact", "limit", "time"],
             "q": "A position that is 2% of NAV represents 40% of the average daily volume. You need to exit. Design the execution plan under stressed liquidity.",
             "ans": "Multi-day, low-participation execution with strict limits. Accept that exit will take time and will have cost. Do not try to 'get it done today' unless survival requires it."},
            {"id": "B18", "cat": "Liquidity", "keywords": ["prime broker", "haircut", "rehypothecation", "sweep", "counterparty", "treasury"],
             "q": "Rumors swirl that one of your two prime brokers is facing severe liquidity stress and counterparties are pulling credit lines. Your excess cash and unencumbered Treasuries sit there. Action plan in the next 2 hours.",
             "ans": "1. Immediately instruct sweeps/wires of all unencumbered free cash and excess collateral to your custodian or secondary PB.\n2. Novate or close derivative/CFD positions held at the stressed PB.\n3. Verify settlement queues so trades do not fail mid-transfer. Counterparty survival precedes P&L optimization."},
            {"id": "B20", "cat": "Liquidity", "keywords": ["borrow", "recall", "squeeze", "cover", "partial", "cost"],
             "q": "Your prime broker issues an immediate stock-borrow recall on 60% of a crowded short position that is already rallying 14% intraday. How do you execute the buy-in?",
             "ans": "Confirm the exact recall deadline and check secondary PBs for alternative locate immediately. If no locate exists, begin disciplined VWAP/participation-capped covering right away—waiting until forced buy-in near the close guarantees maximum squeeze slippage."},

            # Category C – Leverage & Margin
            {"id": "C21", "cat": "Leverage", "keywords": ["confirm", "liquidity", "reduce", "communicate", "early", "margin"],
             "q": "You receive a margin call that requires $18m in cash or securities by close of business. You have $11m free cash. Sequence of actions.",
             "ans": "1. Confirm exact requirement and deadline with the broker.\n2. Identify fastest sources of liquidity (unencumbered collateral, liquid longs that can be sold).\n3. Reduce risk in parallel to lower future margin.\n4. Communicate early — silence is read as distress.\nNever wait until the last hour."},
            {"id": "C24", "cat": "Leverage", "keywords": ["respect", "stop", "pre-committed", "emotion", "re-enter"],
             "q": "You are approaching a hard stop-loss on a leveraged macro position. The thesis still looks intact but price action is violent. Do you respect the stop? Why?",
             "ans": "Yes — respect the stop. Pre-committed risk limits exist precisely for moments when emotion and narrative are strongest. The thesis can be re-entered later at lower size if the opportunity remains. Violating a hard stop once makes every future stop negotiable."},
            {"id": "C25", "cat": "Leverage", "keywords": ["automatic", "rule", "discipline", "opportunity", "limit"],
             "q": "After a 9% fund drawdown, an internal rule requires automatic 25% risk reduction. A PM argues the opportunity set has never been better. How do you rule?",
             "ans": "Enforce the rule. Automatic risk-reduction rules exist to protect the franchise when emotions and narratives are strongest. The opportunity can be re-assessed after the mandatory de-risk. Selective suspension of rules destroys their value."},
            {"id": "C28", "cat": "Leverage", "keywords": ["carry", "financing", "roll", "spread", "asymmetric", "bleed"],
             "q": "You hold a 6x leveraged long CFD book in a sideways market while overnight financing spikes from 6% to 11.5% annualized. How do you recalculate thesis viability?",
             "ans": "At 6x leverage and 11.5% financing, carry drag is ~69% on posted margin per year (~0.19% of margin daily). Unless expected alpha exceeds carry + volatility drag over your realistic holding window, cut leverage or switch to defined-risk options."},

            # Category D – Psychology & Discipline
            {"id": "D31", "cat": "Psychology", "keywords": ["size", "risk", "thesis", "opportunity", "opportunity cost", "separate"],
             "q": "You have been wrong on a major macro view for six weeks. P&L is −4.5% on that theme. The data still support your original thesis. How do you decide whether to hold, cut or reverse?",
             "ans": "Separate the research question from the risk question. Ask: (1) Is the position size still appropriate for current volatility and fund-level drawdown? (2) Has the thesis been invalidated by new information or only by price? (3) What is the opportunity cost of capital locked in this idea? Size is usually the first thing to cut; the binary hold/cut decision comes after risk is under control."},
            {"id": "D34", "cat": "Psychology", "keywords": ["make back", "over-trade", "process", "rule", "revenge"],
             "q": "After a sharp recovery day you feel the urge to 'make back' the remaining drawdown quickly. What process stops you from over-trading?",
             "ans": "Pre-committed daily/weekly risk budgets and a rule that recovery periods still obey normal position-sizing. The urge to 'get back to even' is one of the most expensive psychological patterns. Process > P&L in the moment."},
            {"id": "D37", "cat": "Psychology", "keywords": ["stop", "rationalis", "fresh", "rule", "override"],
             "q": "A position hits your pre-defined stop. You immediately invent a new reason why 'this time is different'. How do you catch and override that impulse?",
             "ans": "Recognise the rationalisation pattern. Pre-commit to a rule: once a stop is hit, the position is closed or reduced first; any new thesis must be written up as a fresh trade with fresh risk allocation. The urge to 'explain away' a stop is one of the most expensive psychological patterns in markets."},
            {"id": "D39", "cat": "Psychology", "keywords": ["winner", "complacency", "size", "peak", "trim", "budget"],
             "q": "You are up +19% on the year after three consecutive winning months and feel invincible. Your junior PM proposes doubling position limits to press the hot hand. How do you respond?",
             "ans": "Reject doubling limits. Peak equity after a winning streak is when overconfidence and crowded positioning peak. Keep risk units constant (or lock in partial gains) so one regime reversal cannot erase three months of compounding."},

            # Category E – Investor Communication
            {"id": "E41", "cat": "Investor Communication", "keywords": ["factual", "calm", "actions", "liquidity", "honest", "process"],
             "q": "The fund is down 8% month-to-date in a violent market. An important allocator calls asking for an update. What do you say and what do you not say?",
             "ans": "Be factual, concise and calm. State current estimate of performance, the main drivers, what risk actions you have already taken, and the current liquidity/margin picture. Do not predict the bottom, do not over-promise recovery, and do not blame external factors excessively. Honesty + process builds long-term trust."},
            {"id": "E44", "cat": "Investor Communication", "keywords": ["honest", "drivers", "actions", "outlook", "process"],
             "q": "Your monthly letter is due in four days. Performance is poor and several positions look worse. Structure of an honest, professional letter.",
             "ans": "Open with the number. Explain the main drivers without excuses. Detail the risk actions already taken. Give a sober outlook and what would change the view. Close with process and discipline. Never hide the ball; allocators respect clarity under pressure."},
            {"id": "E47", "cat": "Investor Communication", "keywords": ["gate", "fair", "equal", "liquidity", "communicate", "governance"],
             "q": "Redemption requests reach 28% of NAV while 35% of your book is in illiquid credit. How do you decide between activating a fund-level gate vs. selling liquid assets first?",
             "ans": "Never sell only liquid assets to pay early redeemers—that leaves remaining LPs stuck with an illiquid, toxic stub. Enforce pre-agreed gating or pro-rata side-pockets transparently so all LPs are treated equitably."},

            # Category F – Macro, Commodities & FX Dislocations
            {"id": "F51", "cat": "Macro & Commodities", "keywords": ["silver", "gold", "margin", "exchange", "volatility", "reduce", "spread"],
             "q": "Silver (XAGUSD) surges 14% in 48 hours and futures exchanges hike initial margin requirements by 35% after the close. You are running a leveraged precious-metals relative-value book. Immediate actions?",
             "ans": "1. Calculate the exact cash needed for the exchange margin hike before tomorrow's settlement.\n2. Trim leveraged XAGUSD/XAUUSD notional immediately—exchange margin hikes during parabolic spikes historically trigger forced liquidations and violent mean reversion.\n3. Verify cross-margin offsets between gold and silver."},
            {"id": "F53", "cat": "Macro & Commodities", "keywords": ["intervention", "central bank", "slippage", "gap", "stop", "usd"],
             "q": "A major central bank intervenes unannounced in FX markets, moving your currency pair 380 pips in 90 seconds and blowing right past your resting stop order. What is your protocol?",
             "ans": "Do not freeze watching the unexecuted stop. Assess actual filled exposure immediately, check spread width before hitting market orders, hedge via liquid futures/options if spot spreads are 10x normal, and scale down to survive the second intervention wave."},
            {"id": "F55", "cat": "Macro & Commodities", "keywords": ["yield", "curve", "duration", "basis", "deleverage", "repo"],
             "q": "10-year Treasury yields jump 32 bps in a single session on a hot inflation print, causing a popular Treasury cash-futures basis trade to blow out. You run 12x leverage on the basis. What happens and what do you do?",
             "ans": "Even though cash and futures converge at maturity, variation margin on futures is due daily in cash while repo haircuts widen. Cut gross notional immediately to preserve variation-margin liquidity rather than holding to maturity and getting liquidated mid-week."},
            {"id": "F58", "cat": "Macro & Commodities", "keywords": ["oil", "supply", "stagflation", "equities", "hedge", "correlation"],
             "q": "A Strait shipping blockade sends crude oil up 18% overnight while equities drop 5% and bond yields rise simultaneously (bonds fail to hedge stocks). How do you re-hedge a 60/40-style macro book?",
             "ans": "Recognize the inflation/stagflation shock regime: bonds and equities are positively correlated. Cut duration exposure, reduce equity beta, and add energy/commodity or USD call spreads to protect against supply-driven inflation."},

            # Category G – Capital Allocation & Deployment
            {"id": "G61", "cat": "Capital Allocation", "keywords": ["size", "liquidity", "probability", "margin of safety"],
             "q": "Forced selling has pushed a high-quality credit you know well to a price that implies a 35% probability of default. Your fundamental view is 8%. Sizing framework under residual liquidity risk.",
             "ans": "Size for the residual liquidity and gap risk, not just the expected value. Use a smaller position than the pure fundamental edge would suggest, leave dry powder for further weakness, and define an explicit exit if liquidity deteriorates further."},
            {"id": "G63", "cat": "Capital Allocation", "keywords": ["staged", "rules", "dry powder", "trigger", "reserve"],
             "q": "You have dry powder. Markets are dislocated but you cannot tell whether this is the bottom or the middle of a larger cascade. Decision rules for staged deployment.",
             "ans": "Use staged, rules-based deployment: e.g. 30% of dry powder now, 30% on a further X% decline or after stabilisation signals, remainder reserved. Never deploy 100% of cash at the first moment of dislocation. Explicitly write the triggers in advance so fear or FOMO does not dictate the pace."},
            {"id": "G66", "cat": "Capital Allocation", "keywords": ["pod", "drawdown", "cut", "reallocate", "risk budget", "platform"],
             "q": "In a 6-pod multi-strategy book, Pod A is down 7% (nearing its 8% hard stop) while Pod B is flat with high liquidity and strong signal opportunity. How do you allocate risk capital today?",
             "ans": "Cut Pod A's risk limit automatically per platform rules—never give a distressed pod extra capital to 'win it back'. Hold excess capital in reserve until volatility stabilizes before reallocating incremental budget to Pod B."},

            # Category H – Quant, Execution & Model Failure
            {"id": "H71", "cat": "Quant & Execution", "keywords": ["alpha", "decay", "crowding", "slippage", "halt", "audit"],
             "q": "Your intraday mean-reversion algorithm suddenly suffers 4 consecutive losing days with 3x higher slippage than backtested, though no macro headline occurred. Diagnose and act.",
             "ans": "Suspect either a structural liquidity provider withdrawal, a rival predatory algo exploiting your order signature, or a silent data/feed latency drift. Throttle position size to 20% (or pause live execution), audit tick timestamps and fill slippage, and randomize execution intervals."},
            {"id": "H74", "cat": "Quant & Execution", "keywords": ["fat finger", "kill switch", "reconcile", "flatten", "limit"],
             "q": "A bug in your execution script sends 10x intended lot size in EURUSD during the Asian-London crossover. What is the exact 60-second response?",
             "ans": "1. Trigger the master kill-switch to halt all automated order routing.\n2. Flatten the excess 9x unintended exposure immediately at market—never 'wait for a bounce' on an operational error.\n3. Reconcile net position across broker and internal ledger before investigating code."},
            {"id": "H77", "cat": "Quant & Execution", "keywords": ["regime", "overfit", "out-of-sample", "drawdown", "decommission"],
             "q": "A momentum factor model that performed brilliantly for 3 years loses 11% in 3 weeks as market leadership violently rotates. How do you distinguish normal factor drawdown from permanent alpha decay?",
             "ans": "Compare current factor drawdown and cross-sectional dispersion against historical out-of-sample stress distributions. Scale risk down via volatility targeting while running shadow-book diagnostics; only decommission if structural market mechanics (e.g., fee changes, regulation) permanently broke the edge."},

            # Category J – Integrated & Post-Crisis
            {"id": "J96", "cat": "Integrated Crisis", "keywords": ["structure", "debate", "evidence", "process", "decide"],
             "q": "After a severe drawdown the investment committee is split between 'de-risk completely and rebuild later' and 'this is the opportunity we have trained for'. How do you structure the debate and decide?",
             "ans": "Force both sides to quantify: remaining risk budget, liquidity, correlation assumptions, and what would falsify each view. Decide with a pre-agreed framework (e.g. risk budget first, then opportunity). Document the decision and the review triggers. Process legitimacy matters as much as the call itself."},
            {"id": "J98", "cat": "Integrated Crisis", "keywords": ["survivor", "audit", "hedge", "cost", "tail", "review"],
             "q": "You survived a major crash with only a −3.2% drawdown while peers lost −25%. Your team wants to celebrate and drop expensive tail hedges to boost returns. What do you do?",
             "ans": "Conduct a rigorous post-mortem: separate genuine risk skill from lucky positioning. Monetize appreciated tail hedges systematically, but keep a permanent baseline tail-risk budget—dropping hedges right after a crisis leaves you naked for the aftershocks."},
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

        cats = ["All Categories"] + sorted(list(set(t["cat"] for t in TRAINING)))
        sel_cat = st.selectbox("Filter Scenarios by Category", cats, key="train_cat_filter")
        filtered_training = TRAINING if sel_cat == "All Categories" else [t for t in TRAINING if t["cat"] == sel_cat]

        if st.session_state.training_idx >= len(filtered_training):
            st.session_state.training_idx = 0

        idx = st.session_state.training_idx
        item = filtered_training[idx]

        top_bar1, top_bar2 = st.columns([3, 1])
        with top_bar1:
            st.markdown(f"**Category:** {item['cat']}  |  **Scenario {idx+1} of {len(filtered_training)}** (ID: `{item['id']}`)")
        with top_bar2:
            if st.button("🎲 Random Scenario", use_container_width=True):
                st.session_state.training_idx = int(np.random.randint(0, len(filtered_training)))
                st.session_state.show_answer = False
                st.rerun()

        st.info(item["q"])

        user_ans = st.text_area("Write your decision / answer here (process, order of actions, numbers where possible):",
                                height=180, key=f"ans_{item['id']}")

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Submit & Show Teaching Notes", type="primary", use_container_width=True):
                st.session_state.training_answers[item["id"]] = user_ans
                st.session_state.show_answer = True
                st.rerun()
        with col2:
            if st.button("← Previous", use_container_width=True) and idx > 0:
                st.session_state.training_idx -= 1
                st.session_state.show_answer = False
                st.rerun()
        with col3:
            if st.button("Next →", use_container_width=True) and idx < len(filtered_training) - 1:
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

        st.progress((idx + 1) / len(filtered_training))
        st.caption(f"Total Completed Scenarios Across Bank: {len(st.session_state.training_answers)} / {len(TRAINING)}")

    # ========== HARD MODE (EXPANDED MULTI-CAMPAIGN SIMULATION) ==========
    else:
        st.subheader("Hard Mode – Live Multi-Asset Crisis Simulation")
        st.caption("Survive escalating market dislocations across equities, precious metals, FX, sovereign debt, and prime-broker shocks.")

        SCENARIOS = [
            {"name": "Quiet Before the Storm", "desc": "Realized volatility hits multi-year lows. Prime brokers offer cheap leverage; everyone is short VIX.", "base_move": 0.015, "vol": 0.06, "pressure": 10,
             "lesson": "Low volatility is often the most dangerous time. Complacency breeds oversized leverage."},
            {"name": "Sudden Liquidity Evaporation", "desc": "Bid-ask spreads explode 8x across cash and CFD books. Exiting now incurs heavy slippage.", "base_move": -0.06, "vol": 0.20, "pressure": 35,
             "lesson": "Always size for the exit, not the entry. Liquidity is a coward."},
            {"name": "Coordinated Risk-Off Sell-Off", "desc": "Equities, crypto, and high-beta FX fall in lockstep. Cross-asset correlations spike to 0.96.", "base_move": -0.11, "vol": 0.22, "pressure": 45,
             "lesson": "Diversification fails exactly when you need it most."},
            {"name": "FOMO Parabolic Melt-Up", "desc": "Short squeeze + retail frenzy sends prices parabolic. Allocators ask why you aren't 100% long.", "base_move": 0.13, "vol": 0.18, "pressure": 40,
             "lesson": "The strongest urge to increase risk comes at the worst possible time."},
            {"name": "Hawkish Central Bank Shock", "desc": "Surprise 75 bps hike + QT acceleration. Real yields surge; growth and metals gap down.", "base_move": -0.09, "vol": 0.19, "pressure": 50,
             "lesson": "Macro policy shocks hit fastest. Position sizing is your only real defense."},
            {"name": "Overnight Financing & Repo Spike", "desc": "Funding markets seize. Overnight long carry triples while leveraged longs bleed daily.", "base_move": -0.03, "vol": 0.14, "pressure": 35,
             "lesson": "Financing is a silent killer in sideways or stressed markets."},
            {"name": "Silver & Commodity Margin Hike", "desc": "Precious metals swing 15% intraday; exchanges hike initial margin 35% overnight, triggering forced liquidations.", "base_move": -0.14, "vol": 0.27, "pressure": 65,
             "lesson": "Exchange margin hikes turn profitable trades into forced liquidations if cash buffers are thin."},
            {"name": "Unannounced FX Intervention", "desc": "Central bank intervenes in USD pairs by 400 pips in 2 minutes, jumping resting stop orders.", "base_move": -0.08, "vol": 0.24, "pressure": 60,
             "lesson": "Gap risk renders tight stop-losses illusory on over-leveraged FX/CFD positions."},
            {"name": "Prime Broker Haircut Tightening", "desc": "Your main PB cuts leverage limits by 30% with 4 hours' notice during heightened market stress.", "base_move": -0.07, "vol": 0.21, "pressure": 68,
             "lesson": "Counterparty terms tighten when you are weakest—maintain unencumbered cash reserves."},
            {"name": "Cascade Deleveraging Loop", "desc": "Multi-strat pods hit drawdown stops simultaneously, dumping crowded longs into a vacuum.", "base_move": -0.16, "vol": 0.28, "pressure": 75,
             "lesson": "When crowded funds are forced to sell, their leverage becomes your mark-to-market loss."},
            {"name": "Dead Cat Bounce & Short Squeeze", "desc": "Violent +8% bear-market rally tempts bruised traders to double down to 'get back to even'.", "base_move": 0.08, "vol": 0.23, "pressure": 60,
             "lesson": "Revenge trading and 'getting back to even' are the fastest path to blowing up a pod."},
            {"name": "Sovereign Debt & Basis Blowout", "desc": "Long-end Treasury yields spike 35 bps; cash-futures basis trades suffer severe variation margin calls.", "base_move": -0.10, "vol": 0.22, "pressure": 72,
             "lesson": "Even 'low-risk' arbitrage strategies blow up when leverage meets variation margin stress."},
            {"name": "Stagflation Supply Shock", "desc": "Energy prices surge 20% while growth stalls—both equities and bonds sell off together.", "base_move": -0.12, "vol": 0.25, "pressure": 78,
             "lesson": "Traditional bond hedges fail during supply-driven inflation shocks."},
            {"name": "Black Swan Tail Event", "desc": "True 6-sigma geopolitical/systemic shock. Liquidity vanishes and markets gap violently.", "base_move": -0.22, "vol": 0.45, "pressure": 92,
             "lesson": "You cannot fully hedge tail risk. Smaller gross exposure is the only reliable protection."},
            {"name": "The Final Reckoning", "desc": "Redemption notices arrive at quarter-end amid elevated volatility. Discipline decides survival.", "base_move": -0.05, "vol": 0.26, "pressure": 85,
             "lesson": "Surviving is the ultimate skill. Capital preservation compounds forever."},
            {"name": "Algorithmic Flash Crash", "desc": "Order-book liquidity disappears for 4 minutes; automated stop cascades trigger a 17% air-pocket.", "base_move": -0.17, "vol": 0.34, "pressure": 88,
             "lesson": "Automated leverage meets thin order books with violent non-linear gap risk."},
            {"name": "Currency Peg Break", "desc": "A major sovereign abandons its FX floor overnight; cross-currency books gap 25% before liquidity returns.", "base_move": -0.19, "vol": 0.38, "pressure": 90,
             "lesson": "Asymmetric short-volatility bets against central-bank pegs carry catastrophic tail risk."},
            {"name": "Repo Collateral Freeze", "desc": "Haircuts on corporate & EM collateral jump from 10% to 45% intraday, draining free cash.", "base_move": -0.11, "vol": 0.24, "pressure": 82,
             "lesson": "Only sovereign cash and T-bills remain true liquidity when collateral chains freeze."},
            {"name": "Cross-Pod Contagion", "desc": "A rival multi-billion-dollar fund is liquidated by its prime brokers, hammering every overlapping position.", "base_move": -0.15, "vol": 0.30, "pressure": 86,
             "lesson": "Crowding risk means you share the balance sheet of the weakest leveraged holder."},
            {"name": "Year-End Redemption Gauntlet", "desc": "Final stress test: illiquid markets, elevated financing, and investor liquidity demands collide.", "base_move": -0.06, "vol": 0.28, "pressure": 84,
             "lesson": "True institutional edge is surviving every regime with capital and reputation intact."}
        ]

        if not game["active"]:
            st.markdown("""
            ### Hard Mode – Decision Making Under Pressure
            Choose your campaign length and manage a **$1,000,000** pod through escalating market crises.

            Every round you decide:
            - **Capital Deployment (0–100%)**
            - **Leverage (1x–12x)**
            - **Hedge Level (0–50%)**
            - **Risk Stance (Stay Disciplined / Increase Risk / De-risk)**

            **Scoring prioritizes process over outcome.** Revenge trading, FOMO, and ignoring drawdowns are heavily penalized.
            """)
            camp_choice = st.selectbox(
                "Select Crisis Campaign",
                [
                    "10-Round Standard Crisis",
                    "15-Round Multi-Asset Gauntlet (FX, Metals & PB Shocks)",
                    "20-Round Full Institutional Survival Marathon"
                ],
                index=2
            )
            rounds_target = 10 if "10-Round" in camp_choice else (15 if "15-Round" in camp_choice else 20)

            if st.button("🔥 Start Hard Mode Challenge", type="primary", use_container_width=True):
                st.session_state.game = {
                    "active": True, "round": 0, "capital": 1_000_000.0,
                    "history": [], "max_rounds": rounds_target, "peak": 1_000_000.0,
                    "stress": 0, "consecutive_losses": 0, "process_score": 0,
                    "campaign": camp_choice
                }
                st.rerun()
        else:
            round_num = game["round"]
            st.subheader(f"Round {round_num + 1} of {game['max_rounds']}  |  Stress: {game['stress']}/100")
            st.progress(min(game["stress"] / 100, 1.0))

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pod Capital", f"${game['capital']:,.0f}")
            c2.metric("Peak Capital", f"${game['peak']:,.0f}")
            dd = (game["capital"] - game["peak"]) / game["peak"] if game["peak"] > 0 else 0
            c3.metric("Current Drawdown", f"{dd*100:.1f}%")
            c4.metric("Process Score", f"{game.get('process_score', 0):+d}")

            if round_num >= game["max_rounds"] or game["capital"] < 400_000:
                total_return = (game["capital"] / 1_000_000 - 1) * 100
                max_dd = 0.0
                peak = 1_000_000.0
                for h in game["history"]:
                    peak = max(peak, h["capital_after"])
                    dd_h = (h["capital_after"] - peak) / peak
                    max_dd = min(max_dd, dd_h)

                outcome_score = total_return * 8 - abs(max_dd) * 120
                final_score = outcome_score + game.get("process_score", 0)
                if game["capital"] < 550_000:
                    final_score -= 80
                if game["capital"] < 400_000:
                    final_score = min(final_score, -50)

                st.success(f"🏁 {game.get('campaign', 'Challenge')} Finished")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Final Capital", f"${game['capital']:,.0f}")
                m2.metric("Total Return", f"{total_return:+.1f}%")
                m3.metric("Max Drawdown", f"{max_dd*100:.1f}%")
                m4.metric("Final Score", f"{final_score:.0f}")

                if final_score > 140:
                    st.balloons()
                    st.markdown("### 🏆 Elite Institutional Risk Manager")
                elif final_score > 50:
                    st.markdown("### 👍 Competent – Strong survival instincts, keep refining process")
                else:
                    st.markdown("### 💥 Hard lesson. Review your risk & leverage decisions below.")

                st.markdown("### Decision Review")
                for h in game["history"]:
                    with st.expander(f"Round {h['round']}: {h['scenario']} → {h['pnl_pct']*100:+.1f}%"):
                        st.write(f"Deploy {h['deploy']*100:.0f}% | Leverage {h['leverage']:.1f}x | Hedge {h['hedge']*100:.0f}% | Stance: {h.get('stance', 'N/A')}")
                        st.write(f"Market Move: {h['market_move']*100:+.1f}% | Ending Capital: ${h['capital_after']:,.0f}")
                        st.info(h["lesson"])
                        if h.get("process_note"):
                            st.warning(h["process_note"])

                if st.button("Play Again", type="primary"):
                    st.session_state.game["active"] = False
                    st.rerun()
            else:
                scenario = SCENARIOS[round_num % len(SCENARIOS)]
                vol_mult = 1.0 + (round_num * 0.04)
                actual_move = scenario["base_move"] + np.random.normal(0, scenario["vol"] * vol_mult * 0.45)
                actual_move = float(np.clip(actual_move, -0.35, 0.28))
                game["stress"] = min(100, scenario["pressure"] + game["consecutive_losses"] * 8 + round_num * 2)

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

                if st.button("🔒 LOCK IN DECISION", type="primary", use_container_width=True):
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
                    elif stance == "Increase Risk (FOMO/Revenge)" and actual_move < -0.08:
                        process_points -= 15
                        process_note += "Aggressive risk-on into a severe shock. "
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

# -------------------- QUANT & RISK LAB (ADDED) --------------------
with tabs[7]:
    def _norm_cdf(x):
        x_arr = np.asarray(x, dtype=float)
        # Abramowitz & Stegun approximation for normal CDF
        sign = np.where(x_arr < 0, -1.0, 1.0)
        z = np.abs(x_arr) / np.sqrt(2.0)
        t = 1.0 / (1.0 + 0.3275911 * z)
        a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
        erf_approx = sign * (1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-z * z))
        res = 0.5 * (1.0 + erf_approx)
        return float(res) if np.ndim(x) == 0 else res

    def _norm_pdf(x):
        x_arr = np.asarray(x, dtype=float)
        res = np.exp(-0.5 * x_arr * x_arr) / np.sqrt(2.0 * np.pi)
        return float(res) if np.ndim(x) == 0 else res

    def _norm_ppf(p):
        # Acklam's rational approximation for inverse normal CDF
        a = [-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
              1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00]
        b = [-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
              6.680131188771972e+01, -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00]
        d = [ 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
              3.754408661907416e+00]
        plow, phigh = 0.02425, 1.0 - 0.02425
        if p < plow:
            q = np.sqrt(-2.0 * np.log(p))
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
        if p > phigh:
            q = np.sqrt(-2.0 * np.log(1.0 - p))
            return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)

    def _simplex_optimize(obj_fn, n_assets, max_w=0.5, min_w=0.0, steps=1800, seed=42):
        rng = np.random.default_rng(seed)
        best_w = np.full(n_assets, 1.0 / n_assets)
        best_w = np.clip(best_w, min_w, max_w)
        best_w /= np.sum(best_w)
        best_val = obj_fn(best_w)
        for _ in range(steps):
            cand = rng.dirichlet(np.ones(n_assets))
            cand = np.clip(cand, min_w, max_w)
            s = np.sum(cand)
            if s > 0:
                cand /= s
            val = obj_fn(cand)
            if val < best_val:
                best_val = val
                best_w = cand
        return best_w

    st.header("🧠 Quant & Portfolio Intelligence Lab")
    st.caption("VaR / CVaR • Stress Testing • Efficient Frontier & Risk Parity • Brinson Attribution • Macro Regime & DCF • Options Greeks")

    @st.cache_data(ttl=600, max_entries=100)
    def _q_fetch_hist(syms_tuple, period="1y"):
        if not syms_tuple:
            return pd.DataFrame()
        clean = [normalize_symbol(s) for s in syms_tuple]
        try:
            raw = yf.download(clean, period=period, auto_adjust=True, progress=False)
            if raw.empty:
                return pd.DataFrame()
            if isinstance(raw.columns, pd.MultiIndex):
                df_c = raw["Close"].copy()
            else:
                df_c = raw[["Close"]].copy()
                df_c.columns = [clean[0]]
            return df_c.dropna(how="all").ffill().dropna()
        except Exception:
            return pd.DataFrame()

    @st.cache_data(ttl=1800, max_entries=50)
    def _q_fetch_fund(sym):
        try:
            t = yf.Ticker(normalize_symbol(sym))
            return t.info or {}
        except Exception:
            return {}

    sub_risk, sub_opt, sub_macro, sub_opts = st.tabs([
        "🛡️ VaR & Stress Lab",
        "⚖️ Optimizer & Attribution",
        "🌍 Macro & DCF",
        "📐 Options Greeks"
    ])

    with sub_risk:
        r_syms_str = st.text_input("Portfolio Tickers (comma-separated)", "SPY, QQQ, GLD, TLT, BTC-USD", key="q_risk_syms")
        r_w_str = st.text_input("Weights (comma-separated)", "0.35, 0.25, 0.15, 0.15, 0.10", key="q_risk_w")
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            r_per = st.selectbox("Lookback", ["6mo", "1y", "2y", "5y"], index=1, key="q_r_per")
        with rc2:
            r_conf = st.selectbox("Confidence", [0.95, 0.99], index=1, format_func=lambda x: f"{int(x*100)}%", key="q_r_conf")
        with rc3:
            r_hor = st.slider("Horizon (Days)", 1, 20, 1, key="q_r_hor")

        r_syms = [normalize_symbol(x) for x in r_syms_str.split(",") if x.strip()]
        try:
            r_w = [float(x.strip()) for x in r_w_str.split(",") if x.strip()]
            if len(r_w) != len(r_syms):
                r_w = [1.0 / len(r_syms)] * len(r_syms)
        except Exception:
            r_w = [1.0 / max(len(r_syms), 1)] * len(r_syms)

        hdf = _q_fetch_hist(tuple(r_syms), period=r_per)
        vsyms = [s for s in r_syms if s in hdf.columns]
        if not hdf.empty and vsyms:
            w_arr = np.array([r_w[r_syms.index(s)] for s in vsyms])
            rets = hdf[vsyms].pct_change().dropna()
            prets = rets.dot(w_arr)
            alpha = 1.0 - r_conf
            h_var = -np.percentile(prets, alpha * 100) * np.sqrt(r_hor)
            h_cvar = -prets[prets <= -np.percentile(prets, alpha * 100)].mean() * np.sqrt(r_hor)
            z_sc = _norm_ppf(r_conf)
            p_var = (z_sc * prets.std() - prets.mean()) * np.sqrt(r_hor)

            np.random.seed(42)
            try:
                L = np.linalg.cholesky(rets.cov().values + np.eye(len(vsyms)) * 1e-10)
                mc_sim = (rets.mean().values + np.random.normal(size=(5000, len(vsyms))) @ L.T) @ w_arr
                mc_var = -np.percentile(mc_sim, alpha * 100) * np.sqrt(r_hor)
            except Exception:
                mc_var = p_var

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Historical VaR", f"{h_var*100:.2f}%", f"${h_var*current_equity:,.0f}")
            m2.metric("Historical CVaR", f"{h_cvar*100:.2f}%", f"${h_cvar*current_equity:,.0f}")
            m3.metric("Parametric VaR", f"{p_var*100:.2f}%", f"${p_var*current_equity:,.0f}")
            m4.metric("Monte Carlo VaR", f"{mc_var*100:.2f}%", f"${mc_var*current_equity:,.0f}")

            st.markdown("#### Custom Macro Shock Stress Test")
            shocks = {}
            scols = st.columns(min(len(vsyms), 4))
            for i, s in enumerate(vsyms):
                with scols[i % len(scols)]:
                    shocks[s] = st.slider(f"{s} Shock (%)", -40.0, 40.0, 0.0, 1.0, key=f"q_sh_{s}") / 100.0
            sh_ret = sum(w_arr[i] * shocks[s] for i, s in enumerate(vsyms))
            st.metric("Stressed P&L Impact", f"{sh_ret*100:+.2f}%", f"${sh_ret*current_equity:+,.0f}")

    with sub_opt:
        o_syms_str = st.text_input("Optimizer Universe", "SPY, QQQ, GLD, TLT, NVDA, BTC-USD", key="q_o_syms")
        o_syms = [normalize_symbol(x) for x in o_syms_str.split(",") if x.strip()]
        ohdf = _q_fetch_hist(tuple(o_syms), period="1y")
        ovsyms = [s for s in o_syms if s in ohdf.columns]
        if len(ovsyms) >= 2:
            orets = ohdf[ovsyms].pct_change().dropna()
            mu = orets.mean().values * 252
            cov = orets.cov().values * 252
            n = len(ovsyms)
            bnds = tuple((0.0, 0.5) for _ in range(n))
            cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
            w0 = np.array([1.0 / n] * n)
            w_sharpe = _simplex_optimize(lambda w: -(np.dot(w, mu) - 0.0425) / max(np.sqrt(w @ cov @ w), 1e-8), n, max_w=0.5, min_w=0.0, seed=42)
            w_rp = _simplex_optimize(lambda w: np.sum((w * (cov @ w) / max(np.sqrt(w @ cov @ w), 1e-8) - np.sqrt(w @ cov @ w) / n) ** 2), n, max_w=0.5, min_w=0.01, seed=101)
            st.dataframe(pd.DataFrame({
                "Asset": ovsyms,
                "Max Sharpe %": np.round(w_sharpe * 100, 2),
                "Risk Parity %": np.round(w_rp * 100, 2)
            }), use_container_width=True, hide_index=True)

        st.markdown("#### Brinson Attribution")
        attr_df = st.data_editor(pd.DataFrame([
            {"Sleeve": "Equities", "Wp %": 50.0, "Wb %": 50.0, "Rp %": 13.0, "Rb %": 11.0},
            {"Sleeve": "Metals & Macro", "Wp %": 30.0, "Wb %": 20.0, "Rp %": 16.0, "Rb %": 12.0},
            {"Sleeve": "Bonds & Cash", "Wp %": 20.0, "Wb %": 30.0, "Rp %": 4.5, "Rb %": 4.0},
        ]), num_rows="dynamic", use_container_width=True, key="q_attr_df")
        if not attr_df.empty:
            wp, wb, rp, rb = attr_df["Wp %"]/100, attr_df["Wb %"]/100, attr_df["Rp %"]/100, attr_df["Rb %"]/100
            tot_rb = (wb * rb).sum()
            alloc = ((wp - wb) * (rb - tot_rb)).sum() * 100
            sel = (wb * (rp - rb)).sum() * 100
            st.metric("Active Alpha (Alloc + Sel)", f"{alloc + sel:+.2f}%", f"Alloc: {alloc:+.2f}% | Sel: {sel:+.2f}%")

    with sub_macro:
        m_hist = _q_fetch_hist(("SPY", "TLT", "GLD", "SLV", "^VIX"), period="6mo")
        if not m_hist.empty and len(m_hist) >= 21:
            spy_c = m_hist["SPY"].iloc[-1] / m_hist["SPY"].iloc[-21] - 1 if "SPY" in m_hist else 0
            tlt_c = m_hist["TLT"].iloc[-1] / m_hist["TLT"].iloc[-21] - 1 if "TLT" in m_hist else 0
            vix_c = m_hist["^VIX"].iloc[-1] if "^VIX" in m_hist else 18.0
            reg = "Volatility / Liquidity Stress" if vix_c > 26 else ("Risk-On Growth" if spy_c > 0 and tlt_c < 0 else ("Goldilocks" if spy_c > 0 else "Defensive / Risk-Off"))
            st.success(f"Detected Macro Regime: **{reg}** (20D SPY: {spy_c*100:+.2f}%, 20D TLT: {tlt_c*100:+.2f}%, VIX: {vix_c:.1f})")

        dcf_t = st.text_input("DCF Ticker", "AAPL", key="q_dcf_t").upper().strip()
        finfo = _q_fetch_fund(dcf_t)
        fcf_b = finfo.get("freeCashflow", 5e9) / 1e9
        g_rate = st.slider("5Y FCF Growth (%)", 0.0, 25.0, 10.0, 0.5, key="q_g") / 100
        w_rate = st.slider("WACC (%)", 6.0, 14.0, 9.0, 0.25, key="q_w") / 100
        sh_out = finfo.get("sharesOutstanding") or 1e9
        if w_rate > 0.025 and sh_out > 0:
            pv_fcf = sum((fcf_b * 1e9 * ((1 + g_rate) ** t)) / ((1 + w_rate) ** t) for t in range(1, 6))
            tv_pv = ((fcf_b * 1e9 * ((1 + g_rate) ** 5) * 1.025) / (w_rate - 0.025)) / ((1 + w_rate) ** 5)
            val_sh = (pv_fcf + tv_pv + (finfo.get("totalCash") or 0) - (finfo.get("totalDebt") or 0)) / sh_out
            st.metric(f"{dcf_t} DCF Intrinsic Value", f"${max(val_sh, 0):,.2f}")

    with sub_opts:
        oc1, oc2, oc3 = st.columns(3)
        with oc1:
            S_o = st.number_input("Spot", value=100.0, key="q_s")
            K_o = st.number_input("Strike", value=100.0, key="q_k")
        with oc2:
            dte_o = st.slider("DTE", 1, 365, 30, key="q_dte")
            iv_o = st.slider("IV (%)", 5.0, 120.0, 25.0, 1.0, key="q_iv") / 100
        with oc3:
            typ_o = st.selectbox("Option", ["CALL", "PUT"], key="q_typ")
            qty_o = st.number_input("Contracts (x100)", value=1, min_value=1, key="q_qty")
        T_o = max(dte_o / 365.0, 1e-5)
        d1 = (np.log(S_o / K_o) + (0.0425 + 0.5 * iv_o ** 2) * T_o) / (iv_o * np.sqrt(T_o))
        d2 = d1 - iv_o * np.sqrt(T_o)
        if typ_o == "CALL":
            px_o = S_o * _norm_cdf(d1) - K_o * np.exp(-0.0425 * T_o) * _norm_cdf(d2)
            dl_o = _norm_cdf(d1)
        else:
            px_o = K_o * np.exp(-0.0425 * T_o) * _norm_cdf(-d2) - S_o * _norm_cdf(-d1)
            dl_o = _norm_cdf(d1) - 1.0
        ga_o = _norm_pdf(d1) / (S_o * iv_o * np.sqrt(T_o))
        ve_o = S_o * _norm_pdf(d1) * np.sqrt(T_o) / 100.0
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Option Price", f"${px_o:.2f}")
        o2.metric("Delta (x100)", f"{dl_o * qty_o * 100:+.1f}")
        o3.metric("Gamma (x100)", f"{ga_o * qty_o * 100:+.3f}")
        o4.metric("Vega ($/1% IV)", f"${ve_o * qty_o * 100:+.2f}")

# -------------------- SETTINGS & EXPORT --------------------
with tabs[8]:
    st.subheader("Settings")
    settings["max_position_pct"] = st.slider("Max Position Size (% of equity)", 5, 50, int(settings["max_position_pct"]*100)) / 100
    settings["default_risk_pct"] = st.slider("Default Risk per Trade (%)", 0.25, 3.0, float(settings["default_risk_pct"]*100), 0.25) / 100
    settings["margin_call_threshold"] = st.slider("Margin Call Free-Cash Threshold", 0.05, 0.40, float(settings.get("margin_call_threshold", 0.15)), 0.05)

    st.markdown("### CFD Financing Rates (Annualized)")
    c1, c2 = st.columns(2)
    with c1:
        settings["cfd_long_rate"] = st.number_input("Long CFD Rate (%)", value
