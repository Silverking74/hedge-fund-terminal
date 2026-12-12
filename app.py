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
