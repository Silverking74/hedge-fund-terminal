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
        .stApp { background-color: #0e1117; color: #fafafa; }
        .stMetric { background-color: #1a1d24; padding: 14px; border-radius: 10px; border: 1px solid #2d3340; }
        section[data-testid="stSidebar"] { background-color: #161b22; }
        .stTabs [data-baseweb="tab"] { background-color: #1a1d24; border-radius: 8px; }
        div[data-testid="stExpander"] { background-color: #1a1d24; border-radius: 8px; }
        </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <style>
        .stApp { background-color: #f8f9fa; color: #212529; }
        .stMetric { background-color: #ffffff; padding: 14px; border-radius: 10px; border: 1px solid #dee2e6; }
        section[data-testid="stSidebar"] { background-color: #e9ecef; }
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
            line=dict(color="#00d4aa", width=2.8),
            fill="tozeroy", fillcolor="rgba(0,212,170,0.12)"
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
        if st.button("🔥 Start Hard Mode Challenge", type="primary", use_container_width=True):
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

# -------------------- SETTINGS & EXPORT --------------------
with tabs[7]:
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
