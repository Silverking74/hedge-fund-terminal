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

# -------------------- CRISIS MANAGER HARD MODE --------------------
with tabs[5]:
    st.header("🎮 Crisis Manager – Hard Mode")
    st.caption("High-pressure decision training. Survive 10 rounds of escalating chaos.")

    if "game" not in st.session_state:
        st.session_state.game = {
            "active": False, "round": 0, "capital": 1_000_000.0,
            "history": [], "max_rounds": 10, "peak": 1_000_000.0,
            "stress": 0, "consecutive_losses": 0, "process_score": 0
        }
    game = st.session_state.game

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
    st.caption("Core principles adapted from OpenStax *Principles of Finance* (CC BY-NC-SA 4.0) + practical hedge-fund application")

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

    with st.expander("1. What is Finance? (Risk–Return Trade-off)", expanded=False):
        st.markdown("""
**Finance** is the study of the management, movement, and raising of money. At its core it is about understanding the uses and sources of cash and the fundamental **risk–reward trade-off**.

There are three primary areas:
1. **Business Finance** – how managers maximize firm value (working capital, capital budgeting, capital structure)
2. **Investments** – creating and growing wealth through securities and portfolios
3. **Financial Markets & Institutions** – the system that channels capital

**Key insight:** Higher expected return almost always requires accepting higher risk. Investors are generally *risk-averse* — they demand extra expected return (a risk premium) to take on additional uncertainty.

*Source: OpenStax Principles of Finance, Chapter 1 (CC BY-NC-SA 4.0)*
        """)

    with st.expander("2. Time Value of Money (TVM)"):
        st.markdown("""
A dollar today is worth more than a dollar in the future because:
- You can invest it and earn a return
- Inflation erodes purchasing power
- There is always some risk of not receiving the future payment

Core tools you will use constantly:
- **Future Value (FV)** – what a sum grows to
- **Present Value (PV)** – what a future sum is worth today
- **Annuities** – series of equal payments
- **NPV & IRR** – deciding whether projects/trades add value

In this simulator the Position Sizer and equity curve both rest on TVM thinking: capital at risk today must be justified by expected future gains.

*Source: OpenStax Principles of Finance, Chapters 7–9 (CC BY-NC-SA 4.0)*
        """)

    with st.expander("3. Diversification, Systematic vs Unsystematic Risk"):
        st.markdown("""
**Unsystematic (firm-specific) risk** can be reduced by diversification.  
**Systematic (market) risk** cannot be diversified away — it is the risk of the market itself.

- Holding 20–30 well-chosen, imperfectly correlated positions dramatically lowers portfolio volatility.
- After that point, additional stocks mainly reduce residual firm-specific risk; market risk remains.
- This is why hedge funds care about **correlation**, **beta**, and **factor exposures**, not just the number of positions.

In the Crisis Manager game you experience what happens when correlations suddenly go to 1 (everything falls together).

*Source: OpenStax Principles of Finance, Chapter 15 (CC BY-NC-SA 4.0)*
        """)

    with st.expander("4. CAPM, Beta & Required Return"):
        st.markdown(r"""
The **Capital Asset Pricing Model (CAPM)** gives the required return for a security:

$$
R_e = R_f + \beta \times (R_m - R_f)
$$

- $R_f$ = risk-free rate  
- $\beta$ = sensitivity to market moves (systematic risk)  
- $(R_m - R_f)$ = market risk premium  

**Interpretation of beta:**
- β = 1 → moves with the market  
- β > 1 → amplifies market moves (higher risk & required return)  
- β < 1 → dampens market moves  

Professional managers use beta (and multifactor models) to decide how much risk they are actually taking and whether they are being paid for it (Sharpe, Treynor, information ratio).

*Source: OpenStax Principles of Finance, Chapter 15 (CC BY-NC-SA 4.0)*
        """)

    with st.expander("5. Leverage, Capital Structure & Financing Costs"):
        st.markdown(f"""
**Leverage** magnifies both gains and losses. In this terminal:

- **Spot** positions use 100% capital (no leverage).
- **CFD** positions use margin = Notional / Leverage.

**Financing reality (asymmetric):**
- Long CFDs almost always **pay** financing (you are effectively borrowing).
- Short CFDs often **receive** a credit (or pay much less).

Current simulator rates:
- Long CFD: **{settings['cfd_long_rate']*100:.2f}%** annualized  
- Short CFD: **{settings['cfd_short_rate']*100:.2f}%** annualized  

This mirrors real-world swap/financing curves. Holding high-leverage long positions for long periods quietly erodes returns through financing drag — exactly what the Financing History tab shows.

*Source: OpenStax Principles of Finance, Chapters 17 & 20 + practical CFD market structure*
        """)

    with st.expander("6. Risk Management Principles for Funds"):
        st.markdown("""
From corporate risk management and hedge-fund practice:

1. **Position sizing is the primary risk control** — risk only 0.5–2% of equity per idea.
2. **Free cash / margin buffer** is oxygen. Margin calls force selling at the worst time.
3. **Know your liquidity** — size for the exit, not just the entry.
4. **Correlations change in crises** — diversification can fail exactly when you need it.
5. **Process over outcome** — good decisions can lose money; bad decisions can get lucky. Evaluate the quality of the decision.
6. **Financing and carry matter** — especially with leverage.

These principles are deliberately trained in the **Crisis Manager Hard Mode** game.

*Sources: OpenStax Principles of Finance (Ch. 15, 16, 20) + standard hedge-fund risk practice*
        """)

    with st.expander("7. Attribution & License"):
        st.markdown("""
Educational content in this tab is adapted from:

**OpenStax Principles of Finance**  
Senior Contributing Authors: Julie Dahlquist (Texas Christian University) & Rainford Knight (Florida Atlantic University)  
© Rice University, OpenStax  

Licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**.  

Original textbook: [https://openstax.org/details/books/principles-finance](https://openstax.org/details/books/principles-finance)

This simulator is an independent educational tool and is **not** affiliated with or endorsed by OpenStax or Rice University.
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
