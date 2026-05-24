# ============================================================
# STOCKSENSE INDIA — PREMIUM EDITION WITH LOGIN SYSTEM
# Navy Blue + Gold | Login | 4 Tabs | Candlestick | Portfolio
# ============================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import bcrypt, json, os, warnings
warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title="StockSense India",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Navy Blue + Gold CSS ──────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0a1628; color: #e8e8e8; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1f3c 0%, #0a1628 100%);
        border-right: 1px solid #c9a84c;
    }
    h1, h2, h3 { color: #c9a84c !important; }
    [data-testid="stMetric"] {
        background: #0d1f3c;
        border: 1px solid #c9a84c33;
        border-radius: 10px;
        padding: 1rem;
    }
    [data-testid="stMetricLabel"] { color: #c9a84c !important; font-size: 12px !important; }
    [data-testid="stMetricValue"] { color: #ffffff !important; }
    .stTabs [data-baseweb="tab-list"] {
        background: #0d1f3c;
        border-bottom: 2px solid #c9a84c;
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #8899aa; background: transparent;
        border-radius: 8px 8px 0 0;
        padding: 8px 20px; font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: #c9a84c !important;
        color: #0a1628 !important; font-weight: 700;
    }
    .stButton > button {
        background: linear-gradient(135deg, #c9a84c, #a07830);
        color: #0a1628; font-weight: 700;
        border: none; border-radius: 8px;
        padding: 0.5rem 1.5rem;
    }
    .stButton > button:hover { background: #d4b85a; }
    .stTextInput > div > div > input {
        background: #0d1f3c; color: #e8e8e8;
        border: 1px solid #c9a84c55;
    }
    .stNumberInput > div > div > input {
        background: #0d1f3c; color: #e8e8e8;
        border: 1px solid #c9a84c55;
    }
    hr { border-color: #c9a84c33; }
    .login-box {
        background: #0d1f3c;
        border: 1px solid #c9a84c55;
        border-radius: 15px;
        padding: 2rem;
        max-width: 420px;
        margin: auto;
    }
</style>
""", unsafe_allow_html=True)

# ── User data file ────────────────────────────────────────
USERS_FILE = "users.json"

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

def hash_password(password):
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

def verify_password(password, hashed):
    return bcrypt.checkpw(password.encode(), hashed.encode())

# ── Session state init ────────────────────────────────────
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = ''
if 'portfolio' not in st.session_state:
    st.session_state.portfolio = []

# ── Stock & Period lists ──────────────────────────────────
STOCKS = {
    'Reliance Industries': 'RELIANCE.NS',
    'TCS':                 'TCS.NS',
    'HDFC Bank':           'HDFCBANK.NS',
    'ITC':                 'ITC.NS',
    'Infosys':             'INFY.NS',
    'Bajaj Finance':       'BAJFINANCE.NS',
    'Wipro':               'WIPRO.NS',
    'SBI':                 'SBIN.NS',
    'Maruti Suzuki':       'MARUTI.NS',
    'Asian Paints':        'ASIANPAINT.NS',
}
PERIODS = {'1 Month':'1mo','3 Months':'3mo',
           '6 Months':'6mo','1 Year':'1y','2 Years':'2y'}

PLOT_THEME = dict(
    paper_bgcolor='#0a1628', plot_bgcolor='#0d1f3c',
    font_color='#e8e8e8',
    xaxis=dict(gridcolor='#1a2f4a'),
    yaxis=dict(gridcolor='#1a2f4a'),
)

@st.cache_data(ttl=300)
def get_data(ticker, period):
    df = yf.download(ticker, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel('Ticker')
    return df

def save_user_data(username, key, value):
    users = load_users()
    if username in users:
        users[username][key] = value
        save_users(users)

def load_user_data(username, key, default=None):
    users = load_users()
    if username in users:
        return users[username].get(key, default)
    return default

# ════════════════════════════════════════════════════════════
# LOGIN / REGISTER SCREEN
# ════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    st.markdown("""
    <div style='text-align:center; padding:2rem 0 1rem;'>
        <h1 style='font-size:3rem; margin:0;'>📈 StockSense India</h1>
        <p style='color:#8899aa;'>Professional Stock Analysis & ML Prediction Platform</p>
    </div>
    """, unsafe_allow_html=True)

    col_l, col_m, col_r = st.columns([1, 2, 1])
    with col_m:
        st.markdown("<div class='login-box'>", unsafe_allow_html=True)

        mode = st.radio("", ["🔐 Login", "📝 Register"], horizontal=True)
        st.markdown("---")

        username = st.text_input("👤 Username").strip().lower()
        password = st.text_input("🔑 Password", type="password")

        if mode == "📝 Register":
            confirm = st.text_input("🔑 Confirm Password", type="password")
            full_name = st.text_input("😊 Your Name (for greeting)")

            if st.button("Create Account", use_container_width=True):
                if not username or not password:
                    st.error("Username and password are required!")
                elif len(password) < 6:
                    st.error("Password must be at least 6 characters!")
                elif password != confirm:
                    st.error("Passwords don't match!")
                else:
                    users = load_users()
                    if username in users:
                        st.error("Username already exists!")
                    else:
                        users[username] = {
                            'password':    hash_password(password),
                            'full_name':   full_name or username.title(),
                            'fav_stock':   'Reliance Industries',
                            'fav_period':  '6 Months',
                            'portfolio':   []
                        }
                        save_users(users)
                        st.success("Account created! Please login.")

        else:
            if st.button("Login", use_container_width=True):
                users = load_users()
                if username not in users:
                    st.error("Username not found!")
                elif not verify_password(password, users[username]['password']):
                    st.error("Wrong password!")
                else:
                    st.session_state.logged_in  = True
                    st.session_state.username   = username
                    st.session_state.portfolio  = users[username].get('portfolio', [])
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ════════════════════════════════════════════════════════════
# MAIN APP (after login)
# ════════════════════════════════════════════════════════════
username  = st.session_state.username
users     = load_users()
full_name = users[username].get('full_name', username.title())
fav_stock = users[username].get('fav_stock', 'Reliance Industries')
fav_period= users[username].get('fav_period', '6 Months')

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.markdown(f"""
<div style='text-align:center; padding:1rem 0;'>
    <div style='font-size:2.5rem;'>👤</div>
    <div style='color:#c9a84c; font-weight:700; font-size:1.1rem;'>
        Welcome back,
    </div>
    <div style='color:#ffffff; font-size:1.3rem; font-weight:700;'>
        {full_name}!
    </div>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("---")

selected_name   = st.sidebar.selectbox("🏢 Stock", list(STOCKS.keys()),
                    index=list(STOCKS.keys()).index(fav_stock))
selected_ticker = STOCKS[selected_name]
selected_period = st.sidebar.selectbox("📅 Period", list(PERIODS.keys()),
                    index=list(PERIODS.keys()).index(fav_period))
show_ma   = st.sidebar.checkbox("📊 Moving Averages", value=True)
show_pred = st.sidebar.checkbox("🤖 ML Prediction",   value=True)

st.sidebar.markdown("---")

# Save preferences
if selected_name != fav_stock or selected_period != fav_period:
    save_user_data(username, 'fav_stock',  selected_name)
    save_user_data(username, 'fav_period', selected_period)

if st.sidebar.button("🚪 Logout"):
    save_user_data(username, 'portfolio', st.session_state.portfolio)
    st.session_state.logged_in = False
    st.session_state.username  = ''
    st.session_state.portfolio = []
    st.rerun()

st.sidebar.caption("⚠️ For educational use only.")

# ── Header ────────────────────────────────────────────────
st.markdown(f"""
<div style='text-align:center; padding:1rem 0 0.5rem;'>
    <h1 style='font-size:2.5rem; margin:0;'>📈 StockSense India</h1>
    <p style='color:#8899aa; margin:0;'>Hello, <b style='color:#c9a84c'>{full_name}</b>!
    Welcome to your personal trading dashboard.</p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dashboard",
    "📰 News & Sentiment",
    "💼 My Portfolio",
    "⚖️ Compare Stocks"
])

# ════════════════════════════════════════════════════════════
# TAB 1 — DASHBOARD
# ════════════════════════════════════════════════════════════
with tab1:
    with st.spinner(f"Fetching {selected_name}..."):
        df = get_data(selected_ticker, PERIODS[selected_period])

    if df.empty:
        st.error("Could not fetch data.")
        st.stop()

    cur  = float(df['Close'].iloc[-1])
    prev = float(df['Close'].iloc[-2])
    chg  = cur - prev
    chg_pct    = (chg / prev) * 100
    tot_return = (cur / float(df['Close'].iloc[0]) - 1) * 100
    volatility = float(df['Close'].pct_change().std() * 100)

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("💰 Price",      f"₹{cur:.2f}", f"{chg:+.2f} ({chg_pct:+.2f}%)")
    c2.metric("📈 Return",     f"{tot_return:.1f}%")
    c3.metric("⚡ Volatility", f"{volatility:.2f}%")
    c4.metric("🔺 High",       f"₹{float(df['High'].max()):.2f}")
    c5.metric("🔻 Low",        f"₹{float(df['Low'].min()):.2f}")

    st.markdown("---")
    st.subheader(f"🕯️ {selected_name} — Candlestick + Volume")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.7,0.3], vertical_spacing=0.05)
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'].squeeze(), high=df['High'].squeeze(),
        low=df['Low'].squeeze(),   close=df['Close'].squeeze(),
        name='Price',
        increasing_line_color='#c9a84c', decreasing_line_color='#e05252',
        increasing_fillcolor='#c9a84c', decreasing_fillcolor='#e05252',
    ), row=1, col=1)

    if show_ma:
        df['MA_20'] = df['Close'].rolling(20).mean()
        df['MA_50'] = df['Close'].rolling(50).mean()
        fig.add_trace(go.Scatter(x=df.index, y=df['MA_20'].squeeze(),
            name='MA20', line=dict(color='#4fc3f7', width=1.5, dash='dot')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['MA_50'].squeeze(),
            name='MA50', line=dict(color='#81c784', width=1.5, dash='dash')), row=1, col=1)

    colors = ['#c9a84c' if float(df['Close'].iloc[i]) >= float(df['Open'].iloc[i])
              else '#e05252' for i in range(len(df))]
    fig.add_trace(go.Bar(x=df.index, y=df['Volume'].squeeze(),
        name='Volume', marker_color=colors, opacity=0.7), row=2, col=1)

    fig.update_layout(**PLOT_THEME, height=580,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation='h', yanchor='bottom', y=1.02))
    st.plotly_chart(fig, width='stretch')

    if show_pred:
        st.markdown("---")
        st.subheader("🤖 ML Prediction")
        ml = df[['Close']].copy()
        ml['MA_20']        = ml['Close'].rolling(20).mean()
        ml['MA_50']        = ml['Close'].rolling(50).mean()
        ml['Daily_Return'] = ml['Close'].pct_change()
        ml['Volatility']   = ml['Daily_Return'].rolling(20).std()
        ml['Target']       = ml['Close'].shift(-1)
        ml.dropna(inplace=True)

        X = ml[['Close','MA_20','MA_50','Daily_Return','Volatility']]
        y = ml['Target']
        X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,shuffle=False)
        model = LinearRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2    = r2_score(y_test, preds)

        next_p = float(model.predict(X.iloc[[-1]])[0])
        p_chg  = next_p - cur
        direction = "📈 UP" if p_chg > 0 else "📉 DOWN"

        m1,m2,m3 = st.columns(3)
        m1.metric("🔮 Tomorrow's Price", f"₹{next_p:.2f}",
                  f"{p_chg:+.2f} ({(p_chg/cur)*100:+.2f}%)")
        m2.metric("🎯 R² Score", f"{r2:.4f}")
        m3.metric("📍 Direction", direction)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(y=y_test.values, name='Actual',
            line=dict(color='#c9a84c', width=2)))
        fig2.add_trace(go.Scatter(y=preds, name='Predicted',
            line=dict(color='#4fc3f7', width=2, dash='dash')))
        fig2.update_layout(**PLOT_THEME, height=350,
            title='Actual vs Predicted', hovermode='x unified')
        st.plotly_chart(fig2, width='stretch')

# ════════════════════════════════════════════════════════════
# TAB 2 — NEWS & SENTIMENT
# ════════════════════════════════════════════════════════════
with tab2:
    st.subheader(f"📰 Sentiment Analysis — {selected_name}")
    with st.spinner("Analysing..."):
        df2 = get_data(selected_ticker, '1mo')

    if not df2.empty:
        returns  = df2['Close'].pct_change().dropna()
        avg_ret  = float(returns.mean() * 100)
        vol      = float(returns.std() * 100)
        pos_days = int((returns > 0).sum())
        neg_days = int((returns < 0).sum())
        score    = (avg_ret * 10) - (vol * 2) + (pos_days/(pos_days+neg_days) * 20)

        if score > 5:
            sent, color, emoji = "BULLISH",       "#c9a84c", "🐂"
        elif score > 0:
            sent, color, emoji = "MILDLY BULLISH", "#81c784", "📈"
        elif score > -5:
            sent, color, emoji = "MILDLY BEARISH", "#ffb74d", "📉"
        else:
            sent, color, emoji = "BEARISH",        "#e05252", "🐻"

        st.markdown(f"""
        <div style='text-align:center; padding:2rem; background:#0d1f3c;
                    border:2px solid {color}; border-radius:15px; margin:1rem 0;'>
            <div style='font-size:4rem;'>{emoji}</div>
            <div style='font-size:2rem; color:{color}; font-weight:700;'>{sent}</div>
            <div style='color:#8899aa; margin-top:0.5rem;'>Last 30 days price action</div>
        </div>
        """, unsafe_allow_html=True)

        s1,s2,s3,s4 = st.columns(4)
        s1.metric("✅ Positive Days",    f"{pos_days}")
        s2.metric("❌ Negative Days",    f"{neg_days}")
        s3.metric("📊 Avg Daily Return", f"{avg_ret:.3f}%")
        s4.metric("⚡ Volatility",       f"{vol:.2f}%")

        st.markdown("---")
        st.subheader("📊 Returns Distribution")
        fig3 = go.Figure()
        fig3.add_trace(go.Histogram(
            x=returns.squeeze()*100, nbinsx=30,
            marker_color='#c9a84c', opacity=0.8))
        fig3.add_vline(x=0, line_color='#e05252', line_width=2, line_dash='dash')
        fig3.update_layout(**PLOT_THEME, height=350,
            title='Daily Returns Distribution (%)',
            xaxis_title='Return (%)', yaxis_title='Frequency')
        st.plotly_chart(fig3, width='stretch')

# ════════════════════════════════════════════════════════════
# TAB 3 — PORTFOLIO TRACKER
# ════════════════════════════════════════════════════════════
with tab3:
    st.subheader(f"💼 {full_name}'s Portfolio")

    col_a, col_b, col_c = st.columns([2,1,1])
    with col_a:
        p_stock = st.selectbox("Stock", list(STOCKS.keys()), key='ps')
    with col_b:
        p_qty   = st.number_input("Quantity", min_value=1, value=10, key='pq')
    with col_c:
        p_buy   = st.number_input("Buy Price (₹)", min_value=1.0, value=100.0, key='pb')

    if st.button("➕ Add to Portfolio"):
        st.session_state.portfolio.append({
            'Stock': p_stock, 'Ticker': STOCKS[p_stock],
            'Qty': p_qty, 'Buy Price': p_buy
        })
        save_user_data(username, 'portfolio', st.session_state.portfolio)
        st.success(f"Added {p_stock} × {p_qty} @ ₹{p_buy}")

    if st.session_state.portfolio:
        st.markdown("---")
        total_inv = total_cur = 0
        rows = []
        for item in st.session_state.portfolio:
            with st.spinner(f"Fetching {item['Stock']}..."):
                d = get_data(item['Ticker'], '1d')
            cp  = float(d['Close'].iloc[-1]) if not d.empty else item['Buy Price']
            inv = item['Qty'] * item['Buy Price']
            cur_val = item['Qty'] * cp
            pnl = cur_val - inv
            pnl_pct = (pnl/inv)*100
            total_inv += inv; total_cur += cur_val
            rows.append({
                'Stock': item['Stock'], 'Qty': item['Qty'],
                'Buy': f"₹{item['Buy Price']:.2f}",
                'Current': f"₹{cp:.2f}",
                'Invested': f"₹{inv:,.0f}",
                'Value': f"₹{cur_val:,.0f}",
                'P&L': f"₹{pnl:+,.0f} ({pnl_pct:+.1f}%)"
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        st.markdown("---")
        t1,t2,t3 = st.columns(3)
        total_pnl = total_cur - total_inv
        t1.metric("💰 Invested",     f"₹{total_inv:,.0f}")
        t2.metric("📈 Current Value", f"₹{total_cur:,.0f}")
        t3.metric("💹 Total P&L",    f"₹{total_pnl:+,.0f}",
                  f"{(total_pnl/total_inv)*100:+.1f}%")

        if st.button("🗑️ Clear Portfolio"):
            st.session_state.portfolio = []
            save_user_data(username, 'portfolio', [])
            st.rerun()
    else:
        st.info(f"Hey {full_name}! Add stocks above to start tracking.")

# ════════════════════════════════════════════════════════════
# TAB 4 — STOCK COMPARISON
# ════════════════════════════════════════════════════════════
with tab4:
    st.subheader("⚖️ Compare Two Stocks")
    cc1, cc2 = st.columns(2)
    with cc1:
        stock_a = st.selectbox("Stock A", list(STOCKS.keys()), index=0, key='ca')
    with cc2:
        stock_b = st.selectbox("Stock B", list(STOCKS.keys()), index=1, key='cb')
    cperiod = st.selectbox("Period", list(PERIODS.keys()), index=3, key='cp')

    with st.spinner("Fetching..."):
        da = get_data(STOCKS[stock_a], PERIODS[cperiod])
        db = get_data(STOCKS[stock_b], PERIODS[cperiod])

    if not da.empty and not db.empty:
        norm_a = da['Close'].squeeze() / float(da['Close'].iloc[0]) * 100
        norm_b = db['Close'].squeeze() / float(db['Close'].iloc[0]) * 100

        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=da.index, y=norm_a,
            name=stock_a, line=dict(color='#c9a84c', width=2)))
        fig4.add_trace(go.Scatter(x=db.index, y=norm_b,
            name=stock_b, line=dict(color='#4fc3f7', width=2)))
        fig4.update_layout(**PLOT_THEME, height=450,
            title=f'{stock_a} vs {stock_b} — Normalized Growth',
            xaxis_title='Date', yaxis_title='Growth (Base=100)',
            hovermode='x unified')
        st.plotly_chart(fig4, width='stretch')

        st.markdown("---")
        def get_metrics(d, name):
            ret   = (float(d['Close'].iloc[-1])/float(d['Close'].iloc[0])-1)*100
            vol   = float(d['Close'].pct_change().std()*100)
            return {'Stock':name,
                    'Price':   f"₹{float(d['Close'].iloc[-1]):.2f}",
                    'Return':  f"{ret:.1f}%",
                    'Volatility': f"{vol:.2f}%",
                    'High':    f"₹{float(d['High'].max()):.2f}",
                    'Low':     f"₹{float(d['Low'].min()):.2f}"}

        st.dataframe(pd.DataFrame([get_metrics(da,stock_a),
                                   get_metrics(db,stock_b)]),
                     use_container_width=True)

        ret_a = (float(da['Close'].iloc[-1])/float(da['Close'].iloc[0])-1)*100
        ret_b = (float(db['Close'].iloc[-1])/float(db['Close'].iloc[0])-1)*100
        winner = stock_a if ret_a > ret_b else stock_b
        st.success(f"🏆 **{winner}** gave better returns in this period!")

st.markdown("---")
st.caption("⚠️ StockSense India is a learning project. Not financial advice.")