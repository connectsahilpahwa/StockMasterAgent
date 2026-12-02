"""Mobile-friendly Streamlit UI for the CrewAI Stock Analyst."""
import hashlib
import hmac
import os

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="AI Stock Analyst", page_icon="📈", layout="centered",
                   initial_sidebar_state="collapsed")


# ---- config: secrets (cloud) -> env vars -----------------------------------
def secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


# Make provider keys visible to LiteLLM / native SDKs
for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    v = secret(k)
    if v:
        os.environ[k] = v
if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crew import DEFAULT_MODEL, run_analysis  # noqa: E402  (after env is prepared)
from streamlit_searchbox import st_searchbox  # noqa: E402
from tools import add_indicators, fetch_history, fetch_news, search_symbols  # noqa: E402


# ---- optional password gate (protects your free API quota) -----------------
APP_PASSWORD = secret("APP_PASSWORD")
if APP_PASSWORD:
    pw = st.text_input("Password", type="password")
    if not pw or not hmac.compare_digest(
        hashlib.sha256(pw.encode()).digest(), hashlib.sha256(APP_PASSWORD.encode()).digest()
    ):
        st.stop()

# ---- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.text_input("LLM model", DEFAULT_MODEL,
                          help="e.g. gemini/gemini-2.5-flash, groq/llama-3.3-70b-versatile, openai/gpt-4o-mini")
    user_key = st.text_input("API key (optional if set in secrets)", type="password")
    st.caption("Your key is used only for this session and never stored.")

# ---- main ------------------------------------------------------------------
st.title("📈 AI Stock Analyst")
st.caption("Multi-agent (CrewAI): fundamental + technical + news → recommendation")

ticker = st_searchbox(
    search_symbols,
    key="ticker_search",
    label="Search stock (type a few letters of the name)",
    placeholder="e.g. adani power, reliance, tata motors, apple…",
    default="AAPL",
    debounce=250,
    help="Pick a result from the dropdown. NSE stocks end with .NS, BSE with .BO",
)
ticker = (ticker or "").strip().upper()
if ticker:
    st.caption(f"Selected: **{ticker}**")
c1, c2 = st.columns(2)
risk = c1.selectbox("Risk", ["conservative", "moderate", "aggressive"], index=1)
horizon = c2.selectbox("Horizon", ["short-term (1-4 weeks)", "medium-term (3-6 months)", "long-term (1+ years)"], index=1)
go_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)


@st.cache_data(ttl=900, show_spinner=False)
def load_chart_data(t: str):
    return add_indicators(fetch_history(t, "1y"))


def draw_chart(t: str):
    d = load_chart_data(t).iloc[-180:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price"), 1, 1)
    for ma, col in (("SMA20", "#f39c12"), ("SMA50", "#3498db"), ("SMA200", "#9b59b6")):
        fig.add_trace(go.Scatter(x=d.index, y=d[ma], name=ma, line=dict(width=1.2, color=col)), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.RSI14, name="RSI", line=dict(color="#16a085")), 2, 1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.02), template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)


if go_btn:
    if not ticker:
        st.error("Search and select a stock first.")
        st.stop()
    try:
        draw_chart(ticker)
    except Exception as e:
        st.error(str(e))
        st.stop()

    if not (user_key or any(os.getenv(k) for k in
                            ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"))):
        st.warning("Add an LLM API key in the sidebar (☰ top-left) or in app secrets.")
        st.stop()

    with st.status("Agents are working (≈1-3 min)…", expanded=True) as status:
        st.write("🧮 Fundamental analyst → 📊 Technical analyst → 📰 News analyst → 🧭 Chief strategist")
        try:
            res = run_analysis(ticker, horizon, risk, model=model, api_key=user_key or None)
            status.update(label="Analysis complete", state="complete", expanded=False)
        except Exception as e:  # noqa: BLE001
            status.update(label="Failed", state="error")
            st.error(f"{type(e).__name__}: {e}")
            st.info("Common causes: invalid/missing API key, free-tier rate limit (wait a minute), or wrong model id.")
            st.stop()

    st.markdown(res["final"])
    t1, t2, t3, t4 = st.tabs(["Fundamental", "Technical", "News", "Headlines"])
    t1.markdown(res["fundamental"])
    t2.markdown(res["technical"])
    t3.markdown(res["news"])
    with t4:
        for n in fetch_news(ticker)[:12]:
            st.markdown(f"- [{n['title']}]({n['link']}) — *{n['source']}*" if n["link"] else f"- {n['title']}")
    st.download_button("⬇️ Download report (.md)", res["final"] + "\n\n---\n" + res["fundamental"] + "\n\n---\n"
                       + res["technical"] + "\n\n---\n" + res["news"],
                       file_name=f"{ticker}_analysis.md", use_container_width=True)

st.divider()
st.caption("⚠️ Educational use only. Not financial advice. Data from Yahoo Finance may be delayed or inaccurate.")
