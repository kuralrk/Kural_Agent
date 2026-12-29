import os
import json
import requests
import yfinance as yf
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from src.graph import build_graph
from src.tools.report_tools import generate_reports

# Self-Healing Data Quality Agent import (with safe fallback)
try:
    from src.agents.data_quality_agent import validate_and_heal_dataframe
except ImportError:
    def validate_and_heal_dataframe(df, name="Gold 10-Day Data"):
        fixes = []
        if df is not None and not df.empty:
            if df.index.duplicated().any():
                dup_count = int(df.index.duplicated().sum())
                df = df.groupby(df.index).last()
                fixes.append(f"Removed {dup_count} duplicate date row(s) in {name}.")
            if df.isna().any().any():
                na_count = int(df.isna().sum().sum())
                df = df.ffill().bfill()
                fixes.append(f"Filled {na_count} missing (NaN) value(s) in {name}.")
        return df, fixes

load_dotenv()

st.set_page_config(
    page_title="Kural Agent — Gold, Markets & Agentic AI QA",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== CUSTOM PRO UI CSS ====================
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #3b2f13 100%);
        padding: 1.6rem 2rem; border-radius: 16px;
        border: 1px solid rgba(250, 204, 21, 0.35);
        margin-bottom: 1.4rem; box-shadow: 0 10px 25px rgba(0, 0, 0, 0.18);
    }
    .hero-title { font-size: 2rem; font-weight: 800; color: #f8fafc; margin: 0; letter-spacing: -0.5px; }
    .hero-sub { font-size: 0.98rem; color: #cbd5e1; margin-top: 0.35rem; margin-bottom: 0.9rem; }
    .badge-row { display: flex; gap: 0.6rem; flex-wrap: wrap; }
    .status-badge {
        background: rgba(255, 255, 255, 0.08); border: 1px solid rgba(255, 255, 255, 0.18);
        color: #f8fafc; padding: 0.25rem 0.75rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    }
    .badge-gold { border-color: rgba(250, 204, 21, 0.6); color: #fde047; }
    .badge-green { border-color: rgba(52, 211, 153, 0.6); color: #6ee7b7; }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.04); border: 1px solid rgba(148, 163, 184, 0.35);
        padding: 1rem 1.2rem; border-radius: 14px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    .stTabs [data-baseweb="tab"] { height: 44px; border-radius: 10px 10px 0 0; padding: 0 1.2rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

MEMORY_FILE = "memory/locator_memory.json"

INDIAN_STATES = {
    "Tamil Nadu": 15, "Karnataka": 15, "Kerala": 15, "Andhra Pradesh": 10,
    "Telangana": 0, "Maharashtra": 0, "Delhi": 15, "Gujarat": 5,
    "West Bengal": 0, "Uttar Pradesh": 15, "Rajasthan": 15, "Punjab": 15,
    "Haryana": 15, "Madhya Pradesh": 10, "Bihar": 10, "Odisha": 10,
    "Assam": 10, "Jharkhand": 10, "Chhattisgarh": 10, "Uttarakhand": 15,
    "Himachal Pradesh": 15, "Goa": 5, "Jammu and Kashmir": 20,
    "Puducherry": 15, "Chandigarh": 15, "Tripura": 15, "Meghalaya": 15,
    "Manipur": 15, "Nagaland": 15, "Arunachal Pradesh": 15, "Mizoram": 15,
    "Sikkim": 15, "Ladakh": 25, "Andaman and Nicobar Islands": 20,
    "Lakshadweep": 20, "Dadra and Nagar Haveli and Daman and Diu": 5,
}

STATE_DISTRICTS = {
    "Tamil Nadu": [
        "Chennai", "Coimbatore", "Madurai", "Salem", "Tiruchirappalli",
        "Tirunelveli", "Erode", "Vellore", "Thoothukudi", "Thanjavur",
        "Dindigul", "Kanchipuram", "Tiruppur", "Nagercoil", "Karur",
        "Namakkal", "Cuddalore", "Hosur", "Dharmapuri", "Mettur (Salem)",
    ],
    "Karnataka": ["Bengaluru Urban", "Mysuru", "Mangaluru", "Hubballi-Dharwad", "Belagavi", "Shivamogga", "Tumakuru"],
    "Kerala": ["Thiruvananthapuram", "Ernakulam (Kochi)", "Kozhikode", "Thrissur", "Kollam", "Kannur", "Kottayam"],
    "Andhra Pradesh": ["Visakhapatnam", "Vijayawada", "Guntur", "Tirupati", "Nellore", "Kurnool", "Rajahmundry"],
    "Telangana": ["Hyderabad", "Warangal", "Nizamabad", "Karimnagar", "Khammam"],
    "Maharashtra": ["Mumbai", "Pune", "Nagpur", "Nashik", "Thane", "Aurangabad"],
    "Delhi": ["New Delhi", "Central Delhi", "South Delhi", "North Delhi", "East Delhi", "West Delhi"],
    "Gujarat": ["Ahmedabad", "Surat", "Vadodara", "Rajkot", "Gandhinagar"],
    "West Bengal": ["Kolkata", "Howrah", "Darjeeling", "Siliguri", "Durgapur"],
    "Puducherry": ["Puducherry", "Karaikal", "Mahe", "Yanam"],
}

def get_districts_for_state(state_name):
    return STATE_DISTRICTS.get(state_name, [f"{state_name} (All Districts)"])

def get_gemini_key():
    return os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)

def get_llm():
    api_key = get_gemini_key()
    if not api_key:
        return None
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key, temperature=0.2)

def generate_ai_summary(prompt_text):
    llm = get_llm()
    if not llm:
        return "GEMINI_API_KEY is missing. Add it in Streamlit Secrets or .env."
    try:
        res = llm.invoke(prompt_text)
        return res.content if isinstance(res.content, str) else "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in res.content
        )
    except Exception as e:
        return f"AI error: {e}"

def load_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_memory(url, old_locator, healed_locator):
    os.makedirs("memory", exist_ok=True)
    mem = load_memory()
    mem[f"{url}::{old_locator}"] = healed_locator
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2)

def fetch_gold_base_inr():
    try:
        gold_usd_oz = requests.get("https://api.gold-api.com/price/XAU", timeout=8).json().get("price")
        usd_inr = requests.get("https://open.er-api.com/v6/latest/USD", timeout=8).json()["rates"]["INR"]
        if gold_usd_oz and usd_inr:
            spot_24k = (gold_usd_oz * usd_inr) / 31.1035
            retail_24k = spot_24k * 1.06 * 1.03
            return spot_24k, retail_24k
    except Exception:
        pass
    return None, None

def fetch_last_10_days_gold(state_premium=15):
    try:
        gold_hist = yf.Ticker("GC=F").history(period="1mo")["Close"].copy()
        fx_hist = yf.Ticker("INR=X").history(period="1mo")["Close"].copy()
        gold_hist.index = pd.to_datetime(gold_hist.index).tz_localize(None).normalize()
        fx_hist.index = pd.to_datetime(fx_hist.index).tz_localize(None).normalize()

        gold_daily = gold_hist.groupby(gold_hist.index).last()
        fx_daily = fx_hist.groupby(fx_hist.index).last()

        df = pd.DataFrame({"gold_usd": gold_daily, "usd_inr": fx_daily})
        df, fixes = validate_and_heal_dataframe(df, name="Gold 10-Day Data")
        df = df.dropna().tail(10)

        df["24K (1g)"] = ((df["gold_usd"] * df["usd_inr"]) / 31.1035) * 1.06 * 1.03 + state_premium
        df["22K (1g)"] = df["24K (1g)"] * (22 / 24)
        df["18K (1g)"] = df["24K (1g)"] * (18 / 24)
        df.index = df.index.strftime("%d %b %Y")
        return df[["24K (1g)", "22K (1g)", "18K (1g)"]].round(2), fixes
    except Exception as e:
        return pd.DataFrame(), [f"Error fetching history: {e}"]

def parse_search_query(user_query):
    prompt = f"""Extract the Indian state and district/city from this user query: "{user_query}".
Reply ONLY in strict JSON format like: {{"state": "Tamil Nadu", "district": "Salem"}}
If no location is mentioned, default to {{"state": "Tamil Nadu", "district": "Chennai"}}.
No markdown, no backticks, only JSON."""
    raw = str(generate_ai_summary(prompt)).strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(raw)
        st_name = data.get("state", "Tamil Nadu")
        dist_name = data.get("district", "Chennai")
        if st_name not in INDIAN_STATES:
            st_name = "Tamil Nadu"
        return st_name, dist_name
    except Exception:
        return "Tamil Nadu", user_query.strip().title() if user_query.strip() else "Chennai"

def fetch_indices():
    nifty_val, nifty_chg, nifty_hist = None, None, None
    sensex_val, sensex_chg, sensex_hist = None, None, None
    try:
        nifty_hist = yf.Ticker("^NSEI").history(period="1mo")
        if nifty_hist is not None and len(nifty_hist) >= 2:
            nifty_val = nifty_hist["Close"].iloc[-1]
            nifty_chg = nifty_val - nifty_hist["Close"].iloc[-2]
        sensex_hist = yf.Ticker("^BSESN").history(period="1mo")
        if sensex_hist is not None and len(sensex_hist) >= 2:
            sensex_val = sensex_hist["Close"].iloc[-1]
            sensex_chg = sensex_val - sensex_hist["Close"].iloc[-2]
    except Exception:
        pass
    return nifty_val, nifty_chg, nifty_hist, sensex_val, sensex_chg, sensex_hist

# ==================== SIDEBAR CONTROL PANEL ====================
with st.sidebar:
    st.markdown("## ⚙️ Kural Agent Settings")
    st.caption("Configure your Agentic QA environment cleanly from here.")
    st.divider()
    target_url = st.text_input("TARGET_URL", value=os.getenv("TARGET_URL", "https://demo.playwright.dev/todomvc/"))
    api_endpoint = st.text_input("API_ENDPOINT", value=os.getenv("API_ENDPOINT", "https://api.gold-api.com/price/XAU"))
    max_retries = st.slider("Max Self-Heal Retries", min_value=1, max_value=5, value=3)
    st.divider()
    st.metric("Saved Healed Locators", len(load_memory()))
    st.caption(f"API Key Status: {'🟢 Connected' if get_gemini_key() else '🔴 Missing'}")

# ==================== HERO BANNER ====================
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🪙 Kural Agent — Live Gold, Markets & Agentic AI QA</div>
    <div class="hero-sub">Dropdown + Smart Search • Self-Healing 10-Day Gold Trend • Nifty 50 & Sensex • Autonomous QA</div>
    <div class="badge-row">
        <span class="status-badge badge-gold">● Gemini 3.5 Flash-Lite</span>
        <span class="status-badge badge-green">● LangGraph + Playwright</span>
        <span class="status-badge">● Self-Healing Data Agent</span>
    </div>
</div>
""", unsafe_allow_html=True)

tab_gold, tab_market, tab_qa = st.tabs([
    "🔍 Gold Rate (Search + Dropdown)",
    "📈 India Share Market",
    "🤖 Autonomous QA Agent",
])

# ==================== TAB 1: SMART SEARCH + DROPDOWN + 10-DAY DATA ====================
with tab_gold:
    # 1. Smart Natural Language Search
    with st.container(border=True):
        st.markdown("#### Ask in Normal English (Any District / State)")
        c_q, c_b = st.columns([4, 1], vertical_alignment="bottom")
        with c_q:
            user_query = st.text_input(
                "Search gold rate:",
                placeholder="e.g., Salem 22k gold rate last 10 days  |  Coimbatore today gold price  |  Bengaluru gold rate",
                label_visibility="collapsed",
            )
        with c_b:
            search_btn = st.button("🔍 Search", type="primary", use_container_width=True)

    # 2. Classic State & District Dropdown
    with st.container(border=True):
        st.markdown("#### Or Select State & District")
        c_st, c_di, c_db = st.columns([1.6, 1.6, 1], vertical_alignment="bottom")
        with c_st:
            drop_state = st.selectbox(
                "State / UT:",
                options=sorted(INDIAN_STATES.keys()),
                index=sorted(INDIAN_STATES.keys()).index("Tamil Nadu"),
            )
        with c_di:
            drop_district = st.selectbox(
                "District / City:",
                options=get_districts_for_state(drop_state),
            )
        with c_db:
            drop_btn = st.button("📍 Check Rate", use_container_width=True)

    if search_btn:
        with st.spinner("Understanding your search..."):
            st_name, dist_name = parse_search_query(user_query)
            st.session_state["active_state"] = st_name
            st.session_state["active_district"] = dist_name
            st.session_state["active_query"] = user_query
    elif drop_btn:
        st.session_state["active_state"] = drop_state
        st.session_state["active_district"] = drop_district
        st.session_state["active_query"] = f"Gold rate in {drop_district}, {drop_state}"

    if "active_state" in st.session_state:
        selected_state = st.session_state["active_state"]
        selected_district = st.session_state["active_district"]
        last_query = st.session_state.get("active_query", "")

        spot_24k, base_24k = fetch_gold_base_inr()
        hist_10d, data_fixes = fetch_last_10_days_gold(INDIAN_STATES.get(selected_state, 15))

        if base_24k:
            rate_24k = base_24k + INDIAN_STATES.get(selected_state, 0)
            rate_22k = rate_24k * (22 / 24)
            rate_18k = rate_24k * (18 / 24)

            st.markdown(f"#### 📍 Gold Rate for **{selected_district}, {selected_state}**")
            g1, g2, g3 = st.columns(3)
            g1.metric("24K Gold (99.9%) / 1g", f"₹{rate_24k:,.2f}", f"Spot: ₹{spot_24k:,.0f}")
            g2.metric("22K Gold (91.6%) / 1g", f"₹{rate_22k:,.2f}", "Jewellery Base")
g3.metric("18K Gold (75.0%) / 1g", f"₹{rate_18k:,.2f}", "Diamond/Studded")

            with st.container(border=True):
                st.markdown(f"**⚖️ Weight-wise Breakdown — {selected_district}, {selected_state}**")
                weight_df = pd.DataFrame([
                    {"Weight": "1 Gram (1g)", "24K Gold": f"₹{rate_24k:,.2f}", "22K Gold": f"₹{rate_22k:,.2f}", "18K Gold": f"₹{rate_18k:,.2f}"},
                    {"Weight": "4 Grams (4g / Half Sovereign)", "24K Gold": f"₹{rate_24k*4:,.2f}", "22K Gold": f"₹{rate_22k*4:,.2f}", "18K Gold": f"₹{rate_18k*4:,.2f}"},
                    {"Weight": "8 Grams (8g / 1 Sovereign)", "24K Gold": f"₹{rate_24k*8:,.2f}", "22K Gold": f"₹{rate_22k*8:,.2f}", "18K Gold": f"₹{rate_18k*8:,.2f}"},
                ])
                st.dataframe(weight_df, use_container_width=True, hide_index=True)

            if data_fixes:
                with st.expander("🛡️ Self-Healing Data Agent Log", expanded=False):
                    for fx in data_fixes:
                        st.caption(f"• {fx}")

            st.markdown("")
            if not hist_10d.empty:
                st.markdown(f"#### 📅 Last 10 Days Gold Rate Trend — **{selected_district}, {selected_state}**")
                c_chart, c_table = st.columns([1.2, 1])
                with c_chart:
                    with st.container(border=True):
                        chart_df = hist_10d[["24K (1g)", "22K (1g)"]].copy()
                        chart_df.index = pd.to_datetime(chart_df.index, format="%d %b %Y")
                        chart_df = chart_df.sort_index()
                        st.line_chart(chart_df, color=["#f59e0b", "#10b981"])
                with c_table:
                    with st.container(border=True):
                        display_df = hist_10d.iloc[::-1].copy()
                        display_df.index.name = "Date"
                        st.dataframe(display_df, use_container_width=True)

            with st.container(border=True):
                st.markdown("**✨ AI Answer to Your Search**")
                trend_summary = hist_10d["22K (1g)"].to_dict() if not hist_10d.empty else {}
                answer_prompt = f"""User asked: "{last_query}"
Today's estimated live gold rate in {selected_district}, {selected_state}:
- 24K: ₹{rate_24k:,.2f}/g
- 22K: ₹{rate_22k:,.2f}/g
- 18K: ₹{rate_18k:,.2f}/g
Last 10 days 22K trend (INR/g): {trend_summary}
Give a clear, friendly, direct answer in simple English in 3-4 concise bullets."""
                st.info(generate_ai_summary(answer_prompt))
        else:
            st.error("Could not fetch live gold price right now.")
    else:
        st.info("👆 Type a question in normal English **OR** select your **State & District** from the dropdown above.")

# ==================== TAB 2: SHARE MARKET ====================
with tab_market:
    head_c, btn_c = st.columns([4, 1], vertical_alignment="center")
    with head_c:
        st.markdown("### Live India Share Market Indices")
    with btn_c:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()

    nifty_val, nifty_chg, nifty_hist, sensex_val, sensex_chg, sensex_hist = fetch_indices()
    m1, m2 = st.columns(2)
    m1.metric("Nifty 50", f"{nifty_val:,.2f}" if nifty_val else "N/A", f"{nifty_chg:+.2f}" if nifty_chg is not None else None)
    m2.metric("BSE Sensex", f"{sensex_val:,.2f}" if sensex_val else "N/A", f"{sensex_chg:+.2f}" if sensex_chg is not None else None)

    st.markdown("")
    ch1, ch2 = st.columns(2)
    with ch1:
        with st.container(border=True):
            st.caption("Nifty 50 — Last 1 Month Trend")
            if nifty_hist is not None and not nifty_hist.empty:
                st.line_chart(nifty_hist["Close"], color="#f59e0b")
    with ch2:
        with st.container(border=True):
            st.caption("BSE Sensex — Last 1 Month Trend")
            if sensex_hist is not None and not sensex_hist.empty:
                st.line_chart(sensex_hist["Close"], color="#10b981")

# ==================== TAB 3: QA AGENT ====================
with tab_qa:
    col_nl, col_run = st.columns([1.2, 1])
    with col_nl:
        with st.container(border=True):
            st.markdown("#### 🗣️ Natural Language Test Box")
            nl_prompt = st.text_input("Test instruction:", placeholder="e.g., Verify the todo input box is visible", label_visibility="collapsed")
            if st.button("🤖 Convert Prompt to Locator", use_container_width=True):
                if nl_prompt.strip():
                    conv_prompt = f"Convert this UI test instruction into ONLY ONE best likely CSS selector (no explanation, no backticks): '{nl_prompt}'"
                    suggested = str(generate_ai_summary(conv_prompt)).strip().replace("`", "")
                    st.session_state["suggested_locator"] = suggested
                    st.success(f"Suggested Locator: `{suggested}`")
    with col_run:
        with st.container(border=True):
            st.markdown("#### 🚀 Run Self-Healing Workflow")
            default_loc = st.session_state.get("suggested_locator", os.getenv("INITIAL_LOCATOR", ".wrong-todo-input"))
            initial_locator = st.text_input("INITIAL_LOCATOR", value=default_loc)
            memory = load_memory()
            mem_key = f"{target_url}::{initial_locator}"
            effective_locator = memory.get(mem_key, initial_locator)
            if mem_key in memory:
                st.info(f"🧠 **Memory Hit:** `{initial_locator}` → `{effective_locator}`")
            run_clicked = st.button("🚀 Run Agentic Workflow", type="primary", use_container_width=True)

    if run_clicked and get_gemini_key():
        os.environ["GEMINI_API_KEY"] = get_gemini_key()
        with st.spinner("Running Data Agent → QA Agent → Self-Healing Agent..."):
            app = build_graph()
            final_state = app.invoke({
                "target_url": target_url, "api_endpoint": api_endpoint,
                "fetched_data": None, "locator": effective_locator,
                "test_status": "PENDING", "error_log": None, "dom_snapshot": None,
                "retry_count": 0, "max_retries": int(max_retries),
            })
            generate_reports(final_state)
        status = final_state.get("test_status", "UNKNOWN")
        final_loc = final_state.get("locator", "")
        if status == "PASS":
            st.success(f"Workflow Completed — Status: {status}")
            if final_loc and final_loc != initial_locator:
                save_memory(target_url, initial_locator, final_loc)
        else:
            st.error(f"Workflow Completed — Status: {status}")
        st.code(final_loc, language="css")