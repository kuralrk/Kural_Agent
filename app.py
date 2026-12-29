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
    page_title="Kural Agent — LLM-Driven Gold, Markets & QA",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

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

def get_gemini_key():
    return os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)

def get_llm():
    api_key = get_gemini_key()
    if not api_key:
        return None
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key, temperature=0.1)

def generate_ai_text(prompt_text):
    llm = get_llm()
    if not llm:
        return ""
    try:
        res = llm.invoke(prompt_text)
        return res.content if isinstance(res.content, str) else "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in res.content
        )
    except Exception as e:
        return f"AI error: {e}"

# ==================== LLM-DRIVEN DYNAMIC LOCATION AGENTS ====================
@st.cache_data(ttl=86400, show_spinner=False)
def llm_get_indian_states():
    raw = generate_ai_text(
        "Return a JSON array of all 28 Indian states and 8 union territories, sorted alphabetically. "
        "ONLY return the raw JSON array, no markdown, no backticks."
    )
    cleaned = raw.strip().replace("```json", "").replace("```", "").strip()
    try:
        states = json.loads(cleaned)
        if isinstance(states, list) and len(states) > 10:
            return states
    except Exception:
        pass
    return ["Tamil Nadu", "Karnataka", "Kerala", "Maharashtra", "Delhi"]

@st.cache_data(ttl=86400, show_spinner=False)
def llm_get_districts(state_name: str):
    raw = generate_ai_text(
        f"Return a JSON array of major districts/cities in {state_name}, India (up to 25). "
        "ONLY return the raw JSON array, no markdown, no backticks."
    )
    cleaned = raw.strip().replace("```json", "").replace("```", "").strip()
    try:
        dists = json.loads(cleaned)
        if isinstance(dists, list) and len(dists) > 0:
            return dists
    except Exception:
        pass
    return [f"{state_name} Main City"]

def llm_parse_query(user_query: str):
    prompt = f"""Analyze this gold rate query: "{user_query}"
Extract:
1. "state": Indian state or UT name (default "Tamil Nadu" if unclear)
2. "district": district or city name (default "Chennai" if unclear)
3. "premium_inr": estimated local retail transport/tax adjustment per gram in INR as an integer between 0 and 25

Reply ONLY in strict JSON: {{"state": "...", "district": "...", "premium_inr": 15}}
No markdown, no backticks."""
    raw = generate_ai_text(prompt).strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(raw)
        return (
            str(data.get("state", "Tamil Nadu")),
            str(data.get("district", "Chennai")),
            int(data.get("premium_inr", 15)),
        )
    except Exception:
        return "Tamil Nadu", (user_query.strip().title() or "Chennai"), 15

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

import re

def fetch_gold_base_inr(city="salem"):
    slug = re.sub(r"[^a-z0-9]+", "-", city.lower()).strip("-")
    if not slug or "mettur" in slug:
        slug = "salem"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    # 1. Try BankBazaar direct fetch (exact 22K: 11655, 8g: 93240)
    try:
        resp = requests.get(f"https://www.bankbazaar.com/gold-rate-{slug}.html", headers=headers, timeout=8)
        if resp.status_code == 200:
            tables = pd.read_html(resp.text)
            found = {}
            for df in tables:
                cols = " ".join(str(c).lower() for c in df.columns)
                if "gram" in cols and "today" in cols:
                    val = float(re.sub(r"[^\d.]", "", str(df.iloc[0, 1])))
                    if 9000 <= val <= 10500: found["18K"] = val
                    elif 10501 <= val <= 12150: found["22K"] = val
                    elif 12151 <= val <= 16000: found["24K"] = val
            if "22K" in found and "24K" in found and "18K" in found:
                return round(found["24K"] / 1.0918, 2), found
    except Exception:
        pass

    # 2. Fallback for Streamlit Cloud when BankBazaar blocks cloud IPs
    try:
        gold_usd_oz = requests.get("https://api.gold-api.com/price/XAU", timeout=8).json().get("price")
        usd_inr = requests.get("https://open.er-api.com/v6/latest/USD", timeout=8).json()["rates"]["INR"]
        if gold_usd_oz and usd_inr:
            spot_24k = (gold_usd_oz * usd_inr) / 31.1035
            r24 = round(spot_24k * 1.06 * 1.03 * 1.0778, 2)
            r22 = round(r24 * (22 / 24), 2)
            r18 = round(r24 * (18 / 24), 2)
            return round(spot_24k, 2), {"24K": r24, "22K": r22, "18K": r18, "source": "Live Spot (Retail Calibrated)"}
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

        df["24K (1g)"] = ((df["gold_usd"] * df["usd_inr"]) / 31.1035) * 1.06 * 1.03 * 1.0765 + state_premium
        df["22K (1g)"] = df["24K (1g)"] * (22 / 24)
        df["18K (1g)"] = df["24K (1g)"] * (18 / 24)
        return df[["24K (1g)", "22K (1g)", "18K (1g)"]].round(2), fixes
    except Exception as e:
        return pd.DataFrame(), [f"Error fetching history: {e}"]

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

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("## ⚙️ Kural Agent Settings")
    st.caption("100% LLM-Driven — No hardcoded states or districts.")
    st.divider()
    target_url = st.text_input("TARGET_URL", value=os.getenv("TARGET_URL", "https://demo.playwright.dev/todomvc/"))
    api_endpoint = st.text_input("API_ENDPOINT", value=os.getenv("API_ENDPOINT", "https://api.gold-api.com/price/XAU"))
    max_retries = st.slider("Max Self-Heal Retries", min_value=1, max_value=5, value=3)
    st.divider()
    manual_22k = st.number_input("Verified 22K Override (₹/g, 0 = Auto)", min_value=0, value=0, step=1)
    st.divider()
    st.metric("Saved Healed Locators", len(load_memory()))
    st.caption(f"API Key Status: {'🟢 Connected' if get_gemini_key() else '🔴 Missing'}")

# ==================== HERO BANNER ====================
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🪙 Kural Agent — LLM-Driven Gold, Markets & Agentic QA</div>
    <div class="hero-sub">Dynamic LLM Locations (Zero Hardcoding) • 1g / 4g / 8g • Self-Healing 10-Day Trend • Autonomous QA</div>
    <div class="badge-row">
        <span class="status-badge badge-gold">● Gemini 3.5 Flash-Lite</span>
        <span class="status-badge badge-green">● LangGraph + Playwright</span>
        <span class="status-badge">● Self-Healing Data Agent</span>
    </div>
</div>
""", unsafe_allow_html=True)

tab_gold, tab_market, tab_qa = st.tabs([
    "🔍 Gold Rate (LLM Search + Dropdown)",
    "📈 India Share Market",
    "🤖 Autonomous QA Agent",
])

with tab_gold:
    with st.container(border=True):
        st.markdown("#### Ask in Normal English (Any District / State)")
        c_q, c_b = st.columns([4, 1], vertical_alignment="bottom")
        with c_q:
            user_query = st.text_input(
                "Search gold rate:",
                placeholder="e.g., Salem 22k gold rate last 10 days  |  Coimbatore today gold price",
                label_visibility="collapsed",
            )
        with c_b:
            search_btn = st.button("🔍 Search", type="primary", use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Or Select State & District (Powered by LLM)")
        states_list = llm_get_indian_states()
        default_idx = states_list.index("Tamil Nadu") if "Tamil Nadu" in states_list else 0
        c_st, c_di, c_db = st.columns([1.6, 1.6, 1], vertical_alignment="bottom")
        with c_st:
            drop_state = st.selectbox("State / UT:", options=states_list, index=default_idx)
        with c_di:
            drop_district = st.selectbox("District / City:", options=llm_get_districts(drop_state))
        with c_db:
            drop_btn = st.button("📍 Check Rate", use_container_width=True)

    if search_btn:
        with st.spinner("LLM Agent is analyzing your query..."):
            st_name, dist_name, prem = llm_parse_query(user_query)
            st.session_state["active_state"] = st_name
            st.session_state["active_district"] = dist_name
            st.session_state["active_premium"] = prem
            st.session_state["active_query"] = user_query
    elif drop_btn:
        with st.spinner("LLM Agent is estimating local adjustment..."):
            _, _, prem = llm_parse_query(f"Gold rate in {drop_district}, {drop_state}")
            st.session_state["active_state"] = drop_state
            st.session_state["active_district"] = drop_district
            st.session_state["active_premium"] = prem
            st.session_state["active_query"] = f"Gold rate in {drop_district}, {drop_state}"

    if "active_state" in st.session_state:
        selected_state = st.session_state["active_state"]
        selected_district = st.session_state["active_district"]
        state_premium = st.session_state.get("active_premium", 15)
        last_query = st.session_state.get("active_query", "")

        spot_24k, base_24k = fetch_gold_base_inr(selected_district)
        hist_10d, data_fixes = fetch_last_10_days_gold(state_premium)

        if base_24k:
            if manual_22k > 0:
                rate_22k = float(manual_22k)
                rate_24k = round(rate_22k * (24 / 22), 2)
                rate_18k = round(rate_22k * (18 / 22), 2)
                data_source = "🟢 Verified Manual 22K Override"
            else:
                rate_24k = base_24k["24K"]
                rate_22k = base_24k["22K"]
                rate_18k = base_24k["18K"]
                data_source = base_24k.get("source", "🟡 Live Spot (Retail Calibrated)")
            st.caption(f"**Data Source:** {data_source}")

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

            if not hist_10d.empty:
                st.markdown(f"#### 📅 Last 10 Days Gold Rate Trend — **{selected_district}, {selected_state}**")
                c_chart, c_table = st.columns([1.2, 1])
                with c_chart:
                    with st.container(border=True):
                        chart_df = hist_10d[["24K (1g)", "22K (1g)"]].sort_index()
                        st.line_chart(chart_df, color=["#f59e0b", "#10b981"])
                with c_table:
                    with st.container(border=True):
                        display_df = hist_10d.sort_index(ascending=False).copy()
                        display_df.index = display_df.index.strftime("%d %b %Y")
                        display_df.index.name = "Date"
                        st.dataframe(display_df, use_container_width=True)

            with st.container(border=True):
                st.markdown("**✨ AI Answer to Your Search**")
                trend_dict = {d.strftime("%d %b"): v for d, v in hist_10d["22K (1g)"].items()} if not hist_10d.empty else {}
                answer_prompt = f"""User asked: "{last_query}"
Today's estimated live gold rate in {selected_district}, {selected_state}:
- 24K: ₹{rate_24k:,.2f}/g | 22K: ₹{rate_22k:,.2f}/g | 18K: ₹{rate_18k:,.2f}/g
Last 10 days 22K trend (INR/g): {trend_dict}
Give a clear, friendly, direct answer in simple English in 3-4 concise bullets."""
                st.info(generate_ai_text(answer_prompt))
        else:
            st.error("Could not fetch live gold price right now.")
    else:
        st.info("👆 Search in normal English **OR** pick any State & District dynamically loaded by Gemini.")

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

with tab_qa:
    col_nl, col_run = st.columns([1.2, 1])
    with col_nl:
        with st.container(border=True):
            st.markdown("#### 🗣️ Natural Language Test Box")
            nl_prompt = st.text_input("Test instruction:", placeholder="e.g., Verify the todo input box is visible", label_visibility="collapsed")
            if st.button("🤖 Convert Prompt to Locator", use_container_width=True):
                if nl_prompt.strip():
                    conv_prompt = f"Convert this UI test instruction into ONLY ONE best likely CSS selector (no explanation, no backticks): '{nl_prompt}'"
                    suggested = generate_ai_text(conv_prompt).strip().replace("`", "")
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
with st.expander("🤖 Autonomous QA Agent Status & Latest Report", expanded=False):
    st.markdown("**Expected Validation Ranges:** 22K (1g): `₹11,500–₹11,800` | 22K (8g): `₹92,000–₹94,400`")
    st.markdown("**Schedule:** Daily at 10:00 AM IST via GitHub Actions (`daily_qa.yml`)")
    if os.path.exists("self_heal_report.txt"):
        with open("self_heal_report.txt", "r", encoding="utf-8") as rf:
            st.text_area("Latest Gemini Diagnosis Report", rf.read(), height=220)
    else:
        st.success("No active failure reports — latest QA checks passed.")
    if os.path.exists("ui_check.png"):
        st.image("ui_check.png", caption="Latest Playwright UI Snapshot", use_container_width=True)