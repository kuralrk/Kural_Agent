import os
import json
import requests
import yfinance as yf
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from src.graph import build_graph
from src.tools.report_tools import generate_reports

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
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #3b2f13 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        border: 1px solid rgba(250, 204, 21, 0.35);
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.18);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin-top: 0.35rem;
        margin-bottom: 0.9rem;
    }
    .badge-row {
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
    }
    .status-badge {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.18);
        color: #f8fafc;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-gold {
        border-color: rgba(250, 204, 21, 0.6);
        color: #fde047;
    }
    .badge-green {
        border-color: rgba(52, 211, 153, 0.6);
        color: #6ee7b7;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.35);
        padding: 1rem 1.2rem;
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        transition: transform 0.15s ease, border-color 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(234, 179, 8, 0.7);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        border-radius: 10px 10px 0 0;
        padding: 0 1.2rem;
        font-weight: 600;
    }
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

def get_gemini_key():
    return os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)

def get_llm():
    api_key = get_gemini_key()
    if not api_key:
        return None
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key, temperature=0.2)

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

def fetch_indices():
    nifty_val, nifty_chg, nifty_hist = None, None, None
    sensex_val, sensex_chg, sensex_hist = None, None, None
    try:
        nifty_hist = yf.Ticker("^NSEI").history(period="1mo")
        if nifty_hist is not None and len(nifty_hist) >= 2:
            nifty_val = nifty_hist["Close"].iloc[-1]
            nifty_chg = nifty_val - nifty_hist["Close"].iloc[-2]
        elif nifty_hist is not None and len(nifty_hist) == 1:
            nifty_val = nifty_hist["Close"].iloc[-1]
        sensex_hist = yf.Ticker("^BSESN").history(period="1mo")
        if sensex_hist is not None and len(sensex_hist) >= 2:
            sensex_val = sensex_hist["Close"].iloc[-1]
            sensex_chg = sensex_val - sensex_hist["Close"].iloc[-2]
        elif sensex_hist is not None and len(sensex_hist) == 1:
            sensex_val = sensex_hist["Close"].iloc[-1]
    except Exception:
        pass
    return nifty_val, nifty_chg, nifty_hist, sensex_val, sensex_chg, sensex_hist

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
        return f"AI Summary error: {e}"

# ==================== SIDEBAR CONTROL PANEL ====================
with st.sidebar:
    st.markdown("## ⚙️ Kural Agent Settings")
    st.caption("Configure your Agentic QA environment cleanly from here.")
    st.divider()
    target_url = st.text_input("TARGET_URL", value=os.getenv("TARGET_URL", "https://demo.playwright.dev/todomvc/"))
    api_endpoint = st.text_input("API_ENDPOINT", value=os.getenv("API_ENDPOINT", "https://api.gold-api.com/price/XAU"))
    max_retries = st.slider("Max Self-Heal Retries", min_value=1, max_value=5, value=3)
    st.divider()
    mem_count = len(load_memory())
    st.metric("Saved Healed Locators", mem_count)
    api_ok = bool(get_gemini_key())
    st.caption(f"API Key Status: {'🟢 Connected' if api_ok else '🔴 Missing'}")

# ==================== HERO BANNER ====================
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🪙 Kural Agent — Live Gold, Markets & Agentic AI QA</div>
    <div class="hero-sub">Real-time India Gold Spot Estimates • Nifty 50 & Sensex Analytics • Self-Healing Autonomous QA with Memory</div>
    <div class="badge-row">
        <span class="status-badge badge-gold">● Gemini 3.5 Flash-Lite</span>
        <span class="status-badge badge-green">● LangGraph + Playwright</span>
        <span class="status-badge">● JSON Self-Heal Memory</span>
    </div>
</div>
""", unsafe_allow_html=True)

tab_gold, tab_market, tab_qa = st.tabs([
    "🥇 Gold Rate by State",
    "📈 India Share Market",
    "🤖 Autonomous QA Agent",
])

# ==================== TAB 1: GOLD RATE + AI SUMMARY ====================
with tab_gold:
    with st.container(border=True):
        col_sel, col_btn = st.columns([3, 1], vertical_alignment="bottom")
        with col_sel:
            selected_state = st.selectbox(
                "Select or search your State / UT:",
                options=sorted(INDIAN_STATES.keys()),
                index=sorted(INDIAN_STATES.keys()).index("Tamil Nadu"),
            )
        with col_btn:
            check_gold_btn = st.button("🔍 Check Live Gold Rate", type="primary", use_container_width=True)

    if check_gold_btn or "last_gold_state" in st.session_state:
        st.session_state["last_gold_state"] = selected_state
        with st.spinner(f"Fetching live gold rate for {selected_state}..."):
            spot_24k, base_24k = fetch_gold_base_inr()
        if base_24k:
            rate_24k = base_24k + INDIAN_STATES.get(selected_state, 0)
            rate_22k = rate_24k * (22 / 24)
            rate_18k = rate_24k * (18 / 24)

            st.markdown(f"#### 📍 Estimated Live Gold Rate — **{selected_state}**")
            g1, g2, g3 = st.columns(3)
            g1.metric("24K Gold (99.9%) / 1g", f"₹{rate_24k:,.2f}", f"Spot: ₹{spot_24k:,.0f}")
            g2.metric("22K Gold (91.6%) / 1g", f"₹{rate_22k:,.2f}", "Jewellery Base")
            g3.metric("18K Gold (75.0%) / 1g", f"₹{rate_18k:,.2f}", "Diamond/Studded")

            st.markdown("")
            col_tbl, col_ai = st.columns([1.3, 1])
            with col_tbl:
                with st.container(border=True):
                    st.markdown("**Weight-wise Breakdown**")
                    breakdown = [
                        {"Weight": "1 Gram", "24K Gold": f"₹{rate_24k:,.2f}", "22K Gold": f"₹{rate_22k:,.2f}", "18K Gold": f"₹{rate_18k:,.2f}"},
                        {"Weight": "8 Grams (1 Sovereign)", "24K Gold": f"₹{rate_24k*8:,.2f}", "22K Gold": f"₹{rate_22k*8:,.2f}", "18K Gold": f"₹{rate_18k*8:,.2f}"},
                        {"Weight": "10 Grams", "24K Gold": f"₹{rate_24k*10:,.2f}", "22K Gold": f"₹{rate_22k*10:,.2f}", "18K Gold": f"₹{rate_18k*10:,.2f}"},
                        {"Weight": "100 Grams", "24K Gold": f"₹{rate_24k*100:,.2f}", "22K Gold": f"₹{rate_22k*100:,.2f}", "18K Gold": f"₹{rate_18k*100:,.2f}"},
                    ]
                    st.dataframe(breakdown, use_container_width=True, hide_index=True)

            with col_ai:
                with st.container(border=True):
                    st.markdown("**✨ AI Market Insight**")
                    lang_choice = st.radio("Language:", ["English", "Tamil (தமிழ்)"], horizontal=True)
                    if st.button("Generate AI Gold Summary", use_container_width=True):
                        with st.spinner("Analyzing live gold price..."):
                            prompt = f"Today's estimated gold price in {selected_state}, India is 24K: ₹{rate_24k:,.2f}/g, 22K: ₹{rate_22k:,.2f}/g, 18K: ₹{rate_18k:,.2f}/g (Spot: ₹{spot_24k:,.0f}/g). Give a concise 3-bullet buyer-friendly summary in {lang_choice}. Mention that jewellery prices also vary by making charges and GST."
                            st.info(generate_ai_summary(prompt))
        else:
            st.error("Could not fetch live gold price right now.")
    else:
        st.info("👆 Select your state and click **'Check Live Gold Rate'** to view live prices and AI insights.")

# ==================== TAB 2: SHARE MARKET + AI SUMMARY ====================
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

    if nifty_val and sensex_val:
        with st.container(border=True):
            st.markdown("**✨ AI Stock Market Summary**")
            if st.button("Analyze Nifty 50 & Sensex"):
                with st.spinner("Analyzing market snapshot..."):
                    prompt = f"India Stock Market snapshot: Nifty 50 is at {nifty_val:,.2f} ({nifty_chg:+.2f}), BSE Sensex is at {sensex_val:,.2f} ({sensex_chg:+.2f}). Give a crisp 3-bullet summary of the market mood and key takeaway in simple English."
                    st.info(generate_ai_summary(prompt))

# ==================== TAB 3: QA AGENT + MEMORY + NATURAL LANGUAGE TEST ====================
with tab_qa:
    col_nl, col_run = st.columns([1.2, 1])

    with col_nl:
        with st.container(border=True):
            st.markdown("#### 🗣️ Natural Language Test Box")
            st.caption("Describe what you want to test; Gemini converts it into a CSS selector.")
            nl_prompt = st.text_input(
                "Test instruction:",
                placeholder="e.g., Verify the todo input box is visible on the page",
                label_visibility="collapsed",
            )
            if st.button("🤖 Convert Prompt to Locator", use_container_width=True):
                if nl_prompt.strip():
                    with st.spinner("Converting prompt to CSS locator..."):
                        conv_prompt = f"Convert this UI test instruction into ONLY ONE best likely CSS selector (no explanation, no backticks): '{nl_prompt}'"
                        suggested = str(generate_ai_summary(conv_prompt)).strip().replace("`", "")
                        st.session_state["suggested_locator"] = suggested
                        st.success(f"Suggested Locator: `{suggested}`")
                else:
                    st.warning("Please enter a test instruction first.")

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

    if run_clicked:
        if not get_gemini_key():
            st.error("GEMINI_API_KEY is missing in your .env or Streamlit Secrets.")
        else:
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
            with st.container(border=True):
                if status == "PASS":
                    st.success(f"Workflow Completed — Status: {status}")
                    if final_loc and final_loc != initial_locator:
                        save_memory(target_url, initial_locator, final_loc)
                        st.toast(f"🧠 Saved to Memory: {initial_locator} → {final_loc}")
                else:
                    st.error(f"Workflow Completed — Status: {status}")

                r1, r2 = st.columns(2)
                r1.metric("Final Status", status)
                r2.metric("Retries Used", final_state.get("retry_count", 0))
                st.code(final_loc, language="css")

    st.markdown("")
    with st.expander("🧠 View Self-Healing Memory"):
        mem_now = load_memory()
        if mem_now:
            mem_rows = [{"Target URL :: Failed Locator": k, "Healed Locator": v} for k, v in mem_now.items()]
            st.dataframe(mem_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("No healed locators saved yet. Run a failing locator once to build memory!")