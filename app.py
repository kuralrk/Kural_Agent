import os
import json
import requests
import yfinance as yf
import streamlit as st
from dotenv import load_dotenv
from src.graph import build_graph
from src.tools.report_tools import generate_reports

load_dotenv()

st.set_page_config(page_title="India Gold Rate & Agentic AI QA", page_icon="🪙", layout="wide")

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

st.title("🪙 Live India Gold Rate, Markets & Agentic AI QA")
st.caption("Powered by Live Gold Spot Feed, Yahoo Finance, LangGraph, Playwright & Google Gemini")

tab_gold, tab_market, tab_qa = st.tabs(["🥇 Gold Rate by State", "📈 India Share Market", "🤖 Autonomous QA Agent"])

with tab_gold:
    st.subheader("Search Gold Rate by Indian State")
    col_sel, col_btn = st.columns([3, 1], vertical_alignment="bottom")
    with col_sel:
        selected_state = st.selectbox(
            "Select or search your State / UT:",
            options=sorted(INDIAN_STATES.keys()),
            index=sorted(INDIAN_STATES.keys()).index("Tamil Nadu"),
        )
    with col_btn:
        check_gold_btn = st.button("🔍 Check Live Gold Rate", type="primary", width="stretch")

    if check_gold_btn or "last_gold_state" in st.session_state:
        st.session_state["last_gold_state"] = selected_state
        with st.spinner(f"Fetching live gold rate for {selected_state}..."):
            spot_24k, base_24k = fetch_gold_base_inr()
        if base_24k:
            rate_24k = base_24k + INDIAN_STATES.get(selected_state, 0)
            rate_22k = rate_24k * (22 / 24)
            rate_18k = rate_24k * (18 / 24)
            st.success(f"Live Estimated Gold Rate in **{selected_state}**")
            g1, g2, g3 = st.columns(3)
            g1.metric("24K Gold (99.9%) / 1g", f"₹{rate_24k:,.2f}", f"Spot: ₹{spot_24k:,.0f}")
            g2.metric("22K Gold (91.6%) / 1g", f"₹{rate_22k:,.2f}", "Jewellery Base")
            g3.metric("18K Gold (75.0%) / 1g", f"₹{rate_18k:,.2f}", "Diamond/Studded")
            breakdown = [
                {"Weight": "1 Gram", "24K Gold": f"₹{rate_24k:,.2f}", "22K Gold": f"₹{rate_22k:,.2f}", "18K Gold": f"₹{rate_18k:,.2f}"},
                {"Weight": "8 Grams (1 Sovereign)", "24K Gold": f"₹{rate_24k*8:,.2f}", "22K Gold": f"₹{rate_22k*8:,.2f}", "18K Gold": f"₹{rate_18k*8:,.2f}"},
                {"Weight": "10 Grams", "24K Gold": f"₹{rate_24k*10:,.2f}", "22K Gold": f"₹{rate_22k*10:,.2f}", "18K Gold": f"₹{rate_18k*10:,.2f}"},
                {"Weight": "100 Grams", "24K Gold": f"₹{rate_24k*100:,.2f}", "22K Gold": f"₹{rate_22k*100:,.2f}", "18K Gold": f"₹{rate_18k*100:,.2f}"},
            ]
            st.dataframe(breakdown, width="stretch", hide_index=True)
        else:
            st.error("Could not fetch live gold price right now.")
    else:
        st.info("Select your state and click **'Check Live Gold Rate'**.")

with tab_market:
    st.subheader("Live India Share Market Indices")
    if st.button("🔄 Refresh Market Data"):
        st.rerun()
    nifty_val, nifty_chg, nifty_hist, sensex_val, sensex_chg, sensex_hist = fetch_indices()
    m1, m2 = st.columns(2)
    m1.metric("Nifty 50", f"{nifty_val:,.2f}" if nifty_val else "N/A", f"{nifty_chg:+.2f}" if nifty_chg is not None else None)
    m2.metric("BSE Sensex", f"{sensex_val:,.2f}" if sensex_val else "N/A", f"{sensex_chg:+.2f}" if sensex_chg is not None else None)
    ch1, ch2 = st.columns(2)
    with ch1:
        st.caption("Nifty 50 — Last 1 Month")
        if nifty_hist is not None and not nifty_hist.empty:
            st.line_chart(nifty_hist["Close"])
    with ch2:
        st.caption("BSE Sensex — Last 1 Month")
        if sensex_hist is not None and not sensex_hist.empty:
            st.line_chart(sensex_hist["Close"])

with tab_qa:
    st.subheader("Self-Healing QA Workflow")
    c_url, c_api = st.columns(2)
    with c_url:
        target_url = st.text_input("TARGET_URL", value=os.getenv("TARGET_URL", "https://www.google.com/finance/"))
    with c_api:
        api_endpoint = st.text_input("API_ENDPOINT", value=os.getenv("API_ENDPOINT", "https://api.gold-api.com/price/XAU"))
    c_loc, c_ret = st.columns([3, 1])
    with c_loc:
        initial_locator = st.text_input("INITIAL_LOCATOR", value=os.getenv("INITIAL_LOCATOR", "h1"))
    with c_ret:
        max_retries = st.number_input("Max Retries", min_value=1, max_value=5, value=3)

    if st.button("🚀 Run Agentic Workflow", type="primary"):
        if not os.getenv("GEMINI_API_KEY"):
            st.error("GEMINI_API_KEY is missing in your .env file.")
        else:
            with st.spinner("Running Data Agent → QA Agent → Self-Healing Agent..."):
                app = build_graph()
                final_state = app.invoke({
                    "target_url": target_url, "api_endpoint": api_endpoint,
                    "fetched_data": None, "locator": initial_locator,
                    "test_status": "PENDING", "error_log": None, "dom_snapshot": None,
                    "retry_count": 0, "max_retries": int(max_retries),
                })
                generate_reports(final_state)
            status = final_state.get("test_status", "UNKNOWN")
            if status == "PASS":
                st.success(f"Workflow Completed — Status: {status}")
            else:
                st.error(f"Workflow Completed — Status: {status}")
            r1, r2 = st.columns(2)
            r1.metric("Final Status", status)
            r2.metric("Retries Used", final_state.get("retry_count", 0))
            st.code(final_state.get("locator", ""), language="css")
            dl1, dl2 = st.columns(2)
            if os.path.exists("logs/test_report.html"):
                with open("logs/test_report.html", "rb") as f:
                    dl1.download_button("Download HTML Report", f, file_name="test_report.html", mime="text/html", width="stretch")
            if os.path.exists("logs/test_report.md"):
                with open("logs/test_report.md", "rb") as f:
                    dl2.download_button("Download Markdown Report", f, file_name="test_report.md", mime="text/markdown", width="stretch")
            if os.path.exists("logs/screenshots/failure.png"):
                st.image("logs/screenshots/failure.png", caption="Captured before Self-Healing", width="stretch")