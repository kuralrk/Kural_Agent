import os
import re
import subprocess
import urllib.request
import urllib.parse
from datetime import datetime
from playwright.sync_api import sync_playwright
from google import genai

APP_URL = "https://kuralagent-ahvcw6nu3whu8hzdftqcnk.streamlit.app"
EXPECTED_22K_1G = (11500, 11800)
EXPECTED_22K_8G = (92000, 94400)

def send_telegram_alert(message):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("ℹ️ Telegram secrets not set — skipping alert.")
        return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": message}).encode()
        urllib.request.urlopen(url, data=data, timeout=10)
        print("📲 Telegram alert sent!")
    except Exception as e:
        print(f"⚠️ Telegram alert failed: {e}")

def check_ui():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(APP_URL, timeout=30000)
        page.wait_for_timeout(6000)
        page.screenshot(path="ui_check.png", full_page=True)
        body_text = page.inner_text("body")
        browser.close()

    if "Could not fetch live gold price" in body_text:
        return {"status": "FAIL", "issue": "Fetch error banner displayed on UI", "prices": []}

    raw_prices = re.findall(r"₹\s*([\d,]+(?:\.\d{1,2})?)", body_text)
    prices = [float(x.replace(",", "")) for x in raw_prices]
    if not prices:
        return {"status": "FAIL", "issue": "No gold prices rendered on UI", "prices": []}

    ok_1g = any(EXPECTED_22K_1G[0] <= v <= EXPECTED_22K_1G[1] for v in prices)
    ok_8g = any(EXPECTED_22K_8G[0] <= v <= EXPECTED_22K_8G[1] for v in prices)
    if not (ok_1g and ok_8g):
        return {
            "status": "FAIL",
            "issue": f"Expected 22K 1g in {EXPECTED_22K_1G} & 8g in {EXPECTED_22K_8G}, found: {prices[:10]}",
            "prices": prices[:10],
        }
    return {"status": "PASS", "issue": None, "prices": prices[:6]}

def diagnose_with_gemini(issue_desc):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "GEMINI_API_KEY not set — skipping LLM diagnosis."
    with open("app.py", "r", encoding="utf-8") as f:
        code_snippet = f.read()[:25000]
    client = genai.Client(api_key=api_key)
    prompt = f"""You are an autonomous QA & Python self-healing engineer.
UI Issue Detected on {APP_URL}:
{issue_desc}

Relevant app.py code:
{code_snippet}

Briefly explain:
1. Likely root cause
2. Exact small code fix needed in app.py
"""
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return resp.text

def safe_git_branch_commit(report_text):
    branch = f"auto-fix/qa-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    try:
        subprocess.run(["git", "checkout", "-b", branch], check=True)
        with open("self_heal_report.txt", "w", encoding="utf-8") as f:
            f.write(report_text)
        subprocess.run(["git", "add", "self_heal_report.txt"], check=True)
        subprocess.run(["git", "commit", "-m", "Auto-QA: add Gemini self-heal diagnosis report"], check=True)
        subprocess.run(["git", "push", "-u", "origin", branch], check=True)
        return branch
    except Exception as e:
        print(f"⚠️ Git branch step skipped: {e}")
        return None

def run_self_healing_agent():
    print("\n--- Running Autonomous QA & Self-Healing Agent ---")
    result = check_ui()
    if result["status"] == "PASS":
        msg = f"✅ Kural Agent QA PASSED\nVerified sample prices: {result['prices']}\n{APP_URL}"
        print(msg)
        send_telegram_alert(msg)
        return

    print(f"❌ Issue detected: {result['issue']}")
    diagnosis = diagnose_with_gemini(result["issue"])
    report = f"Issue: {result['issue']}\n\nDiagnosis:\n{diagnosis}\n"
    branch = safe_git_branch_commit(report)
    alert_msg = f"❌ Kural Agent QA FAILED\nIssue: {result['issue']}\nBranch: {branch or 'local only'}\n\nDiagnosis:\n{diagnosis[:300]}"
    send_telegram_alert(alert_msg)

if __name__ == "__main__":
    run_self_healing_agent()


