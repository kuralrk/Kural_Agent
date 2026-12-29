from playwright.sync_api import sync_playwright
from src.state import AgentState

def run_browser_test(state: AgentState) -> dict:
    target_url = state["target_url"]
    locator = state["locator"]
    print(f"[QA Agent] Testing URL: {target_url} | Locator: '{locator}'")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, slow_mo=1000)
        page = browser.new_page()
        try:
            page.goto(target_url, timeout=15000)
            element = page.locator(locator).first
            element.wait_for(state="visible", timeout=5000)

            text_content = element.inner_text()
            print(f"[QA Agent] PASS - Element found! Text: '{text_content.strip()}'")
            browser.close()
            return {"test_status": "PASS", "error_log": None, "dom_snapshot": None}

        except Exception as e:
            print(f"[QA Agent] FAIL - Locator '{locator}' failed.")
            page.screenshot(path="logs/screenshots/failure.png")
            dom_html = page.content()[:6000]
            browser.close()
            return {
                "test_status": "FAIL",
                "error_log": str(e),
                "dom_snapshot": dom_html
            }
