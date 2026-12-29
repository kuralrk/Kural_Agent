import os
import json
from datetime import datetime
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from src.state import AgentState

load_dotenv()

LOG_FILE = "logs/heal_history.json"


def save_heal_log(url: str, old_locator: str, new_locator: str, attempt: int):
    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "url": url,
        "old_locator": old_locator,
        "new_locator": new_locator,
        "attempt": attempt
    }

    history = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        except json.JSONDecodeError:
            history = []

    history.append(entry)

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"[Healer Agent] Saved healing record to {LOG_FILE}")


def heal_locator(state: AgentState) -> dict:
    current_retry = state.get("retry_count", 0)
    broken_locator = state["locator"]
    error_log = state.get("error_log", "")
    dom_snapshot = state.get("dom_snapshot", "")
    target_url = state["target_url"]

    print(f"[Healer Agent] Analyzing failure for locator: '{broken_locator}'...")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY")
    )

    prompt = (
        "You are a Self-Healing QA Automation Expert.\n"
        "A Playwright test failed with the following details:\n"
        f"- Broken CSS/XPath Locator: {broken_locator}\n"
        f"- Error Log: {error_log}\n\n"
        "Here is a snapshot of the page HTML DOM:\n"
        f"```html\n{dom_snapshot}\n```\n\n"
        "Task: Identify the most likely valid CSS selector in the HTML that represents the intended element.\n"
        "Return ONLY the raw CSS selector string with no explanations, quotes, or markdown formatting."
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    content = response.content

    if isinstance(content, list):
        raw_text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    else:
        raw_text = str(content)

    new_locator = raw_text.strip().replace("`", "").splitlines()[0].strip()
    next_retry = current_retry + 1

    print(f"[Healer Agent] Suggested healed locator: '{new_locator}'")
    save_heal_log(target_url, broken_locator, new_locator, next_retry)

    return {
        "locator": new_locator,
        "retry_count": next_retry
    }
