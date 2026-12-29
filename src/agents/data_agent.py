import os
import json
from datetime import datetime
import requests
from src.state import AgentState

def fetch_and_update_data(state: AgentState) -> dict:
    api_url = state.get("api_endpoint")
    print(f"[Data Agent] Fetching live data from: {api_url}")

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(api_url, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()

        os.makedirs("logs", exist_ok=True)
        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "api_endpoint": api_url,
            "data": data
        }
        with open("logs/latest_data.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

        print(f"[Data Agent] Live data fetched & saved to logs/latest_data.json")
        return {"fetched_data": data, "test_status": "PENDING"}
    except Exception as e:
        print(f"[Data Agent] API fetch failed: {e}")
        return {
            "fetched_data": None,
            "error_log": f"API Error: {str(e)}",
            "test_status": "FAIL"
        }
