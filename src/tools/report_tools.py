import os
import json
from datetime import datetime

def generate_reports(final_state: dict):
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status = final_state.get("test_status", "UNKNOWN")
    target_url = final_state.get("target_url", "")
    final_locator = final_state.get("locator", "")
    retries = final_state.get("retry_count", 0)
    fetched_data = json.dumps(final_state.get("fetched_data"), indent=2)
    screenshot_exists = os.path.exists("logs/screenshots/failure.png")

    md_content = (
        "# Autonomous Agentic AI - Test Report\n\n"
        f"- **Timestamp:** {timestamp}\n"
        f"- **Status:** **{status}**\n"
        f"- **Target URL:** {target_url}\n"
        f"- **Final Locator:** `{final_locator}`\n"
        f"- **Self-Healing Retries Used:** {retries}\n\n"
        "## Fetched Live Data\n"
        "```json\n"
        f"{fetched_data}\n"
        "```\n"
    )
    if screenshot_exists:
        md_content += "\n## Failure Screenshot\n![Failure](screenshots/failure.png)\n"

    with open("logs/test_report.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    status_color = "#16a34a" if status == "PASS" else "#dc2626"
    img_html = (
        '<img src="screenshots/failure.png" style="max-width:600px;border:1px solid #ccc;" />'
        if screenshot_exists
        else "<p>No failure screenshot.</p>"
    )

    html_content = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Agentic AI Test Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; background: #f8fafc; color: #0f172a; }}
    .card {{ background: #fff; padding: 20px; border-radius: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); max-width: 800px; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 6px; color: #fff; background: {status_color}; font-weight: bold; }}
    pre {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px; overflow-x: auto; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Autonomous Agentic AI - Test Report</h1>
    <p><strong>Timestamp:</strong> {timestamp}</p>
    <p><strong>Status:</strong> <span class="badge">{status}</span></p>
    <p><strong>Target URL:</strong> {target_url}</p>
    <p><strong>Final Locator:</strong> <code>{final_locator}</code></p>
    <p><strong>Self-Healing Retries Used:</strong> {retries}</p>
    <h2>Fetched Live Data</h2>
    <pre>{fetched_data}</pre>
    <h2>Failure Screenshot</h2>
    {img_html}
  </div>
</body>
</html>
"""
    with open("logs/test_report.html", "w", encoding="utf-8") as f:
        f.write(html_content)

    print("[Report Generator] Saved logs/test_report.md and logs/test_report.html")
