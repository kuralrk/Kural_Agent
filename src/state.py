from typing import TypedDict, Optional, Dict, Any

class AgentState(TypedDict):
    target_url: str
    api_endpoint: str
    fetched_data: Optional[Dict[str, Any]]
    locator: str
    test_status: str
    error_log: Optional[str]
    dom_snapshot: Optional[str]
    retry_count: int
    max_retries: int
