from langgraph.graph import StateGraph, END
from src.state import AgentState
from src.agents.data_agent import fetch_and_update_data
from src.agents.qa_agent import run_browser_test
from src.agents.healer_agent import heal_locator

def decide_next_step(state: AgentState) -> str:
    """
    Conditional Edge that decides the next step based on the QA test result.
    """
    if state["test_status"] == "PASS":
        print(" QA test passed! Workflow ending.")
        return "end"
    
    if state["retry_count"] >= state["max_retries"]:
        print(" Max self-healing retries reached. Manual review required.")
        return "end"
    
    print(f" Test failed. Routing to Self-Healing agent... (Attempt {state['retry_count'] + 1}/{state['max_retries']})")
    return "heal"

def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("data_agent", fetch_and_update_data)
    workflow.add_node("qa_agent", run_browser_test)
    workflow.add_node("healer_agent", heal_locator)

    workflow.set_entry_point("data_agent")
    workflow.add_edge("data_agent", "qa_agent")

    workflow.add_conditional_edges(
        "qa_agent",
        decide_next_step,
        {
            "heal": "healer_agent",
            "end": END
        }
    )

    workflow.add_edge("healer_agent", "qa_agent")

    return workflow.compile()
