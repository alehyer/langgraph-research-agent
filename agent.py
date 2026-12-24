"""
Research Assistant Agent built with LangGraph.

Features:
- 4 distinct nodes: planner -> researcher -> (conditional) -> responder / error_handler
- 2 tools: simulated web search & local knowledge-base document retrieval
- Multi-turn conversation state persistence via LangGraph MemorySaver checkpointer
- Source citations attached to every answer
- Graceful error handling for malformed queries, unknown topics, or tool failures
"""

from typing import Annotated, Dict, List, Literal, TypedDict
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages


# ---------------------------------------------------------------------------
# 1. State Definition
# ---------------------------------------------------------------------------
class ResearchState(TypedDict):
    """Shared state passed between all nodes in the LangGraph workflow."""
    messages: Annotated[List[BaseMessage], add_messages]  # Full chat history (persisted)
    query: str                                            # Latest user query
    sub_questions: List[str]                              # Planned research sub-questions
    tool_to_use: str                                      # "web_search" | "doc_retrieval" | "both" | "error"
    research_notes: List[str]                             # Collected snippets from tools
    sources: List[str]                                    # Citations for the final response
    error: str                                            # Error message if a failure occurs
    retry_count: int                                      # Loop guard to prevent infinite retries


# ---------------------------------------------------------------------------
# 2. Tools (Simulated External APIs / Knowledge Base)
# ---------------------------------------------------------------------------
LOCAL_DOCUMENTS: Dict[str, Dict[str, str]] = {
    "langgraph": {
        "title": "Internal Guide: LangGraph Architecture",
        "source": "doc://internal/langgraph-guide-v2.pdf",
        "content": (
            "LangGraph models AI workflows as stateful directed graphs. "
            "Each node receives and returns partial state updates, conditional edges "
            "enable dynamic routing (such as loops or fallbacks), and checkpointers "
            "like MemorySaver or PostgresSaver persist state across conversation turns."
        ),
    },
    "erp": {
        "title": "Manufacturing AI Whitepaper: ERP/WMS/MES Automation",
        "source": "doc://internal/manufacturing-ai-2026.pdf",
        "content": (
            "Autonomous agents integrated with ERP, WMS, and MES systems reduce manual "
            "data reconciliation by automating inventory checks, purchase order drafts, "
            "and production scheduling exceptions."
        ),
    },
}

WEB_INDEX: Dict[str, List[Dict[str, str]]] = {
    "langgraph": [
        {
            "title": "LangGraph Official Documentation",
            "url": "https://langchain-ai.github.io/langgraph/",
            "snippet": (
                "LangGraph is a low-level orchestration framework for building controllable, "
                "long-running, stateful multi-agent workflows with built-in persistence."
            ),
        }
    ],
    "agent": [
        {
            "title": "Building Effective AI Agents (Engineering Best Practices)",
            "url": "https://www.anthropic.com/research/building-effective-agents",
            "snippet": (
                "Successful agentic systems favor simple, composable patterns: clear state "
                "schemas, deterministic routing where possible, and explicit error recovery."
            ),
        }
    ],
    "erp": [
        {
            "title": "AI in Modern Manufacturing Operations",
            "url": "https://example.com/research/ai-manufacturing-erp",
            "snippet": (
                "Combining LLMs with ERP/WMS telemetry allows proactive bottleneck detection "
                "and autonomous routine task execution."
            ),
        }
    ],
}


def tool_web_search(query: str) -> List[Dict[str, str]]:
    """Simulates a web search tool. Raises RuntimeError if query triggers a test error."""
    q_lower = query.lower()
    if "trigger_error" in q_lower or "fail" in q_lower:
        raise RuntimeError("Simulated upstream web search timeout (HTTP 504).")

    results: List[Dict[str, str]] = []
    for keyword, entries in WEB_INDEX.items():
        if keyword in q_lower:
            results.extend(entries)
    return results


def tool_doc_retrieval(query: str) -> List[Dict[str, str]]:
    """Retrieves relevant internal documents from the local knowledge base."""
    q_lower = query.lower()
    results: List[Dict[str, str]] = []
    for keyword, doc in LOCAL_DOCUMENTS.items():
        if keyword in q_lower:
            results.append(doc)
    return results


# ---------------------------------------------------------------------------
# 3. Graph Nodes
# ---------------------------------------------------------------------------
def planner_node(state: ResearchState) -> Dict:
    """
    Analyzes the user's latest query (and prior context if follow-up),
    validates input, decomposes it into sub-questions, and picks tools.
    """
    query = state["query"].strip()
    if not query or len(query) < 3:
        return {
            "tool_to_use": "error",
            "error": "Query is too short or empty. Please provide a research topic (at least 3 characters).",
        }

    q_lower = query.lower()

    # Follow-up awareness: check if user is referencing the previous turn
    prior_user_msgs = [m.content for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    context_note = ""
    if any(word in q_lower for word in ["it", "that", "more", "summarize", "follow up"]) and len(prior_user_msgs) > 1:
        previous_topic = prior_user_msgs[-2]
        query = f"{previous_topic} — follow-up: {query}"
        context_note = " (enriched with prior turn context)"

    # Decide which tool(s) to route to
    if "internal" in q_lower or "doc" in q_lower or "pdf" in q_lower:
        tool_choice = "doc_retrieval"
    elif "web" in q_lower or "online" in q_lower:
        tool_choice = "web_search"
    else:
        tool_choice = "both"

    sub_questions = [
        f"Core concepts and definitions related to: {query}",
        f"Key evidence and sources{context_note}",
    ]

    return {
        "query": query,
        "sub_questions": sub_questions,
        "tool_to_use": tool_choice,
        "research_notes": [],
        "sources": [],
        "error": "",
    }


def researcher_node(state: ResearchState) -> Dict:
    """
    Executes the selected tool(s), aggregates notes and citations,
    and catches tool exceptions gracefully so the graph never crashes.
    """
    query = state["query"]
    tool_choice = state["tool_to_use"]
    notes: List[str] = []
    sources: List[str] = []
    retries = state.get("retry_count", 0)

    try:
        if tool_choice in ("web_search", "both"):
            web_hits = tool_web_search(query)
            for hit in web_hits:
                notes.append(f"[Web] {hit['title']}: {hit['snippet']}")
                sources.append(hit["url"])

        if tool_choice in ("doc_retrieval", "both"):
            doc_hits = tool_doc_retrieval(query)
            for doc in doc_hits:
                notes.append(f"[Internal Doc] {doc['title']}: {doc['content']}")
                sources.append(doc["source"])

        return {
            "research_notes": notes,
            "sources": list(dict.fromkeys(sources)),  # Deduplicate while preserving order
            "error": "",
        }
    except Exception as exc:
        return {
            "error": str(exc),
            "retry_count": retries + 1,
        }


def error_handler_node(state: ResearchState) -> Dict:
    """Returns a clear, graceful recovery message instead of an unhandled traceback."""
    err_msg = state.get("error") or "Unknown error occurred during research."
    reply = (
        f"I couldn't complete that research step due to an issue: **{err_msg}**\n\n"
        "Try rephrasing your topic (for example: *'Explain LangGraph state management'* "
        "or *'How does AI automate ERP and WMS?'*)."
    )
    return {
        "messages": [AIMessage(content=reply)],
        "error": "",
    }


def responder_node(state: ResearchState) -> Dict:
    """Synthesizes collected research notes and sources into a structured final answer."""
    notes = state.get("research_notes", [])
    sources = state.get("sources", [])

    if not notes:
        reply = (
            f"I searched for **\"{state['query']}\"** across the available tools, "
            "but didn't find exact matching documents yet.\n\n"
            "Try asking about **LangGraph**, **AI agents**, or **ERP/WMS/MES automation**."
        )
    else:
        findings = "\n".join(f"- {note}" for note in notes)
        citations = "\n".join(f"{idx}. {src}" for idx, src in enumerate(sources, start=1))
        reply = (
            f"### Research Summary: {state['query']}\n\n"
            f"**Planned Sub-Questions:**\n"
            + "\n".join(f"- {sq}" for sq in state.get("sub_questions", []))
            + f"\n\n**Key Findings:**\n{findings}\n\n"
            f"**Sources:**\n{citations}"
        )

    return {"messages": [AIMessage(content=reply)]}


# ---------------------------------------------------------------------------
# 4. Conditional Routing Functions
# ---------------------------------------------------------------------------
def route_after_planner(state: ResearchState) -> Literal["researcher", "error_handler"]:
    """Routes invalid queries directly to error_handler; valid ones to researcher."""
    if state.get("tool_to_use") == "error" or state.get("error"):
        return "error_handler"
    return "researcher"


def route_after_researcher(state: ResearchState) -> Literal["responder", "error_handler"]:
    """Routes failed tool calls to error_handler; successful ones to responder."""
    if state.get("error"):
        return "error_handler"
    return "responder"


# ---------------------------------------------------------------------------
# 5. Graph Construction & Checkpointing
# ---------------------------------------------------------------------------
def build_agent():
    """Compiles the LangGraph StateGraph with an in-memory checkpointer."""
    workflow = StateGraph(ResearchState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("responder", responder_node)
    workflow.add_node("error_handler", error_handler_node)

    workflow.set_entry_point("planner")

    workflow.add_conditional_edges(
        "planner",
        route_after_planner,
        {"researcher": "researcher", "error_handler": "error_handler"},
    )
    workflow.add_conditional_edges(
        "researcher",
        route_after_researcher,
        {"responder": "responder", "error_handler": "error_handler"},
    )

    workflow.add_edge("responder", END)
    workflow.add_edge("error_handler", END)

    # Enables state persistence across multiple turns for a given thread_id
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# 6. Interactive CLI Demo
# ---------------------------------------------------------------------------
def run_demo():
    agent = build_agent()
    config = {"configurable": {"thread_id": "demo-session-1"}}

    print("=" * 60)
    print("LangGraph Research Assistant Agent (type 'exit' to quit)")
    print("Sample queries:")
    print("  1. How does LangGraph manage state?")
    print("  2. Tell me more about it from internal docs")
    print("  3. How does AI automate ERP and WMS?")
    print("  4. trigger_error   (demonstrates graceful error handling)")
    print("=" * 60)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        initial_input = {
            "messages": [HumanMessage(content=user_input)],
            "query": user_input,
            "retry_count": 0,
        }

        result = agent.invoke(initial_input, config=config)
        last_message = result["messages"][-1].content
        print(f"\nAgent:\n{last_message}")

        # Show persisted turn count to verify state continuity
        turn_count = len([m for m in result["messages"] if isinstance(m, HumanMessage)])
        print(f"\n[Session state: {turn_count} user turn(s) persisted in thread]")


if __name__ == "__main__":
    run_demo()
