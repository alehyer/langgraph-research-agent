# Research Assistant Agent — Design Write-Up

## 1. Architecture Diagram

```mermaid
flowchart TD
    START([User Query]) --> P[planner_node]
    P -->|Valid query| R[researcher_node]
    P -->|Invalid / empty query| E[error_handler_node]
    R -->|Success: notes + sources| S[responder_node]
    R -->|Tool exception| E
    S --> END([Final Response + Citations])
    E --> END
```

## 2. Design Decisions and Trade-offs
- **Explicit 4-Node Separation:** Splitting `planner`, `researcher`, `responder`, and `error_handler` keeps responsibilities isolated, making each node easy to unit-test and swap out independently (e.g., replacing simulated tools with Tavily/SerpAPI or a vector DB).
- **Deterministic Routing Over Free-Form ReAct:** Using conditional edges (`route_after_planner`, `route_after_researcher`) guarantees predictable execution paths and prevents runaway tool-calling loops.
- **In-Memory Checkpointing (`MemorySaver`):** Enables instant multi-turn persistence by `thread_id` with zero external database setup. Trade-off: state resets when the process restarts.
- **Zero-API-Key Simulated Tools:** Ensures reviewers can execute the agent immediately out of the box while maintaining the exact tool-calling interface expected by LangGraph.

## 3. Challenge Faced & Solution
**Challenge:** Handling follow-up queries (e.g., *"Tell me more about it from internal docs"*) where the pronoun *"it"* loses meaning when passed verbatim to keyword-based tools.  
**Solution:** Using `Annotated[List[BaseMessage], add_messages]` in `ResearchState` alongside `MemorySaver`, `planner_node` inspects prior `HumanMessage` turns to enrich vague follow-ups with the previous topic before invoking `researcher_node`.

## 4. What I Would Improve With More Time
- Replace simulated tools with live web search (e.g., Tavily) and a real RAG vector store (e.g., pgvector or Qdrant) for internal documents.
- Swap `MemorySaver` for `PostgresSaver` for durable production persistence.
- Add an LLM-powered grader node with a bounded retry loop to re-query if retrieved context lacks relevance.
- Expose the compiled graph as a FastAPI streaming endpoint using Server-Sent Events (SSE).
