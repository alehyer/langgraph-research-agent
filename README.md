# LangGraph Research Assistant Agent

A stateful, multi-turn Research Assistant built with **LangGraph** featuring planning, dual tool execution (simulated web search + internal document retrieval), conditional routing, source citations, and graceful error handling.

## Setup Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/alehyer/langgraph-research-agent
   cd langgraph-research-agent
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run the interactive CLI demo:
   ```bash
   python agent.py
   ```

## Demo Scenarios to Try
- **Multi-step query:** `How does LangGraph manage state?`
- **Multi-turn follow-up (state persistence):** `Tell me more about it from internal docs`
- **Domain query:** `How does AI automate ERP and WMS?`
- **Graceful error handling:** `trigger_error` (or an empty input)
