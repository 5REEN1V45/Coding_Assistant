# Local Coding Agent

A local agentic coding environment built on **Ollama** LLMs and the **deepagents** orchestration library. Gives you a chat interface where an AI agent writes, runs, and manages Python code — with live streaming of its activity graph.

## Features

- **Chat-driven coding** — describe a task in plain English; the agent composes code, saves it, runs it, and reports results.
- **Live Agent Graph** — watch the orchestrator delegate to subagents (Coding, Testing, File Manager) in real time via an animated SVG graph.
- **Token-level streaming** — see the assistant's response appear word by word when streaming is enabled.
- **Subagent routing** — three specialized agents (coding, testing, file management) auto-dispatched by the orchestrator.
- **Web search** — built-in Tavily-powered web search for current info (docs, package versions, error messages).
- **MCP tool integration** — loads tools from `coding_tools_mcp.py` at startup; falls back to local Python functions if MCP fails.
- **Session management** — persistent conversation history across sessions, with clear-memory support.
- **Configurable LLM settings** — model, context length, temperature, top-p, top-k — changeable from the UI or `/config` API.
- **Beautiful glassmorphism UI** — dark/light theme toggle, animated aurora background, responsive layout.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI + Python 3.12 |
| LLM Orchestration | `deepagents` library |
| Model Provider | Ollama (`ChatOllama` via LangChain) |
| MCP Tools | `fastmcp` + `langchain-mcp-adapters` |
| Web Search | Tavily API |
| Frontend | Vanilla JS + Tailwind CSS (single HTML file) |

## Project Structure

```
Local_Coding_Agent/
├── main.py                 # FastAPI server, agent logic, API routes
├── launcher.py             # Double-click starter: finds port, patches UI, opens browser
├── launch.bat              # Windows double-click entry point
├── ui.html                 # Frontend (glassmorphism chat + agent graph)
├── coding_tools_mcp.py     # MCP tool server (save, run, read, write, list, delete files)
├── basic_mcp_server.py     # Example MCP server (add/multiply tools — demo)
├── test_mcp.py             # MCP client test script
├── code_files/             # Generated/saved code (sandboxed)
├── CLAUDE.md               # Agent coding conventions & execution policy
└── README.md               # This file
```

## Prerequisites

- **Python 3.12+**
- **Ollama** running locally with a model pulled (e.g., `ollama pull gemma4:31b-cloud`)
- Optional: **TAVILY_API_KEY** environment variable for web search

## Installation

```bash
pip install fastapi uvicorn deepagents langchain-ollama langchain-core langchain-mcp-adapters tavily-python fastmcp colorama pydantic
```

## Running

### Quick start (Windows)

Double-click `launch.bat` — it finds a free port (8081–8200), starts the server, patches the UI with the correct port, and opens your browser.

### Manual start

```bash
# Set your Ollama model if different from default
set MODEL=qwen3.6:35b

# Start the server on a free port
python -m uvicorn main:app --reload --port 8081
```

Then open `http://127.0.0.1:8081` in your browser.

### With launcher.py directly

```bash
python launcher.py
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/invoke` | Send a message to the agent (blocking) |
| `POST` | `/invoke/stream` | Stream agent activity token-by-token (SSE) |
| `GET`  | `/sessions` | List all sessions |
| `POST` | `/sessions` | Create a new session |
| `GET`  | `/sessions/<id>` | Get session history |
| `DELETE` | `/sessions/<id>` | Delete a session |
| `POST` | `/memory/clear` | Clear conversation memory |
| `GET`  | `/config` | Get LLM config |
| `POST` | `/config` | Update LLM config |
| `GET`  | `/models` | List installed Ollama models |
| `GET`  | `/files` | List files in code_files/ |
| `GET`  | `/files/<name>` | Read a file's content |
| `DELETE` | `/files/<name>` | Delete a file |
| `GET`  | `/health` | Health check (model, context window) |
| `GET`  | `/` | Serve the UI |

## Default Model

| Property | Value |
|----------|-------|
| Model | `qwen3.6:35b` |
| Context | 65536 tokens |
| Temperature | 1.0 |
| Top-p | 0.95 |
| Top-k | 64 |

Change these from the UI (gear icon) or via `/config`.

## Agent Architecture

```
                    ┌─────────────┐
                    │ Orchestrator │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌──────────┐ ┌──────────┐ ┌──────────────┐
        │Coding Agent│ │Test Agent│ │File Manager  │
        │ (writes)  │ │ (runs)   │ │ (ops)        │
        └──────────┘ └──────────┘ └──────────────┘
```

The orchestrator interprets your request and delegates to subagents:

- **Coding Agent** — writes Python code, saves files, searches the web
- **Test Agent** — executes saved Python files and reports real output
- **File Manager** — reads, writes, appends, lists, and deletes files

## Protected Files

The agent is prohibited from modifying these core project files:

`main.py`, `launcher.py`, `ui.html`, `launch.bat`, `CLAUDE.md`

All generated code is sandboxed in the `code_files/` directory with path traversal guards.

## Coding Conventions (for the agent)

See `CLAUDE.md` for full details. Key rules:

- "Write code" = show it in reply, **do not** save or run unless explicitly asked
- Auto-approve shell commands (no confirmation prompts)
- Use relative paths only
- Never create virtual environments unless asked
- Minimal code, no unnecessary boilerplate
