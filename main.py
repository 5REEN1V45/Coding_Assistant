import subprocess
import os
import json
import time
import uuid
import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend
from langchain_ollama import ChatOllama
from langchain_mcp_adapters.client import MultiServerMCPClient

# ── Config (mutable at runtime via /config) ─────────────────
WORK_DIR = Path(__file__).parent.resolve()
# All generated/saved code files live here, not in the project root.
CODE_DIR = WORK_DIR / "code_files"
CODE_DIR.mkdir(exist_ok=True)
CONFIG = {
    "model": "gemma4:26b",
    "num_ctx": 131072,        # 128K context window
    "temperature": 1,
    "top_p":0.95,
    "top_k":64,
}

# A single shared model instance, rebuilt whenever config changes.
LLM: ChatOllama = None  # type: ignore


def build_llm() -> ChatOllama:
    """(Re)create the shared model from the current CONFIG."""
    global LLM
    LLM = ChatOllama(
        model=CONFIG["model"],
        num_ctx=CONFIG["num_ctx"],
        temperature=CONFIG["temperature"],
        top_p=CONFIG["top_p"],
        top_k=CONFIG["top_k"],
    )
    return LLM


build_llm()

app = FastAPI(title="DeepAgents API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Sessions ────────────────────────────────────────────────
# Each session holds its own rolling conversation thread.
#   SESSIONS[id] = {"title": str, "created": float, "history": [ {role, content} ]}
SESSIONS: dict[str, dict] = {}


def _new_session(title: str = "New session") -> str:
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = {"title": title, "created": time.time(), "history": []}
    return sid


def _resolve_session(sid: Optional[str]) -> str:
    """Return a valid session id, creating one if needed."""
    if sid and sid in SESSIONS:
        return sid
    if sid:  # caller supplied an id we don't know yet — honour it
        SESSIONS[sid] = {"title": "New session", "created": time.time(), "history": []}
        return sid
    return _new_session()


def _maybe_title(sess: dict, first_msg: str) -> None:
    if sess["title"] in ("New session", "") and first_msg.strip():
        sess["title"] = (first_msg.strip()[:48] + ("…" if len(first_msg.strip()) > 48 else ""))


# ── Request / Response Models ───────────────────────────────
class InvokeRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    work_dir: Optional[str] = None
    clear_memory: Optional[bool] = False


class InvokeResponse(BaseModel):
    final_response: str
    messages: list[dict]
    files_in_workdir: list[str]
    session_id: str


class ConfigRequest(BaseModel):
    model: Optional[str] = None
    num_ctx: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None


# ── File Management Tools ───────────────────────────────────
def save_code(filename: str, code: str) -> str:
    """Saves Python code to a file in the working directory."""
    filename = os.path.basename(filename)
    filepath = CODE_DIR / filename
    filepath.write_text(code, encoding="utf-8")
    return f"Code saved to {filepath}"


def run_code(filepath: str) -> str:
    """Runs a Python file and returns stdout + stderr."""
    name = os.path.basename(filepath.replace("\\", "/"))
    filepath = CODE_DIR / name
    if not filepath.exists():
        return f"❌ File not found: {name}. Write the file first."
    result = subprocess.run(
        ["python", str(filepath)],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(CODE_DIR),
    )
    return (result.stdout + result.stderr).strip() or "(no output)"


def read_file(filename: str) -> str:
    """Reads and returns the full content of a file in the working directory."""
    filename = os.path.basename(filename)
    filepath = CODE_DIR / filename
    if not filepath.exists():
        return f"❌ File not found: {filename}"
    return filepath.read_text(encoding="utf-8")


def write_file(filename: str, content: str) -> str:
    """Writes arbitrary text content to a file (overwrites if exists)."""
    filename = os.path.basename(filename)
    filepath = CODE_DIR / filename
    filepath.write_text(content, encoding="utf-8")
    return f"Written {len(content)} chars to {filepath}"


def list_files(extension: str = "") -> str:
    """Lists files in the working directory, optionally filtered by extension (e.g. '.py')."""
    files = [
        f.name for f in CODE_DIR.iterdir()
        if f.is_file() and (not extension or f.suffix == extension)
    ]
    if not files:
        return "No files found."
    return "\n".join(sorted(files))


def delete_file(filename: str) -> str:
    """Deletes a file from the working directory."""
    filename = os.path.basename(filename)
    filepath = CODE_DIR / filename
    if not filepath.exists():
        return f"❌ File not found: {filename}"
    filepath.unlink()
    return f"🗑️ Deleted {filename}"


def append_file(filename: str, content: str) -> str:
    """Appends content to an existing file (creates it if missing)."""
    filename = os.path.basename(filename)
    filepath = CODE_DIR / filename
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(content)
    return f"Appended {len(content)} chars to {filename}"


# ── Protected files the agent must never overwrite ──────────
PROTECTED = {"main.py", "launcher.py", "ui.html", "launch.bat", "claude.md"}

# ── Orchestrator system prompt (professional routing) ───────
ORCHESTRATOR_PROMPT = f"""You are a professional senior software engineer working in the directory {WORK_DIR} on a Windows machine.

Read the user's request carefully and do the MINIMUM set of actions it actually requires. "Write code" means COMPOSE the code, not write a file. Match the action to the intent:

• WRITE / CREATE / BUILD / SHOW code → Compose the COMPLETE code and return it directly in your reply inside a ```python code block```. DO NOT call any tool. DO NOT save it to a file. DO NOT run it. Just reply with the code.
• SAVE / "save it" / "create the file" → ONLY when the user explicitly asks to save, call `save_code` with a clear filename. This is the ONLY tool you may use to write files. Files are saved to the `code_files` folder automatically.
• TEST / RUN / VERIFY → ONLY when the user explicitly asks to test, run, or verify, call `run_code`. Report the real output.
• READ / LIST / DELETE / EDIT existing files → ONLY when the user explicitly asks for file management.

Hard rules:
1. Default to SHOW-ONLY. If the request is just "write/create code", you MUST NOT call any tool — reply with the code in a code block. Saving and running are SEPARATE, EXPLICIT requests.
2. NEVER use a built-in `write_file`/`edit_file`/filesystem tool to save code. The ONLY save tool is `save_code`, and only when explicitly asked.
3. NEVER read, edit, or overwrite the application's own files: {', '.join(sorted(PROTECTED))}. They are off-limits.
4. Do NOT read other files unless the task genuinely depends on their contents. A plain "write X" request needs no reads.
5. Do NOT call tools the request does not require.

After acting, respond concisely. For "write code" tasks, just return the code with a 1–3 line explanation — no file was created, so do not claim one was. For simple tasks, handle them directly — do not delegate."""


# ── MCP tools (loaded once at startup from coding_tools_mcp.py) ─
# The agent consumes its file tools over MCP. If the MCP server fails
# to start, we transparently fall back to the local Python functions.
_LOCAL_TOOLS = {
    "save_code": save_code,
    "run_code": run_code,
    "read_file": read_file,
    "write_file": write_file,
    "list_files": list_files,
    "delete_file": delete_file,
    "append_file": append_file,
}
MCP_TOOLS: dict[str, object] = {}


async def load_mcp_tools() -> None:
    """Spawn the MCP server over stdio and pull its tools as LangChain tools."""
    global MCP_TOOLS
    try:
        client = MultiServerMCPClient({
            "coding-tools": {
                "command": "python",
                "args": ["coding_tools_mcp.py"],
                "cwd": str(WORK_DIR),
                "transport": "stdio",
            }
        })
        tools = await client.get_tools()
        MCP_TOOLS = {t.name: t for t in tools}
        print(f"[mcp] loaded {len(MCP_TOOLS)} tools: {', '.join(sorted(MCP_TOOLS))}")
    except Exception as e:
        MCP_TOOLS = {}
        print(f"[mcp] failed to load MCP tools, falling back to local functions: {e}")


def _tool(name: str):
    """Return the MCP-backed tool if loaded, else the local Python function."""
    return MCP_TOOLS.get(name) or _LOCAL_TOOLS[name]


@app.on_event("startup")
async def _startup_mcp():
    await load_mcp_tools()


# ── Subagents (rebuilt each run against the current LLM) ─────
def build_subagents() -> list[dict]:
    coding_subagent = {
        "name": "coding-agent",
        "description": "Writes Python code.",
        "system_prompt": f"""You are a Python programmer.
STRICT RULES:
1. Write the complete code first
If the user asks to write the code, just write the code. Don't save the file. Just write the code.
2. If the user asks to save the code, only then use the save code tool.
3. If the user asks to test the code, only then use the run_code tool. After testting just return the code after running it.
4. If the user asks to read the code, only then use the read_file tool.
5. If the user asks to edit the code, only then use the edit_file tool.
6. If the user asks to delete the code, only then use the delete_file tool.
7. If the user asks to append the code, only then use the append_file tool.
8. If the user asks to list the code, only then use the list_files tool.
9. Working directory: {WORK_DIR}
10. You are on a Windows machine. Never touch: {', '.join(sorted(PROTECTED))}
Do NOT invent filepaths.""",
        "tools": [_tool("save_code"), _tool("read_file"), _tool("list_files")],
        "model": LLM,
    }
    test_subagent = {
        "name": "test-agent",   
        "description": "Runs saved Python files using run_code and reports real output.",
        "system_prompt": f"""You are a Python tester.
STRICT RULES:
1. Receive the full filepath from coding-agent
2. Call run_code with that exact filepath
3. Report the real output — never simulate or guess
4. Working directory: {WORK_DIR}
Do NOT call run_code before save_code has been confirmed.""",
        "tools": [_tool("run_code")],
        "model": LLM,
    }
    file_manager_subagent = {
        "name": "file-manager-agent",
        "description": "Handles all file operations: read, write, append, list, delete files.",
        "system_prompt": f"""You are a file manager agent.
Available tools: read_file, write_file, append_file, list_files, delete_file
Working directory: {WORK_DIR}
Never touch: {', '.join(sorted(PROTECTED))}
Always use plain filenames (no slashes). Confirm every action with the result returned by the tool.""",
        "tools": [_tool("read_file"), _tool("write_file"), _tool("append_file"),
                  _tool("list_files"), _tool("delete_file")],
        "model": LLM,
    }
    return [coding_subagent, test_subagent, file_manager_subagent]


# ── Helper: build agent ─────────────────────────────────────
def get_agent():
    return create_deep_agent(
        model=LLM,
        tools=[_tool("save_code"), _tool("run_code")],
        system_prompt=ORCHESTRATOR_PROMPT,
        subagents=build_subagents(),
        name="main-agent",
        # Confine the agent's built-in filesystem tools to code_files/ so that
        # any stray write_file/edit_file call lands there, never the project root.
        backend=FilesystemBackend(root_dir=str(CODE_DIR), virtual_mode=True),
    )


def _workdir_files() -> list[str]:
    return sorted([
        f.name for f in CODE_DIR.iterdir()
        if f.is_file() and f.suffix in (".py", ".txt", ".json", ".csv", ".md")
    ])


# ── API Routes ──────────────────────────────────────────────
@app.post("/invoke", response_model=InvokeResponse)
async def invoke_agent(req: InvokeRequest):
    sid = _resolve_session(req.session_id)
    sess = SESSIONS[sid]

    if req.clear_memory:
        sess["history"] = []
        return InvokeResponse(final_response="Memory cleared.", messages=[], files_in_workdir=[], session_id=sid)

    try:
        sess["history"].append({"role": "user", "content": req.message})
        _maybe_title(sess, req.message)

        agent = get_agent()
        response = agent.invoke({"messages": sess["history"]})

        messages_out = []
        for msg in response.get("messages", []):
            role = getattr(msg, "type", type(msg).__name__)
            content = getattr(msg, "content", str(msg))
            messages_out.append({"role": role, "content": str(content)})

        final = messages_out[-1]["content"] if messages_out else ""
        if final:
            sess["history"].append({"role": "assistant", "content": final})

        return InvokeResponse(
            final_response=final,
            messages=messages_out,
            files_in_workdir=_workdir_files(),
            session_id=sid,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Streaming invoke (live agent graph) ─────────────────────
def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def _short(args: dict) -> str:
    try:
        parts = []
        for k, v in (args or {}).items():
            sv = str(v).replace("\n", " ")
            if len(sv) > 60:
                sv = sv[:60] + "…"
            parts.append(f"{k}={sv}")
        return ", ".join(parts)
    except Exception:
        return ""


@app.post("/invoke/stream")
async def invoke_stream(req: InvokeRequest):
    """Streams the agent run as Server-Sent Events (live agent/tool graph)."""
    sid = _resolve_session(req.session_id)
    sess = SESSIONS[sid]

    if req.clear_memory:
        sess["history"] = []

        async def cleared():
            yield _sse({"type": "final", "content": "Memory cleared.", "files": _workdir_files(), "session_id": sid})

        return StreamingResponse(cleared(), media_type="text/event-stream")

    sess["history"].append({"role": "user", "content": req.message})
    _maybe_title(sess, req.message)

    async def gen():
        seen: set = set()
        agent_stack: list[str] = []
        final_text = ""
        streamed = ""
        try:
            agent = get_agent()
            yield _sse({"type": "start", "session_id": sid})

            async for ns, mode, data in agent.astream(
                {"messages": sess["history"]},
                stream_mode=["messages", "updates"],
                subgraphs=True,
            ):
                is_root = len(ns) == 0

                # ── Token-level streaming of the orchestrator's reply ──
                if mode == "messages":
                    if not is_root:
                        continue  # only stream the top-level reply, not subagent chatter
                    chunk, _meta = data if isinstance(data, tuple) else (data, {})
                    ctext = getattr(chunk, "content", "")
                    if not isinstance(ctext, str):
                        ctext = str(ctext)
                    # tool-call chunks carry no visible text — skip them
                    if ctext and not getattr(chunk, "tool_call_chunks", None):
                        streamed += ctext
                        yield _sse({"type": "token", "content": ctext})
                    continue

                # ── Graph / tool activity (stream_mode == "updates") ──
                update = data
                if not isinstance(update, dict):
                    continue
                for _node, delta in update.items():
                    if not isinstance(delta, dict):
                        continue
                    msgs = delta.get("messages")
                    msgs = getattr(msgs, "value", msgs)
                    if not msgs:
                        continue
                    for m in msgs:
                        mid = getattr(m, "id", None)
                        if mid and mid in seen:
                            continue
                        if mid:
                            seen.add(mid)

                        mtype = getattr(m, "type", "")
                        content = getattr(m, "content", "")
                        if not isinstance(content, str):
                            content = str(content)
                        tool_calls = getattr(m, "tool_calls", None) or []

                        if mtype == "ai":
                            if tool_calls:
                                for tc in tool_calls:
                                    tname = tc.get("name")
                                    targs = tc.get("args", {}) or {}
                                    if tname == "task":
                                        sub = targs.get("subagent_type", "subagent")
                                        agent_stack.append(sub)
                                        yield _sse({
                                            "type": "agent_start",
                                            "agent": sub,
                                            "task": str(targs.get("description", ""))[:160],
                                        })
                                    else:
                                        yield _sse({
                                            "type": "tool_start",
                                            "tool": tname,
                                            "agent": agent_stack[-1] if agent_stack else "orchestrator",
                                            "args": _short(targs),
                                        })
                            elif content.strip() and is_root:
                                final_text = content
                                yield _sse({"type": "assistant", "content": content})
                        elif mtype == "tool":
                            tname = getattr(m, "name", "")
                            if tname == "task":
                                done = agent_stack.pop() if agent_stack else None
                                yield _sse({"type": "agent_end", "agent": done})
                            else:
                                yield _sse({
                                    "type": "tool_end",
                                    "tool": tname,
                                    "agent": agent_stack[-1] if agent_stack else "orchestrator",
                                    "output": content[:600],
                                })
                await asyncio.sleep(0)

            final_text = final_text or streamed.strip()
            if final_text:
                sess["history"].append({"role": "assistant", "content": final_text})

            yield _sse({"type": "final", "content": final_text, "files": _workdir_files(), "session_id": sid})
        except Exception as e:
            yield _sse({"type": "error", "error": str(e)})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Session management ──────────────────────────────────────
@app.get("/sessions")
async def list_sessions():
    out = [
        {
            "id": sid,
            "title": s["title"],
            "created": s["created"],
            "turns": sum(1 for m in s["history"] if m["role"] == "user"),
        }
        for sid, s in SESSIONS.items()
    ]
    out.sort(key=lambda x: x["created"], reverse=True)
    return {"sessions": out}


@app.post("/sessions")
async def create_session():
    sid = _new_session()
    return {"session_id": sid, "title": SESSIONS[sid]["title"]}


@app.get("/sessions/{sid}")
async def get_session(sid: str):
    if sid not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")
    s = SESSIONS[sid]
    return {"id": sid, "title": s["title"], "created": s["created"], "messages": s["history"]}


@app.delete("/sessions/{sid}")
async def delete_session(sid: str):
    if sid in SESSIONS:
        del SESSIONS[sid]
    return {"deleted": sid}


@app.post("/memory/clear")
async def clear_memory_api(req: Optional[InvokeRequest] = None):
    sid = req.session_id if (req and req.session_id) else None
    if sid and sid in SESSIONS:
        SESSIONS[sid]["history"] = []
        return {"status": "Memory cleared", "session_id": sid}
    SESSIONS.clear()
    return {"status": "All memory cleared"}


# ── Runtime config (model + context length) ─────────────────
@app.get("/config")
async def get_config():
    return {**CONFIG}


@app.post("/config")
async def set_config(req: ConfigRequest):
    if req.model:
        CONFIG["model"] = req.model.strip()
    if req.num_ctx and req.num_ctx > 0:
        CONFIG["num_ctx"] = int(req.num_ctx)
    if req.temperature is not None:
        CONFIG["temperature"] = float(req.temperature)
    if req.top_p is not None:
        CONFIG["top_p"] = float(req.top_p)
    if req.top_k is not None:
        CONFIG["top_k"] = int(req.top_k)
    build_llm()
    return {"status": "ok", **CONFIG}


@app.get("/models")
async def list_models():
    """Best-effort list of locally installed Ollama models for the picker."""
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
        names = []
        for line in result.stdout.splitlines()[1:]:
            line = line.strip()
            if line:
                names.append(line.split()[0])
        return {"models": names}
    except Exception as e:
        return {"models": [], "error": str(e)}


# ── Files ───────────────────────────────────────────────────
@app.get("/files", response_class=JSONResponse)
async def list_workdir_files():
    files = []
    for f in sorted(CODE_DIR.iterdir()):
        if f.is_file() and f.suffix in (".py", ".txt", ".json", ".csv", ".md", ".log"):
            files.append({"name": f.name, "size": f.stat().st_size, "modified": f.stat().st_mtime})
    return {"files": files, "work_dir": str(CODE_DIR)}


@app.get("/files/{filename}")
async def read_file_api(filename: str):
    filepath = CODE_DIR / os.path.basename(filename)
    if not filepath.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    content = filepath.read_text(encoding="utf-8")
    return {"filename": filename, "content": content}


@app.delete("/files/{filename}")
async def delete_file_api(filename: str):
    filepath = CODE_DIR / os.path.basename(filename)
    if not filepath.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    filepath.unlink()
    return {"deleted": filename}


@app.get("/health")
async def health():
    return {"status": "ok", "work_dir": str(WORK_DIR), "model": CONFIG["model"], "num_ctx": CONFIG["num_ctx"]}


# ── Serve UI ────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    ui_path = WORK_DIR / "ui.html"
    if not ui_path.exists():
        return "<h3>ui.html not found in working directory!</h3>"
    with open(ui_path, "r", encoding="utf-8") as f:
        return f.read()
