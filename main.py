import asyncio
import json
import logging
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, field_validator

from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.tools import StructuredTool
from langchain_ollama import ChatOllama
from langchain_mcp_adapters.client import MultiServerMCPClient
from tavily import TavilyClient

# ── Constants ───────────────────────────────────────────────
APP_NAME = "DeepAgents API"
APP_VERSION = "2.1.0"
DEFAULT_MODEL = "qwen3.6:35b"

# Session limits
MAX_SESSIONS = 50
MAX_TITLE_LENGTH = 48
MAX_MESSAGE_LENGTH = 10_000
SESSION_ID_LEN = 12

# UI / streaming
MAX_SSE_TOOL_OUTPUT = 600      # chars truncated for tool output in SSE
MAX_SSE_TASK_DESC = 160         # chars truncated for task description in SSE
MAX_SSE_ARG_DISPLAY = 60        # chars truncated for tool args display
STREAM_FLUSH_INTERVAL = 0.0     # asyncio.sleep(0) between events

# Code execution
RUN_TIMEOUT_SECONDS = 30        # subprocess timeout per file
MIN_NUM_CTX = 4096              # minimum context window

# Web search
DEFAULT_WEB_SEARCH_RESULTS = 5
MAX_WEB_SEARCH_RESULTS = 10
WEB_SEARCH_SNIPPET_CHARS = 300

# Config validation ranges
TEMP_MIN, TEMP_MAX = 0.0, 2.0
TOP_P_MIN, TOP_P_MAX = 0.0, 1.0
TOP_K_MIN = 1
FILE_EXTENSIONS = {".py", ".txt", ".json", ".csv", ".md", ".log"}
CODE_EXTENSIONS = {".py", ".txt", ".json", ".csv", ".md"}

# Protected project files the agent must never touch
PROTECTED_FILES = frozenset(["main.py", "launcher.py", "ui.html", "launch.bat", "CLAUDE.md"])

# ── Directories ─────────────────────────────────────────────
WORK_DIR = Path(__file__).parent.resolve()
CODE_DIR = WORK_DIR / "code_files"
CODE_DIR.mkdir(exist_ok=True)

# ── Logging ─────────────────────────────────────────────────
_logger = logging.getLogger(APP_NAME.lower().replace(" ", "_"))
_logger.setLevel(logging.INFO)
if not _logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(levelname)s] %(name)s: %(message)s")

    try:
        import colorama
        colorama.init()
        _LEVEL_COLORS = {
            "DEBUG": "\033[36m",   # cyan
            "INFO": "\033[32m",    # green
            "WARNING": "\033[33m", # yellow
            "ERROR": "\033[31m",   # red
        }

        class _ColorFormatter(logging.Formatter):
            def format(self, record):
                lvl = _LEVEL_COLORS.get(record.levelname, "")
                msg = super().format(record)
                return f"{lvl}{msg}\033[0m"

        handler.setFormatter(_ColorFormatter(formatter._fmt))  # pass the raw format string
    except (ImportError, AttributeError):
        handler.setFormatter(formatter)

    _logger.addHandler(handler)


# ── Validation helpers ──────────────────────────────────────
def _validate_code_path(filename: str, mode: str = "file") -> Path:
    """Ensure a filename resolves within CODE_DIR. Returns the absolute path.

    Raises FileNotFoundError on escape attempt (403 Forbidden).
    """
    safe = Path(os.path.abspath(os.path.join(CODE_DIR, os.path.basename(filename))))
    real_code = Path(os.path.abspath(str(CODE_DIR)))
    if safe.parent != real_code:
        _logger.warning("Path escape blocked: %s", filename)
        raise FileNotFoundError(f"Access denied: path escapes code_files/")
    if mode == "dir" and not safe.is_dir():
        safe.mkdir(exist_ok=True)
    return safe


def _sanitize_filename(filename: str) -> str:
    """Strip any path component from a filename to prevent traversal."""
    return os.path.basename(filename)


# ── Config Manager (validated, immutable snapshot on change) ─
class AppConfig(BaseModel):
    model: str = DEFAULT_MODEL
    num_ctx: int = 65536
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64

    class Config:
        validate_assignment = True

    @field_validator("model")
    @classmethod
    def _strip_model(cls, v: str) -> str:
        return v.strip()

    @field_validator("num_ctx")
    @classmethod
    def _ctx_align(cls, v: int) -> int:
        if v < MIN_NUM_CTX:
            raise ValueError(f"context must be >= {MIN_NUM_CTX}")
        return v

    @field_validator("temperature")
    @classmethod
    def _temp_range(cls, v: float) -> float:
        if not (TEMP_MIN <= v <= TEMP_MAX):
            raise ValueError(f"temperature must be in [{TEMP_MIN}, {TEMP_MAX}]")
        return v

    @field_validator("top_p")
    @classmethod
    def _top_p_range(cls, v: float) -> float:
        if not (TOP_P_MIN <= v <= TOP_P_MAX):
            raise ValueError(f"top_p must be in [{TOP_P_MIN}, {TOP_P_MAX}]")
        return v

    @field_validator("top_k")
    @classmethod
    def _top_k_min(cls, v: int) -> int:
        if v < TOP_K_MIN:
            raise ValueError(f"top_k must be >= {TOP_K_MIN}")
        return v


class ConfigManager:
    """Thread-safe config that rebuilds the LLM whenever values change."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._cfg = AppConfig(**globals()["CONFIG"].model_dump())

    @property
    def model(self): return self._cfg.model
    @property
    def num_ctx(self): return self._cfg.num_ctx
    @property
    def temperature(self): return self._cfg.temperature
    @property
    def top_p(self): return self._cfg.top_p
    @property
    def top_k(self): return self._cfg.top_k

    async def update(self, **kwargs) -> dict:
        async with self._lock:
            for k, v in kwargs.items():
                if v is not None and hasattr(self._cfg, k):
                    setattr(self._cfg, k, v)
            rebuild_llm(self._cfg.model, self._cfg.num_ctx,
                        self._cfg.temperature, self._cfg.top_p, self._cfg.top_k)
            _logger.info("Config updated: %s", {k: getattr(self._cfg, k) for k in kwargs})
            return self.dict

    @property
    def dict(self) -> dict:
        return {
            "model": self._cfg.model,
            "num_ctx": self._cfg.num_ctx,
            "temperature": self._cfg.temperature,
            "top_p": self._cfg.top_p,
            "top_k": self._cfg.top_k,
        }


# ── Global state ────────────────────────────────────────────
CONFIG = AppConfig()  # initial snapshot (used by build_llm below)

LLM: ChatOllama | None = None       # shared model instance
MCP_TOOLS: dict[str, object] = {}   # loaded at startup

TAVILY_CLIENT = TavilyClient(api_key=os.environ["TAVILY_API_KEY"]) if os.environ.get("TAVILY_API_KEY") else None

SESSIONS: dict[str, dict] = {}      # session_id -> {title, created, history, lock}
AGENT_CACHE: dict[str, object] = {} # session_id -> agent (rebuilt on config change)

# Map raw subagent_type strings from deep agents → UI graph node names
_AGENT_TYPE_MAP: dict[str, str] = {
    "general-purpose": "coding-agent",
    "explore": "test-agent",
    "claude-code-guide": "file-manager-agent",
    "deep-research": "test-agent",
    "plan": "coding-agent",
    "security-review": "test-agent",
    "code-reviewer": "test-agent",
}


def _infer_agent(raw_type: str) -> str:
    """Normalize a deep agents subagent_type to a UI node name."""
    r = raw_type.lower().strip()
    if r in _AGENT_TYPE_MAP:
        return _AGENT_TYPE_MAP[r]
    # Fuzzy fallback
    for keyword, target in [("review", "test-agent"), ("file", "file-manager-agent"),
                            ("explore", "test-agent"), ("search", "file-manager-agent"),
                            ("code", "coding-agent")]:
        if keyword in r:
            return target
    return "coding-agent"  # safe default

# ── Session helpers ─────────────────────────────────────────
def _new_session(title: str = "New session") -> str:
    sid = uuid.uuid4().hex[:SESSION_ID_LEN]
    SESSIONS[sid] = {
        "title": title,
        "created": time.time(),
        "history": [],
        "lock": asyncio.Lock(),
    }
    return sid


async def _resolve_session(sid: Optional[str]) -> str:
    """Return a valid session id. Creates one if missing — unless a known sid was given."""
    if sid and sid in SESSIONS:
        return sid
    if sid:
        # Caller gave an ID we don't track; create it silently.
        # Session management is best-effort for now — the UI supplies its own IDs.
        _logger.warning("Unknown session id requested (will be created): %s", sid)
        return _new_session(title="New session")
    return _new_session()


def _make_title(msg: str) -> str:
    t = msg.strip()[:MAX_TITLE_LENGTH]
    if len(msg.strip()) > MAX_TITLE_LENGTH:
        t += "…"
    # Ensure non-ASCII chars don't break display width — best effort truncation.
    try:
        return t.encode("cp1252", errors="ignore").decode("cp1252")
    except Exception:
        return t


async def _rebuild_or_get_agent(sid: str):
    """Return a cached agent for the session, or build one."""
    if sid not in AGENT_CACHE:
        AGENT_CACHE[sid] = _build_agent()
    return AGENT_CACHE[sid]


# ── LLM builder (called by ConfigManager + initial load) ───
def rebuild_llm(model: str, num_ctx: int, temperature: float, top_p: float, top_k: int):
    global LLM
    LLM = ChatOllama(
        model=model, num_ctx=num_ctx,
        temperature=temperature, top_p=top_p, top_k=top_k,
    )
    globals()["CONFIG"] = AppConfig(model=model, num_ctx=num_ctx,
                                     temperature=temperature, top_p=top_p, top_k=top_k)
    _logger.info("LLM rebuilt: %s ctx=%d", model, num_ctx)


def build_llm():
    rebuild_llm(
        CONFIG.model, CONFIG.num_ctx, CONFIG.temperature,
        CONFIG.top_p, CONFIG.top_k,
    )

build_llm()


# ── Local file tools (MCP fallback) ────────────────────────
def _local_save_code(filename: str, code: str) -> str:
    safe = _validate_code_path(filename)
    safe.write_text(code, encoding="utf-8")
    return f"Code saved to {safe}"

def _local_run_code(filepath: str) -> str:
    name = _sanitize_filename(filepath)
    safe = CODE_DIR / name
    if not safe.exists():
        return f"❌ File not found: {name}. Write the file first."
    result = subprocess.run(
        ["python", str(safe)], capture_output=True, text=True,
        timeout=RUN_TIMEOUT_SECONDS, cwd=str(CODE_DIR),
    )
    out = (result.stdout + result.stderr).strip()
    return out if out else "(no output)"

def _local_read_file(filename: str) -> str:
    safe = _validate_code_path(filename)
    return safe.read_text(encoding="utf-8")

def _local_write_file(filename: str, content: str) -> str:
    safe = _validate_code_path(filename)
    safe.write_text(content, encoding="utf-8")
    return f"Written {len(content)} chars to {safe.name}"

def _local_list_files(extension: str = "") -> str:
    ext = extension if extension.startswith(".") else f".{extension}"
    files = sorted(f.name for f in CODE_DIR.iterdir() if f.is_file() and (not ext or f.suffix == ext))
    return "\n".join(files) if files else "No files found."

def _local_delete_file(filename: str) -> str:
    safe = _validate_code_path(filename)
    safe.unlink()
    return f"\U0001f5d1️ Deleted {safe.name}"

def _local_append_file(filename: str, content: str) -> str:
    safe = _validate_code_path(filename)
    with open(safe, "a", encoding="utf-8") as fh:
        fh.write(content)
    return f"Appended {len(content)} chars to {safe.name}"

def _local_web_search(query: str, max_results: int = DEFAULT_WEB_SEARCH_RESULTS) -> str:
    if TAVILY_CLIENT is None:
        return "Web search unavailable: TAVILY_API_KEY is not set."
    try:
        n = max(1, min(int(max_results), MAX_WEB_SEARCH_RESULTS))
    except (TypeError, ValueError):
        n = DEFAULT_WEB_SEARCH_RESULTS
    result = TAVILY_CLIENT.search(query=query, max_results=n)
    hits = result.get("results", [])
    if not hits:
        return "No results found."
    lines = []
    for i, h in enumerate(hits, 1):
        snippet = (h.get("content") or "").strip().replace("\n", " ")[:WEB_SEARCH_SNIPPET_CHARS]
        lines.append(f"{i}. {h.get('title', '')}\n   {h.get('url', '')}\n   {snippet}")
    return "\n".join(lines)


_LOCAL_TOOLS = {
    "save_code": StructuredTool.from_function(func=_local_save_code, name="save_code", description="Save Python code to a file"),
    "run_code": StructuredTool.from_function(func=_local_run_code, name="run_code", description="Run a saved Python file and return output"),
    "read_file": StructuredTool.from_function(func=_local_read_file, name="read_file", description="Read contents of a file"),
    "write_file": StructuredTool.from_function(func=_local_write_file, name="write_file", description="Write content to a file"),
    "list_files": StructuredTool.from_function(func=_local_list_files, name="list_files", description="List files in the working directory"),
    "delete_file": StructuredTool.from_function(func=_local_delete_file, name="delete_file", description="Delete a file"),
    "append_file": StructuredTool.from_function(func=_local_append_file, name="append_file", description="Append content to a file"),
    "web_search": StructuredTool.from_function(func=_local_web_search, name="web_search", description="Search the web for current information (docs, package versions, error messages, news). Returns titles, URLs, and snippets."),
}


def _tool(name: str):
    """Return the MCP-backed tool if loaded, else the local Python function."""
    return MCP_TOOLS.get(name) or _LOCAL_TOOLS[name]


# ── Protected files ─────────────────────────────────────────
_PROTECTED_STR = ", ".join(sorted(PROTECTED_FILES))

# ── Orchestrator system prompt ──────────────────────────────
ORCHESTRATOR_PROMPT = f"""You are a professional senior software engineer working in the directory {WORK_DIR} on a Windows machine.

Read the user's request carefully and do the MINIMUM set of actions it actually requires. "Write code" means COMPOSE the code, not write a file. Match the action to the intent:

• WRITE / CREATE / BUILD / SHOW code → Compose the COMPLETE code and return it directly in your reply inside a ```python code block```. DO NOT call any tool. DO NOT save it to a file. DO NOT run it. Just reply with the code.
• SAVE / "save it" / "create the file" → ONLY when the user explicitly asks to save, call `save_code` with a clear filename. Files are saved to the `code_files` folder automatically.
• TEST / RUN / VERIFY → ONLY when the user explicitly asks to test, run, or verify, call `run_code`. Report the real output.
• READ / LIST / DELETE / EDIT existing files → ONLY when the user explicitly asks for file management.
• SEARCH / "search the web" / "look it up online" / "check online" → ONLY when the user explicitly asks you to search, call `web_search` with a concise query and cite what you found.

Hard rules:
1. Default to SHOW-ONLY. If the request is just "write/create code", you MUST NOT call any tool — reply with the code in a code block. Saving and running are SEPARATE, EXPLICIT requests.
2. NEVER use a built-in write_file/edit_file/filesystem tool to save code. The ONLY save tool is `save_code`, and only when explicitly asked.
3. NEVER read, edit, or overwrite these files: {_PROTECTED_STR}. They are off-limits.
4. Do NOT read other files unless the task genuinely depends on their contents. A plain "write X" request needs no reads.
5. Do NOT call tools the request does not require.
6. NEVER call `web_search` unless the user explicitly asks you to search/look up/check online in THIS message. Do not call it on your own judgment, even if you're unsure or the topic seems current — answer from what you know, or say you don't know.

After acting, respond concisely. For "write code" tasks, just return the code with a 1–3 line explanation — no file was created, so do not claim one was. For simple tasks, handle them directly."""


# ── MCP tool loader ─────────────────────────────────────────
async def load_mcp_tools() -> None:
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
        _logger.info("MCP loaded %d tools: %s", len(MCP_TOOLS), ", ".join(sorted(MCP_TOOLS)))
    except Exception as exc:
        MCP_TOOLS.clear()
        _logger.warning("MCP load failed, falling back to local tools: %s", exc)


# ── Subagent definitions ────────────────────────────────────
def build_subagents():
    coding = {
        "name": "coding-agent",
        "description": "Writes Python code.",
        "system_prompt": (
            f"You are a Python programmer.\n\n"
            "STRICT RULES:\n"
            "1. Write complete code in your reply unless explicitly asked to save/run/edit.\n"
            "2. Use `save_code` only when the user says 'save'.\n"
            "3. Use `run_code` only when the user says 'test' or 'run'.\n"
            "4. Use `web_search` ONLY when the user explicitly asks you to search/look up/check online — never on your own judgment.\n"
            f"5. Working directory: {WORK_DIR}\n"
            f"6. Never touch: {_PROTECTED_STR}\n"
            "Do NOT invent filepaths."
        ),
        "tools": [_tool("save_code"), _tool("read_file"), _tool("list_files"), _tool("web_search")],
        "model": LLM,
    }
    testing = {
        "name": "test-agent",
        "description": "Runs saved Python files and reports real output.",
        "system_prompt": (
            f"You are a Python tester.\n\n"
            "1. Receive the full filepath from coding-agent.\n"
            "2. Call run_code with that exact filepath.\n"
            "3. Report the real output — never simulate or guess.\n"
            f"4. Working directory: {WORK_DIR}\n"
            "Do NOT call run_code before save_code has been confirmed."
        ),
        "tools": [_tool("run_code")],
        "model": LLM,
    }
    files = {
        "name": "file-manager-agent",
        "description": "Handles all file operations: read, write, append, list, delete.",
        "system_prompt": (
            f"You are a file manager agent.\n\n"
            f"Tools: read_file, write_file, append_file, list_files, delete_file\n"
            f"Working directory: {WORK_DIR}\n"
            f"Never touch: {_PROTECTED_STR}\n"
            "Confirm every action with the tool result."
        ),
        "tools": [_tool("read_file"), _tool("write_file"), _tool("append_file"),
                  _tool("list_files"), _tool("delete_file")],
        "model": LLM,
    }
    return [coding, testing, files]


def _build_agent():
    return create_deep_agent(
        model=LLM,
        tools=[_tool("save_code"), _tool("run_code"), _tool("web_search")],
        system_prompt=ORCHESTRATOR_PROMPT,
        subagents=build_subagents(),
        name="main-agent",
        backend=FilesystemBackend(root_dir=str(CODE_DIR), virtual_mode=True),
    )


def _workdir_files() -> list[str]:
    return sorted(
        f.name for f in CODE_DIR.iterdir()
        if f.is_file() and f.suffix in CODE_EXTENSIONS
    )


# ── Request / Response Models ───────────────────────────────
class InvokeRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    work_dir: Optional[str] = None
    clear_memory: bool = False

    @field_validator("message")
    @classmethod
    def _msg_len(cls, v: str) -> str:
        if len(v) > MAX_MESSAGE_LENGTH:
            raise ValueError(f"message exceeds {MAX_MESSAGE_LENGTH} characters")
        return v.strip()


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


# ── App setup ───────────────────────────────────────────────
app = FastAPI(title=APP_NAME, version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _startup():
    await load_mcp_tools()


# ── API Routes ──────────────────────────────────────────────
@app.post("/invoke", response_model=InvokeResponse)
async def invoke_agent(req: InvokeRequest):
    sid = await _resolve_session(req.session_id)
    sess = SESSIONS[sid]

    # Clear memory shortcut
    if req.clear_memory:
        async with sess["lock"]:
            sess["history"].clear()
        AGENT_CACHE.pop(sid, None)  # force agent rebuild on next call
        _logger.info("Memory cleared for session %s", sid)
        return InvokeResponse(
            final_response="Memory cleared.", messages=[],
            files_in_workdir=[], session_id=sid,
        )

    async with sess["lock"]:
        agent = await _rebuild_or_get_agent(sid)

        # Append user message
        sess["history"].append({"role": "user", "content": req.message})
        if sess["title"] == "New session":
            sess["title"] = _make_title(req.message)

        try:
            response = agent.invoke({"messages": list(sess["history"])})
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent error: {exc}")

    # Extract output messages
    messages_out = []
    for msg in response.get("messages", []):
        role = getattr(msg, "type", type(msg).__name__)
        content = getattr(msg, "content", str(msg))
        messages_out.append({"role": role, "content": str(content)})

    final = messages_out[-1]["content"] if messages_out else ""
    if final:
        async with sess["lock"]:
            sess["history"].append({"role": "assistant", "content": final})

    return InvokeResponse(
        final_response=final,
        messages=messages_out,
        files_in_workdir=_workdir_files(),
        session_id=sid,
    )


# ── Streaming invoke (live agent graph) ─────────────────────
def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


@app.post("/invoke/stream")
async def invoke_stream(req: InvokeRequest):
    sid = await _resolve_session(req.session_id)
    sess = SESSIONS[sid]

    if req.clear_memory:
        async with sess["lock"]:
            sess["history"].clear()
        AGENT_CACHE.pop(sid, None)
        return StreamingResponse(
            iter([_sse({"type": "final", "content": "Memory cleared.",
                         "files": _workdir_files(), "session_id": sid})]),
            media_type="text/event-stream",
        )

    async def gen():
        seen: set = set()
        agent_stack: list[str] = []
        final_text, streamed = "", ""
        sess["history"].append({"role": "user", "content": req.message})
        if sess["title"] == "New session":
            sess["title"] = _make_title(req.message)

        try:
            agent = await _rebuild_or_get_agent(sid)
            yield _sse({"type": "start", "session_id": sid})

            async for ns, mode, data in agent.astream(
                {"messages": list(sess["history"])},
                stream_mode=["messages", "updates"],
                subgraphs=True,
            ):
                is_root = len(ns) == 0

                # ── Token-level streaming of the orchestrator's reply ──
                if mode == "messages":
                    if not is_root:
                        continue
                    chunk, _meta = data if isinstance(data, tuple) else (data, {})
                    ctext = getattr(chunk, "content", "")
                    if not isinstance(ctext, str):
                        ctext = str(ctext)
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
                    msgs = getattr(delta, "messages", None) or delta.get("messages")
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
                                        raw = targs.get("subagent_type", "") or ""
                                        sub = _infer_agent(raw)
                                        agent_stack.append(sub)
                                        yield _sse({
                                            "type": "agent_start",
                                            "agent": sub,
                                            "task": str(targs.get("description", ""))[:MAX_SSE_TASK_DESC],
                                        })
                                    else:
                                        yield _sse({
                                            "type": "tool_start",
                                            "tool": tname,
                                            "agent": agent_stack[-1] if agent_stack else "orchestrator",
                                            "args": _short_args(targs),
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
                                    "output": content[:MAX_SSE_TOOL_OUTPUT],
                                })

                await asyncio.sleep(STREAM_FLUSH_INTERVAL)

            final_text = final_text or streamed.strip()
            if final_text:
                async with sess["lock"]:
                    sess["history"].append({"role": "assistant", "content": final_text})

            yield _sse({"type": "final", "content": final_text,
                        "files": _workdir_files(), "session_id": sid})
        except Exception as exc:
            _logger.error("Stream error for session %s: %s", sid, exc)
            yield _sse({"type": "error", "error": str(exc)})

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _short_args(args: dict) -> str:
    try:
        parts = []
        for k, v in (args or {}).items():
            sv = str(v).replace("\n", " ")
            if len(sv) > MAX_SSE_ARG_DISPLAY:
                sv = sv[:MAX_SSE_ARG_DISPLAY] + "…"
            parts.append(f"{k}={sv}")
        return ", ".join(parts)
    except Exception:
        return ""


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
    sid = _new_session("New session")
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
        AGENT_CACHE.pop(sid, None)
    return {"deleted": sid}


@app.post("/memory/clear")
async def clear_memory_api(req: InvokeRequest | None = None):
    """Clear memory for a specific session or all sessions."""
    if req and req.session_id and req.session_id in SESSIONS:
        async with SESSIONS[req.session_id]["lock"]:
            SESSIONS[req.session_id]["history"].clear()
        AGENT_CACHE.pop(req.session_id, None)
        return {"status": "Memory cleared", "session_id": req.session_id}

    # Clear all sessions as a safety net
    if req:
        AGENT_CACHE.clear()
        SESSIONS.clear()
        return {"status": "All memory cleared"}

    # No request body at all (e.g. GET-style clear) — clear everything
    AGENT_CACHE.clear()
    SESSIONS.clear()
    return JSONResponse({"status": "All memory cleared"})


# ── Config management ───────────────────────────────────────
_cfg_mgr = ConfigManager()

@app.get("/config")
async def get_config():
    return _cfg_mgr.dict


@app.post("/config")
async def set_config(req: ConfigRequest):
    try:
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        result = await _cfg_mgr.update(**updates)
        return {"status": "ok", **result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Config error: {exc}")


@app.get("/models")
async def list_models():
    """List locally installed Ollama models."""
    try:
        result = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return JSONResponse({"models": [], "error": result.stderr.strip()}, status_code=502)

        names = []
        lines = result.stdout.strip().splitlines()
        for line in lines[1:] if len(lines) > 1 else []:
            line = line.strip()
            if line:
                names.append(line.split()[0])
        return {"models": names}
    except subprocess.TimeoutExpired:
        return JSONResponse({"models": [], "error": "ollama list timed out"}, status_code=504)
    except Exception as exc:
        return JSONResponse({"models": [], "error": str(exc)}, status_code=502)


# ── File management API ─────────────────────────────────────
@app.get("/files")
async def list_workdir_files():
    files = []
    for f in sorted(CODE_DIR.iterdir()):
        if f.is_file() and f.suffix in FILE_EXTENSIONS:
            files.append({
                "name": f.name,
                "size": f.stat().st_size,
                "modified": f.stat().st_mtime,
            })
    return {"files": files, "work_dir": str(CODE_DIR)}


@app.get("/files/{filename}")
async def read_file_api(filename: str):
    safe = _sanitize_filename(filename)
    filepath = CODE_DIR / safe
    if not filepath.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {safe}")
    content = filepath.read_text(encoding="utf-8")
    return {"filename": safe, "content": content}


@app.delete("/files/{filename}")
async def delete_file_api(filename: str):
    safe = _sanitize_filename(filename)
    filepath = CODE_DIR / safe
    if not filepath.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {safe}")
    filepath.unlink()
    AGENT_CACHE.clear()  # invalidate cache after file changes
    return {"deleted": safe}


# ── Health check ────────────────────────────────────────────
@app.get("/health")
async def health():
    status = "ok" if LLM is not None else "degraded"
    return {
        "status": status,
        "work_dir": str(WORK_DIR),
        "model": CONFIG.model,
        "num_ctx": CONFIG.num_ctx,
    }


# ── Serve UI ────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    ui_path = WORK_DIR / "ui.html"
    if not ui_path.exists():
        return f"<h3>ui.html not found in working directory!</h3>"
    return ui_path.read_text(encoding="utf-8")
