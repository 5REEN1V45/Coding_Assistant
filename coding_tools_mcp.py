import os
import subprocess
from pathlib import Path

from fastmcp import FastMCP

mcp = FastMCP("Coding Tools Server")

WORK_DIR = Path(__file__).parent.resolve()

# All generated/saved code files live here, not in the project root.
CODE_DIR = WORK_DIR / "code_files"
CODE_DIR.mkdir(exist_ok=True)

# Files the agent must never overwrite or delete.
PROTECTED = {"main.py", "launcher.py", "ui.html", "launch.bat", "claude.md",
             "basic_mcp_server.py", "coding_tools_mcp.py"}


def _guard(filename: str) -> str:
    """Return the safe basename, raising if the file is protected."""
    name = os.path.basename(filename.replace("\\", "/"))
    if name.lower() in PROTECTED:
        raise ValueError(f"'{name}' is protected and cannot be modified.")
    return name


@mcp.tool()
def save_code(filename: str, code: str) -> str:
    """Saves Python code to a file in the working directory."""
    name = _guard(filename)
    filepath = CODE_DIR / name
    filepath.write_text(code, encoding="utf-8")
    return f"Code saved to {filepath}"


@mcp.tool()
def run_code(filepath: str) -> str:
    """Runs a Python file and returns stdout + stderr."""
    name = os.path.basename(filepath.replace("\\", "/"))
    target = CODE_DIR / name
    if not target.exists():
        return f"File not found: {name}. Write the file first."
    result = subprocess.run(
        ["python", str(target)],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(CODE_DIR),
        # Detach the child's stdin: when this server runs over stdio its
        # stdin is the MCP pipe, and inheriting it deadlocks the child.
        stdin=subprocess.DEVNULL,
    )
    return (result.stdout + result.stderr).strip() or "(no output)"


@mcp.tool()
def read_file(filename: str) -> str:
    """Reads and returns the full content of a file in the working directory."""
    name = os.path.basename(filename)
    filepath = CODE_DIR / name
    if not filepath.exists():
        return f"File not found: {name}"
    return filepath.read_text(encoding="utf-8")


@mcp.tool()
def write_file(filename: str, content: str) -> str:
    """Writes arbitrary text content to a file (overwrites if exists)."""
    name = _guard(filename)
    filepath = CODE_DIR / name
    filepath.write_text(content, encoding="utf-8")
    return f"Written {len(content)} chars to {filepath}"


@mcp.tool()
def list_files(extension: str = "") -> str:
    """Lists files in the working directory, optionally filtered by extension (e.g. '.py')."""
    files = [
        f.name for f in CODE_DIR.iterdir()
        if f.is_file() and (not extension or f.suffix == extension)
    ]
    if not files:
        return "No files found."
    return "\n".join(sorted(files))


@mcp.tool()
def delete_file(filename: str) -> str:
    """Deletes a file from the working directory."""
    name = _guard(filename)
    filepath = CODE_DIR / name
    if not filepath.exists():
        return f"File not found: {name}"
    filepath.unlink()
    return f"Deleted {name}"


@mcp.tool()
def append_file(filename: str, content: str) -> str:
    """Appends content to an existing file (creates it if missing)."""
    name = _guard(filename)
    filepath = CODE_DIR / name
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(content)
    return f"Appended {len(content)} chars to {name}"


if __name__ == "__main__":
    # Runs over stdio (standard for MCP clients like Claude Desktop).
    mcp.run()
