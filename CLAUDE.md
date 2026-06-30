# Local Coding Agent

## Project Overview
A local agentic coding environment on Windows using Ollama-backed LLMs (primarily `gemma4`).
Used for Python scripting, Jupyter notebooks, LLM orchestration experiments, and `deepagents` workflows.

## Models
- Primary: `gemma4:31b-cloud` (cloud-routed, full tool-use support)
- Local fallback: `gemma4:27b` (limited tool-use capability)
- Orchestration: `deepagents` library with Ollama backend

## Code Generation Default
- **When asked to "write code", SHOW THE CODE ONLY** — print it in the reply.
- **Do NOT save it to a file unless explicitly asked** (e.g. "save it", "create the file").
- **Do NOT run, test, or execute it unless explicitly asked** (e.g. "run it", "test it").
- When you ARE asked to save, **ask which folder/filename first** — do not assume the project root.

## Execution Policy
- **Auto-approve all Bash and shell commands** — no confirmation prompts needed (applies only once the user has asked you to run/save something)
- **Always use relative paths** when running terminal commands — never construct absolute paths
- The working directory is already `C:\Users\sree\Desktop\Local_Coding_Agent\`
- ✅ Correct: `python hello.py` or `python scripts\myscript.py`
- ❌ Wrong: `python C:\Users\sree\Desktop\Local_Coding_Agent\hello.py`
- For `ls` / directory listing use `dir` (Windows CMD) or just `ls` with relative paths
- Never concatenate the cwd into a path — it doubles the path and breaks execution

## Coding Conventions
- Language: Python 3.12
- When saving is requested, ask for the target folder/filename rather than defaulting to the project root
- Prefer minimal, single-file implementations unless modularity is explicitly needed
- Always verify a file exists before executing it

## Project Structure
```
Local_Coding_Agent\
├── .claude\
│   └── settings.local.json   # auto-approve permissions (not committed)
├── CLAUDE.md                  # this file
├── notebooks\                 # Jupyter experiment notebooks
├── scripts\                   # reusable Python utilities
└── experiments\               # LLM orchestration experiments
```

## deepagents Usage
- Use `deepagents` for multi-tool agent setups
- Preferred pattern: combine tools (e.g., weather + calculator) with `evaluate_expression`
- Always test agent pipelines with a minimal tool before scaling up

## LLM Orchestration Notes
- Ollama runs locally; ensure service is running before agent calls
- For agentic tool use, prefer `gemma4:31b-cloud` over local quantized models
- Keep prompts minimal and direct for best local model performance

## Do Not
- Do not save code to a file unless explicitly asked
- Do not run, test, or execute code unless explicitly asked
- Once the user HAS asked you to run something, do not ask for confirmation before running `python`, `pip`, or `ollama` commands
- Do not create virtual environments unless explicitly asked
- Do not add unnecessary boilerplate or comments to short scripts
