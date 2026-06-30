"""
launcher.py — double-click this to start the DeepAgents app.
Finds a free port, starts uvicorn, injects the port into the UI, opens browser.
"""
import socket
import subprocess
import sys
import time
import webbrowser
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def find_free_port(start=8080, end=8200):
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free port found between 8080 and 8200")


def patch_ui_port(port: int):
    """Write the actual port into ui.html so fetch() calls hit the right server."""
    ui_path = os.path.join(HERE, "ui.html")
    with open(ui_path, "r", encoding="utf-8") as f:
        html = f.read()
    # Replace BASE = "..." with the correct origin
    html = re.sub(
        r'const BASE = ".*?";',
        f'const BASE = "http://127.0.0.1:{port}";',
        html,
    )
    with open(ui_path, "w", encoding="utf-8") as f:
        f.write(html)


def wait_for_server(port: int, timeout=15):
    start = time.time()
    while time.time() - start < timeout:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.3)
    return False


if __name__ == "__main__":
    # Safety check — confirm this is the right app
    main_py = os.path.join(HERE, "main.py")
    if not os.path.exists(main_py):
        print(f"❌ main.py not found in {HERE}")
        input("Press Enter to exit...")
        sys.exit(1)
    with open(main_py, "r", encoding="utf-8") as f:
        content = f.read()
    if "deepagents" not in content:
        print(f"❌ Wrong app! The main.py in {HERE} is not the DeepAgents app.")
        print(f"   Move launch.bat and launcher.py to your Local_Coding_Agent folder.")
        input("Press Enter to exit...")
        sys.exit(1)
    print(f"✅ Confirmed: launching DeepAgents from {HERE}")

    port = find_free_port(start=8081)
    print(f"✅ Found free port: {port}")

    patch_ui_port(port)
    print(f"✅ Patched ui.html → BASE = http://127.0.0.1:{port}")

    print(f"🚀 Starting uvicorn on port {port}...")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--reload", f"--port={port}"],
        cwd=HERE,
    )

    print("⏳ Waiting for server to be ready...")
    if wait_for_server(port):
        url = f"http://127.0.0.1:{port}"
        print(f"🌐 Opening browser → {url}")
        webbrowser.open(url)
    else:
        print("❌ Server did not start in time. Check for errors above.")
        proc.terminate()
        sys.exit(1)

    try:
        proc.wait()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")
        proc.terminate()
