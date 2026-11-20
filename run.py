"""Start the whole platform with one command.

    python run.py           # set up whatever is missing, then start backend + console
    python run.py --setup   # only set up (virtualenv, dependencies, demo data)

Setup steps run only when needed, so later starts are fast:

1. Create ``.venv`` (with uv if installed, otherwise ``python -m venv``).
2. Install the backend into it (``-e .[dev]``) if the package is not importable.
3. Install the console's npm packages (``npm ci``) if ``frontend/node_modules`` is missing.
4. Seed the simulated demo experiments if the store has none. Existing runs are never touched.
5. If Ollama is running and no model server is configured, point the backend at it so real
   local models can be used from the console.

Only the standard library is used here, so any Python 3 can launch it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
VENV = ROOT / ".venv"
IS_WINDOWS = sys.platform == "win32"
VENV_PYTHON = VENV / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")

BACKEND_PORT = 8000
FRONTEND_PORT = 5173  # must stay in the backend's CORS list (api/config.py)
OLLAMA_URL = "http://127.0.0.1:11434"
STUDY_MODELS = ("qwen3:4b-instruct", "gemma3:1b", "nomic-embed-text")
DEMO_EXPERIMENT = "exp-reliability-console-demo"

# Runs inside the virtualenv: is the backend installed, and what does its own settings
# class (environment variables + .env) say about the store and the model server?
PROBE = """
import importlib.util, json
out = {"installed": all(importlib.util.find_spec(m) for m in ("llm_reliability", "uvicorn"))}
if out["installed"]:
    from llm_reliability.api.config import ApiSettings
    s = ApiSettings()
    out["store"] = str(s.persistence_dir)
    out["model_server_configured"] = bool(s.openai_base_url)
print(json.dumps(out))
"""


def say(message: str = "") -> None:
    print(message, flush=True)


def fail(message: str) -> int:
    print(f"\nError: {message}", file=sys.stderr, flush=True)
    return 1


def run_step(cmd: list[str], cwd: Path = ROOT) -> None:
    say("  $ " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True, shell=IS_WINDOWS and cmd[0] == "npm")


def probe_backend() -> dict:
    out = subprocess.run([str(VENV_PYTHON), "-c", PROBE], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(
            f"could not inspect {VENV} (delete it and run again to rebuild it):\n"
            + out.stderr.strip()
        )
    return json.loads(out.stdout)


def ensure_backend() -> dict:
    uv = shutil.which("uv")
    if not VENV_PYTHON.exists():
        say("Creating the Python virtualenv (.venv)")
        if uv:
            run_step([uv, "venv", str(VENV)])
        elif sys.version_info < (3, 13):  # noqa: UP036 - the launcher may be an older Python
            raise RuntimeError(
                f"Python 3.13+ is required to create .venv; this is {sys.version.split()[0]}. "
                "Install Python 3.13+ or uv (https://docs.astral.sh/uv/)."
            )
        else:
            run_step([sys.executable, "-m", "venv", str(VENV)])

    info = probe_backend()
    if not info["installed"]:
        say("Installing the backend into .venv")
        if uv:
            run_step([uv, "pip", "install", "--python", str(VENV_PYTHON), "-e", ".[dev]"])
        else:
            run_step([str(VENV_PYTHON), "-m", "pip", "install", "-e", ".[dev]"])
        info = probe_backend()
    return info


def ensure_frontend() -> None:
    if not shutil.which("npm") or not shutil.which("node"):
        raise RuntimeError("Node.js 20+ with npm is required for the console (https://nodejs.org).")
    major = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout
    if int(major.strip().lstrip("v").split(".")[0]) < 20:
        raise RuntimeError(f"Node.js 20+ is required; found {major.strip()}.")
    if not (FRONTEND / "node_modules" / "vite" / "bin" / "vite.js").exists():
        say("Installing the console's npm packages")
        run_step(["npm", "ci"], cwd=FRONTEND)


def ensure_demo_data(store: Path) -> None:
    store = store if store.is_absolute() else ROOT / store
    if (store / "runs" / DEMO_EXPERIMENT).exists():
        return
    say(f"Seeding simulated demo experiments into {store}")
    run_step([str(VENV_PYTHON), "scripts/seed_live_experiments.py", str(store)])


def ollama_models() -> list[str] | None:
    """Model names served by a local Ollama, or None if it is not running."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=1.5) as resp:
            return [m["name"] for m in json.load(resp).get("models", [])]
    except (OSError, ValueError):
        return None


def model_server_env(configured: bool) -> tuple[dict[str, str], str]:
    """Extra backend environment, and one line describing real-model support."""
    if configured:
        return {}, "Real models: using the model server set in LLM_RELIABILITY_OPENAI_BASE_URL."
    models = ollama_models()
    if models is None:
        return {}, (
            "Real models: off (Ollama is not running). Simulated models work. "
            "To enable: install Ollama, start it, and run this command again."
        )
    names = {m.removesuffix(":latest") for m in models}
    missing = [m for m in STUDY_MODELS if m not in names]
    line = f"Real models: Ollama found at {OLLAMA_URL} ({len(models)} model(s))."
    if missing:
        line += " Not pulled: " + ", ".join(missing) + " -> ollama pull <name>"
    return {"LLM_RELIABILITY_OPENAI_BASE_URL": "http://localhost:11434/v1"}, line


def port_in_use(port: int) -> bool:
    # Check IPv4 and IPv6 loopback: Vite listens on "localhost", which is often only ::1.
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family) as s:
                s.settimeout(0.5)
                if s.connect_ex((host, port)) == 0:
                    return True
        except OSError:  # e.g. IPv6 disabled
            continue
    return False


def stream(process: subprocess.Popen, prefix: str) -> None:
    assert process.stdout is not None
    for line in iter(process.stdout.readline, ""):
        print(f"[{prefix}] {line.rstrip()}", flush=True)


def start(cmd: list[str], cwd: Path, env: dict[str, str], prefix: str) -> subprocess.Popen:
    # Own process group / session, so shutdown can stop the whole tree
    # (npm -> sh -> node vite) and not leave a server holding the port.
    group = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}  # type: ignore[attr-defined]
        if IS_WINDOWS
        else {"start_new_session": True}
    )
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        shell=IS_WINDOWS and cmd[0] == "npm",
        **group,
    )
    threading.Thread(target=stream, args=(proc, prefix), daemon=True).start()
    return proc


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def wait_for_backend(proc: subprocess.Popen, timeout: float = 60) -> bool:
    url = f"http://127.0.0.1:{BACKEND_PORT}/api/v1/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            with urllib.request.urlopen(url, timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up and start the platform.")
    parser.add_argument("--setup", action="store_true", help="set up only; do not start servers")
    args = parser.parse_args()

    try:
        info = ensure_backend()
        ensure_frontend()
        ensure_demo_data(Path(info["store"]))
    except subprocess.CalledProcessError as exc:
        return fail(f"setup step failed (exit {exc.returncode}): {' '.join(map(str, exc.cmd))}")
    except RuntimeError as exc:
        return fail(str(exc))
    except KeyboardInterrupt:
        return fail("setup interrupted. Run the command again to continue.")

    extra_env, models_line = model_server_env(info["model_server_configured"])
    if args.setup:
        say("\nSetup complete. " + models_line)
        say("Start everything with: python run.py")
        return 0

    for port in (BACKEND_PORT, FRONTEND_PORT):
        if port_in_use(port):
            return fail(f"port {port} is already in use. Stop whatever is using it and retry.")

    def on_signal(*_: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    env = {**os.environ, **extra_env, "PYTHONUNBUFFERED": "1"}
    procs: list[tuple[subprocess.Popen, str]] = []
    try:
        procs.append((start(
            [str(VENV_PYTHON), "-m", "uvicorn", "llm_reliability.api.app:app",
             "--host", "127.0.0.1", "--port", str(BACKEND_PORT),
             "--reload", "--reload-dir", str(ROOT / "src")],
            ROOT, env, "backend",
        ), "backend"))  # fmt: skip
        procs.append((start(
            ["npm", "run", "dev", "--", "--port", str(FRONTEND_PORT), "--strictPort"],
            FRONTEND, env, "frontend",
        ), "frontend"))  # fmt: skip

        if not wait_for_backend(procs[0][0]):
            say("[run] The backend did not become healthy; see the [backend] lines above.")
            return 1
        say("=" * 70)
        say(f"  Console:   http://localhost:{FRONTEND_PORT}")
        say(f"  API docs:  http://127.0.0.1:{BACKEND_PORT}/api/v1/docs")
        say(f"  {models_line}")
        say("  Press Ctrl+C to stop both servers.")
        say("=" * 70)

        while True:
            for proc, name in procs:
                code = proc.poll()
                if code is not None:
                    say(f"[run] {name} exited with code {code}")
                    return 1
            time.sleep(0.5)
    finally:
        # Runs on Ctrl+C, SIGTERM, a server exiting, or any error: never leave servers behind.
        say("\nStopping servers...")
        for proc, _ in reversed(procs):
            stop(proc)
        say("Stopped.")


if __name__ == "__main__":
    sys.exit(main())
