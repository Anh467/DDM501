"""Entry point: start the AG-UI backend and the Gradio front end with one command.

Owner: Nhật Anh.

Usage::

    python main.py                # backend on :8000 (background thread) + Gradio on :7860
    python main.py --ui-only      # Gradio only (backend already running elsewhere)
    python main.py --server-only  # backend only (same as python -m app.server)
"""

from __future__ import annotations

import argparse
import threading
import time

import httpx
import uvicorn

from app.config import ensure_agent_token, get_settings


def start_server_in_background() -> None:
    """Run uvicorn in a daemon thread and wait until /health answers."""
    settings = get_settings()
    config = uvicorn.Config("app.server:app", host=settings.server_host, port=settings.server_port)
    threading.Thread(target=uvicorn.Server(config).run, daemon=True).start()
    health = f"http://{settings.server_host}:{settings.server_port}/health"
    for _ in range(60):
        try:
            if httpx.get(health, timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise RuntimeError("Backend did not start; see the log above.")


def main() -> None:
    """Parse arguments and launch the requested parts."""
    parser = argparse.ArgumentParser(description="DevMate")
    parser.add_argument("--ui-only", action="store_true")
    parser.add_argument("--server-only", action="store_true")
    args = parser.parse_args()

    if args.server_only:
        from app.server import main as server_main

        server_main()
        return
    if args.ui_only:
        if not get_settings().agent_token:
            print("AGENT_TOKEN is not set: the backend will treat every user as an employee.")
    else:
        ensure_agent_token()
        start_server_in_background()
    from app import observability
    from app.auth import authenticate
    from app.ui import CSS, THEME, build_ui

    settings = get_settings()
    try:
        build_ui().launch(
            server_name="127.0.0.1",
            server_port=settings.ui_port,
            auth=authenticate if settings.auth_enabled else None,
            auth_message="DevMate – đăng nhập bằng tài khoản demo trong README.",
            theme=THEME,
            css=CSS,
        )
    finally:
        observability.flush()


if __name__ == "__main__":
    main()
