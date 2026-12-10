"""Launch the Quant Pipeline Terminal Dashboard (FastAPI + built React SPA).

Usage:
    python scripts/run_dashboard.py
    python scripts/run_dashboard.py --profile paper --port 8420 --reload
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

import uvicorn

from qt.common import config
from qt.common.paths import REPO_ROOT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the Quant Pipeline Terminal Dashboard.")
    ap.add_argument(
        "--profile",
        choices=config.PROFILES,
        default=None,
        help="Config profile (defaults to QT_PROFILE or paper)",
    )
    ap.add_argument("--host", default=None, help="Bind host (defaults to configs/dashboard.yaml)")
    ap.add_argument(
        "--port", type=int, default=None, help="Bind port (defaults to configs/dashboard.yaml)"
    )
    ap.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    ap.add_argument("--open", action="store_true", help="Open the dashboard in the default browser")
    args = ap.parse_args(argv)

    settings = config.load(profile=args.profile)
    dc = settings.config.dashboard
    host = args.host or dc.host
    port = args.port or dc.port

    dist_index = Path(REPO_ROOT) / "dashboard" / "dist" / "index.html"
    if not dist_index.exists():
        print(
            "[dashboard] Note: dashboard/dist/index.html not built yet. "
            "Run `npm run build` in dashboard/ for production static serving, "
            "or run `npm run dev` in dashboard/ for hot-reload dev mode.",
            file=sys.stderr,
        )

    url = f"http://{host}:{port}"
    print(f"[dashboard] Starting Quant Pipeline Terminal ({settings.profile}) at {url}")
    if args.open:
        webbrowser.open(url)

    if args.reload:
        import os

        os.environ["QT_PROFILE"] = settings.profile
        uvicorn.run(
            "qt.dashboard.app:create_app",
            factory=True,
            host=host,
            port=port,
            reload=True,
            log_level="info",
        )
    else:
        from qt.dashboard.app import create_app

        app = create_app(settings=settings)
        uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
