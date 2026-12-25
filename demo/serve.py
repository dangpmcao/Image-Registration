"""Serve the comparison demo locally: python -m demo.serve [--port 8000]."""

import argparse
import functools
import http.server
import webbrowser
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"


class Server(http.server.ThreadingHTTPServer):
    # The page loads dozens of files at once; the default backlog of 5 refuses some of them.
    request_queue_size = 128


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not (WEB / "data" / "index.json").is_file():
        raise SystemExit("No demo data yet. Run: python -m demo.export")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(WEB))
    with Server(("127.0.0.1", args.port), handler) as server:
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Demo running at {url} (Ctrl+C to stop)")
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
