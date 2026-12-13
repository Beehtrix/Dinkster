"""Small HTTP engine installed into the fixture wheel, behind the real supervisor."""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--host", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--require-entry-authentication", action="store_true")
parser.add_argument("--require-entry-authentication-match", action="store_true")
parser.add_argument("--bound-endpoint", type=Path)
parser.add_argument("--generation", required=True)
parser.add_argument("--library-root")
parser.add_argument("--engine-state-root")
parser.add_argument("--frontend-root", type=Path)
parser.add_argument("--prepare-stale-catalogs", action="store_true")
parser.add_argument("--allow-mount-changes", action="store_true")
parser.add_argument("--allow-origin", action="append", default=[])
args = parser.parse_args()
if args.require_entry_authentication and not os.environ.get("DINKSTER_ENTRY_PUBLIC_KEY"):
    parser.error("private entry authentication requires a public key")
if args.require_entry_authentication_match and not os.environ.get(
    "DINKSTER_ENTRY_AUTHENTICATION_SHA256"
):
    parser.error("private entry authentication requires a configuration fingerprint")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if os.environ.get("DINKSTER_MOVE_HEALTH") is not None and self.path != "/api/health":
            self.send_error(503)
            return
        if self.path == "/" and args.frontend_root is not None:
            encoded = (args.frontend_root / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        if self.path == "/api/health":
            body = {"ok": True}
        elif self.path == "/api/queue/idle":
            queue = Path("queue.json")
            state = (
                json.loads(queue.read_bytes()) if queue.exists() else {"running": [], "queued": []}
            )
            body = {"idle": not state["running"] and not state["queued"]}
        elif self.path == "/api/environment?probe=cuda":
            body = {"cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}
        elif self.path == "/api/generation":
            body = {"generation": args.generation}
        else:
            self.send_error(404)
            return
        encoded = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):
        pass


with ThreadingHTTPServer((args.host, args.port), Handler) as server:
    if args.bound_endpoint is not None:
        pending = args.bound_endpoint.with_suffix(".tmp")
        pending.write_text(
            json.dumps(
                {
                    "format": "dinkster.bound-endpoint/1",
                    "port": server.server_address[1],
                }
            )
        )
        pending.replace(args.bound_endpoint)
    server.serve_forever()
