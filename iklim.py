"""

server.py
Web server Python terintegrasi untuk Peta Klaster Provinsi Lampung.
Melayani file statis web dan endpoint API `/api/cluster` yang menjalankan
algoritma K-Means dari `python/kmeans_lampung.py`.
"""

from __future__ import annotations

import json
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent
PYTHON_DIR = ROOT_DIR / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from kmeans_lampung import cluster_csv_payload  # noqa: E402


class LampungClusterHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT_DIR), **kwargs)

    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/cluster":
            try:
                qs = parse_qs(parsed.query)
                k = int(qs.get("k", ["3"])[0])
                period = qs.get("period", ["all"])[0]
