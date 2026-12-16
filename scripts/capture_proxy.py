#!/usr/bin/env python3
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "http://127.0.0.1:8000"
REQ_LOG = "/tmp/spar_proxy_req.json"
RESP_LOG = "/tmp/spar_proxy_resp.json"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _forward(self, method: str, body: bytes | None = None) -> None:
        url = UPSTREAM + self.path
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")}
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = resp.read()
            status = resp.status
            ctype = resp.headers.get("Content-Type", "application/json")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        return data

    def do_GET(self) -> None:
        self._forward("GET")

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n)
        if not os.path.exists(REQ_LOG):
            with open(REQ_LOG, "wb") as fh:
                fh.write(body)
        data = self._forward("POST", body)
        if not os.path.exists(RESP_LOG):
            with open(RESP_LOG, "wb") as fh:
                fh.write(data)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8002), Handler).serve_forever()
