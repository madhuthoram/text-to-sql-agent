"""A small web page for the agent. It runs on this computer only, and needs nothing but Python.

    python web.py shop.sqlite            then open http://127.0.0.1:8765"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ask import prepare

PAGE = Path(__file__).with_name("web.html")
MOST_BYTES = 20_000


def handler(service):
    one_at_a_time = threading.Lock()  # there is only one model

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(data))), ("X-Content-Type-Options", "nosniff"),
                         ("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/about":
                self.send(200, service.about())
            else:
                self.send(404, {"error": "no such page"})

        def do_POST(self):
            # Another web page in the same browser must not be able to use the agent.
            if self.headers.get("Content-Type") != "application/json" or self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
                return self.send(403, {"error": "refused"})
            size = int(self.headers.get("Content-Length") or 0)
            if self.path != "/ask" or not 0 < size <= MOST_BYTES:
                return self.send(400, {"error": "bad request"})
            try:
                body = json.loads(self.rfile.read(size))
                question, hint = str(body["question"]).strip()[:1000], str(body.get("hint") or "").strip()[:2000]
                allow = body.get("allow", "0.2")
                if not question or allow not in ("0.3", "0.2", "0.1"):
                    raise ValueError
            except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                return self.send(400, {"error": "bad request"})
            with one_at_a_time:
                try:
                    self.send(200, service.ask(question, hint, allow))
                except ValueError as error:  # the database is too big for the models
                    self.send(422, {"error": str(error)})

        def log_message(self, *_):
            pass

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("database")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--one", action="store_true", help="use only the first model: faster, but less often right")
    a = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(prepare(a.database, a.one)))
    print(f"open http://127.0.0.1:{a.port}   (stop with Ctrl-C)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
