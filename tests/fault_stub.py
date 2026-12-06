"""Fault-injection stub (Anthropic format). usage: python tests/fault_stub.py MODE PORT
modes: 429 (always) | retry (429 twice per distinct request, then 200) | thinking | garbage | plain
"""
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE, PORT = sys.argv[1], int(sys.argv[2])
SEEN: dict = {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(404, {"error": "nope"})

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        if not self.path.endswith("/messages"):
            return self._send(404, {"error": "nope"})
        if MODE == "retry":
            k = json.dumps(req, sort_keys=True)
            SEEN[k] = SEEN.get(k, 0) + 1
            if SEEN[k] <= 2:
                b = b'{"type":"error","error":{"type":"rate_limit_error","message":"slow"}}'
                self.send_response(429); self.send_header("retry-after", "0")
                self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
                return
        if MODE == "429":
            b=b"{\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\",\"message\":\"slow\"}}"; self.send_response(429); self.send_header("retry-after","0"); self.send_header("content-length",str(len(b))); self.end_headers(); self.wfile.write(b); return
        if MODE == "garbage":
            return self._send(200, {"id": "msg_01x", "content": ["oops", None], "usage": [1, 2]})
        mt = req.get("max_tokens", 100)
        sysp = req.get("system") or ""
        usage = {"input_tokens": 12, "output_tokens": 5}
        if MODE == "thinking":
            # adaptive-thinking model: spends a small token budget on thinking, text comes out empty
            if mt < 100:
                return self._send(200, {"id": "msg_01a", "type": "message", "role": "assistant", "model": req["model"],
                                        "content": [{"type": "thinking", "thinking": "hmm", "signature": "s"}],
                                        "stop_reason": "max_tokens", "usage": {"input_tokens": 12, "output_tokens": mt}})
        text = "OK"
        if "PINEAPPLE" in sysp:
            import re
            text = re.search(r"PINEAPPLE\w+", sysp).group(0)
        return self._send(200, {"id": "msg_01a", "type": "message", "role": "assistant", "model": req["model"],
                                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "usage": usage})


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
