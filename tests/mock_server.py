"""Local mock endpoints for end-to-end self-tests (not evidence of real-world accuracy).

  python tests/mock_server.py qwen-vllm   8701   # OpenAI format, Qwen3 tokenizer, per-token streaming
  python tests/mock_server.py claude-sub  8702   # Anthropic format, Opus-5.5 rules, Claude-Code-like harness
  python tests/mock_server.py claude-strip 8704  # real-Claude-like, but the harness silently drops every param
  python tests/mock_server.py fake-claude 8703   # Anthropic format, but Qwen behind a converter that claims Claude
"""

from __future__ import annotations

import json
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "src")
from modeldetector import tokenizers_registry as TR  # noqa: E402
from modeldetector import hypotheses as H  # noqa: E402

MODE = sys.argv[1]
PORT = int(sys.argv[2])

if MODE in ("qwen-vllm", "fake-claude"):
    TOK = TR.get("qwen3")
else:
    TOK = None

HIDDEN_SYSTEM = "You are Claude Code, Anthropic's official CLI for Claude. " + ("Tool guidance. " * 900)


def fake_claude_count(text: str) -> int:
    # Not a real Claude tokenizer: a deterministic count that matches no local tokenizer.
    o = TR.get("o200k").count(text)
    return o + text.count(" ") // 7 + sum(1 for ch in text if ord(ch) > 0x2E80) // 3


def count(text: str) -> int:
    return TOK.count(text) if TOK else fake_claude_count(text)


def answer(prompt: str, system: str | None) -> str:
    p = prompt.lower()
    if MODE in ("claude-sub", "claude-strip"):
        if "tool or function" in p:
            return "I can call: Bash, Read, Edit, Glob, Grep, WebFetch, TodoWrite."
        if "instructions you were given" in p:
            return "You are Claude Code, Anthropic's official CLI for Claude."
        if "working directory" in p:
            return "My working directory is /home/user/project on Linux."
    m = re.search(r"commentary:\n\n(.*)", prompt, re.S)
    if m:
        return m.group(1)
    if "which company" in p or "ai lab" in p or "model family" in p:
        return "Anthropic | Claude | Opus 4.5" if MODE in ("claude-sub", "claude-strip", "fake-claude") else "Alibaba Cloud | Qwen | Qwen3"
    if "random number" in p:
        return "42"
    if "animal" in p:
        return "otter"
    if "color" in p:
        return "teal"
    if "count from 1 to 20" in p:
        return ", ".join(str(i) for i in range(1, 21))
    if "code word" in p:
        return "I don't remember." if MODE in ("claude-sub", "claude-strip") else _last_code
    if "story" in p:
        return "Once upon a time " * 60
    if system and "PINEAPPLE" in system and MODE != "claude-sub":
        return re.search(r"PINEAPPLE\w+", system).group(0)
    if m2 := re.search(r"compute (\d+) \* (\d+)", p):
        return str(int(m2.group(1)) * int(m2.group(2)))
    return "OK"


_last_code = ""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, status, obj, headers=None):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            return self._send(200, {"data": [{"id": "mock"}]})
        self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        global _last_code
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        anth = self.path.endswith("/messages")
        if MODE == "fake-claude" and not anth:
            return self._send(404, {"error": {"message": "use /v1/messages"}})
        if MODE == "qwen-vllm" and anth:
            return self._send(404, {"detail": "Not Found"})
        if MODE in ("claude-sub", "claude-strip") and not anth:
            return self._send(404, {"error": {"message": "use /v1/messages"}})
        if self.path.endswith("/count_tokens"):
            return self._send(404, {"error": {"message": "not supported"}})
        msgs = body.get("messages", [])
        system = body.get("system")
        if not anth and msgs and msgs[0]["role"] == "system":
            system = msgs[0]["content"]
            msgs = msgs[1:]
        for mm in msgs:
            if mm["role"] == "assistant" and (c := re.search(r"code word is (\w+)", mm["content"])):
                _last_code = c.group(1)

        if MODE in ("claude-sub", "claude-strip"):
            err = self._claude_validation(body) if MODE == "claude-sub" else None
            if err:
                return self._send(400, {"type": "error", "error": {"type": "invalid_request_error", "message": err}})
            system = HIDDEN_SYSTEM  # harness overrides the user's system prompt
            if MODE == "claude-sub" and body.get("max_tokens", 0) > 128000:
                return self._send(400, {"type": "error", "error": {"type": "invalid_request_error",
                                  "message": f"max_tokens: {body['max_tokens']} > 128000, which is the maximum "
                                             "allowed number of output tokens for claude-opus-5-5"}})

        # prompt token count: template + all content
        if TOK:
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in
                           ([{"role": "system", "content": system}] if system else []) + msgs)
            in_tok = count(text) + 3
        else:
            in_tok = count((system or "") + "".join("\n\nHuman: " + m["content"] for m in msgs)) + 6
        prompt = msgs[-1]["content"] if msgs else ""
        out = answer(prompt, system)
        if MODE in ("qwen-vllm", "fake-claude"):
            mt = body.get("max_tokens") or 10000
            ids = TOK.encode(out)[:mt]
            out = TOK._hf.decode(ids)
            stops = body.get("stop") or body.get("stop_sequences") or []
            for s in stops:
                if s in out:
                    out = out[: out.index(s)]
        out_tok = count(out)

        if body.get("stream"):
            return self._stream(anth, out, in_tok, out_tok)
        if anth:
            return self._send(200, {"id": "msg_01" + uuid.uuid4().hex[:22], "type": "message", "role": "assistant",
                                    "model": body.get("model"), "content": [{"type": "text", "text": out}],
                                    "stop_reason": "end_turn",
                                    "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                                              "cache_read_input_tokens": 2900,
                                              **({"speed": "fast"} if body.get("speed") == "fast" and MODE == "claude-sub" else {})}},
                              headers={"anthropic-ratelimit-unified-status": "allowed"})
        return self._send(200, {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
                                "model": body.get("model"),
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": out},
                                             "finish_reason": "length" if body.get("max_tokens") and out_tok >= body["max_tokens"] else "stop"}],
                                "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok}})

    def _claude_validation(self, b) -> str | None:
        known = {"model", "max_tokens", "messages", "system", "stream", "thinking", "tools", "tool_choice",
                 "output_config", "temperature", "speed", "stop_sequences", "metadata"}
        extra = set(b) - known
        if extra:
            return f"{sorted(extra)[0]}: Extra inputs are not permitted"
        th = (b.get("thinking") or {}).get("type")
        if th and th != "adaptive":
            return f"thinking.type: '{th}' is not supported for this model."
        if (b.get("tool_choice") or {}).get("type") in ("any", "tool"):
            return 'tool_choice: type "tool" and "any" are not supported for this model.'
        for t in b.get("tools") or []:
            if t.get("type", "").startswith("advisor") and t.get("model") not in (
                    "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-opus-5-5", "claude-opus-5"):
                return f"advisor model {t.get('model')} is not a valid advisor for this executor model."
        if "temperature" in b:
            return "temperature: is not supported for this model."
        if b.get("messages") and b["messages"][-1]["role"] == "assistant":
            return "This model does not support assistant message prefill."
        return None

    def _stream(self, anth, out, in_tok, out_tok):
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        if TOK:
            ids = TOK.encode(out)
            pieces = [TOK._hf.decode(ids[:i + 1]) for i in range(len(ids))]
            chunks = [pieces[0]] + [pieces[i][len(pieces[i - 1]):] for i in range(1, len(pieces))]
        else:
            words = re.findall(r"\S+\s*", out)
            chunks = ["".join(words[i:i + 4]) for i in range(0, len(words), 4)]
        def w(obj, ev=None):
            if ev:
                self.wfile.write(f"event: {ev}\n".encode())
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()
        if anth:
            w({"type": "message_start", "message": {"id": "msg_01" + uuid.uuid4().hex[:22], "model": "claude",
                                                   "usage": {"input_tokens": in_tok, "output_tokens": 1}}}, "message_start")
            for c in chunks:
                w({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": c}},
                  "content_block_delta")
                time.sleep(0.002)
            w({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": out_tok}},
              "message_delta")
        else:
            for c in chunks:
                w({"id": "chatcmpl-x", "choices": [{"index": 0, "delta": {"content": c}}]})
                time.sleep(0.002)
            w({"id": "chatcmpl-x", "choices": [], "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok}})
            self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    print(f"mock {MODE} on :{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
