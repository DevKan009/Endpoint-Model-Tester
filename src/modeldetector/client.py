"""Raw HTTP client for the target endpoint.

Deliberately raw (httpx, not an SDK): we need exact headers, raw error
bodies, SSE chunk timing, and the ability to send requests an SDK would
refuse to build.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

REDACT_HEADERS = {"authorization", "x-api-key", "api-key", "cookie", "set-cookie"}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class StreamEvent:
    t: float                 # seconds since request start
    raw: str                 # raw data line payload
    text: str = ""           # text delta, if any
    kind: str = ""           # event type


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    body: Any                # parsed JSON or raw text
    elapsed: float
    ttft: float | None = None
    events: list[StreamEvent] = field(default_factory=list)
    error: str | None = None  # transport error

    @property
    def ok(self) -> bool:
        return self.error is None and 200 <= self.status < 300

    def json(self) -> dict:
        return self.body if isinstance(self.body, dict) else {}

    # ---- normalised accessors (work for both API formats) ----
    def text(self) -> str:
        if self.events:
            return "".join(e.text for e in self.events)
        b = self.json()
        if "content" in b and isinstance(b["content"], list):
            return "".join(str(c.get("text") or "") for c in b["content"]
                           if isinstance(c, dict) and c.get("type") == "text")
        try:
            c = b["choices"][0]["message"].get("content")
            return c if isinstance(c, str) else ""
        except (KeyError, IndexError, TypeError, AttributeError):
            return ""

    def usage(self) -> dict:
        b = self.json()
        u = b.get("usage")
        u = u if isinstance(u, dict) else {}
        if not u and self.events:
            # streaming: anthropic puts usage in message_start / message_delta,
            # openai in the final chunk (if stream_options.include_usage)
            merged: dict = {}
            for e in self.events:
                try:
                    d = json.loads(e.raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(d, dict):
                    if d.get("type") == "message_start" and isinstance(d.get("message"), dict):
                        mu = d["message"].get("usage")
                        if isinstance(mu, dict):
                            merged.update(mu)
                    if isinstance(d.get("usage"), dict):
                        merged.update(d["usage"])
            u = merged
        return u

    def input_tokens(self) -> int | None:
        u = self.usage()
        for k in ("input_tokens", "prompt_tokens"):
            if isinstance(u.get(k), int):
                return u[k]
        return None

    def output_tokens(self) -> int | None:
        u = self.usage()
        for k in ("output_tokens", "completion_tokens"):
            if isinstance(u.get(k), int):
                return u[k]
        return None

    def stop_reason(self) -> str | None:
        b = self.json()
        if "stop_reason" in b:
            return b["stop_reason"]
        try:
            return b["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            pass
        for e in reversed(self.events):
            try:
                d = json.loads(e.raw)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(d, dict):
                if d.get("type") == "message_delta":
                    return (d.get("delta") or {}).get("stop_reason")
                ch = d.get("choices") or []
                if ch and isinstance(ch[0], dict) and ch[0].get("finish_reason"):
                    return ch[0]["finish_reason"]
        return None

    def error_message(self) -> str:
        b = self.body
        if isinstance(b, dict):
            err = b.get("error")
            if isinstance(err, dict):
                return str(err.get("message", ""))
            if isinstance(err, str):
                return err
            return str(b.get("message", ""))
        return str(b)[:2000]


class Client:
    def __init__(self, base_url: str, api_key: str, model: str, api_format: str = "auto",
                 auth_style: str = "auto", log_dir: Path | None = None,
                 max_requests: int = 300, timeout: float = 180.0,
                 extra_headers: dict[str, str] | None = None, max_retries: int = 2):
        self.base = base_url.rstrip("/")
        for suffix in ("/chat/completions", "/messages"):
            if self.base.endswith(suffix):
                self.base = self.base[: -len(suffix)]
        # Append /v1 unless the URL already ends in a version segment (/v1, /v4, /v1beta ...).
        if not re.search(r"/v\d+[a-z0-9]*$", self.base):
            self.base += "/v1"
        self.key = api_key
        self.model = model
        self.format = api_format          # "anthropic" | "openai" | "auto"
        self.auth_style = auth_style
        self.max_requests = max_requests
        self.max_retries = max_retries
        self.n_requests = 0
        self.use_max_completion_tokens = False
        self.records: list[dict] = []
        self.extra_headers = extra_headers or {}
        self.http = httpx.Client(timeout=timeout, follow_redirects=True)
        self.log_path = None
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = log_dir / "raw.jsonl"

    # ------------------------------------------------------------------
    def _headers(self, fmt: str) -> dict[str, str]:
        h = {"content-type": "application/json", **self.extra_headers}
        style = self.auth_style
        if style == "auto":
            style = "both" if fmt == "anthropic" else "bearer"
        if style in ("bearer", "both"):
            h["authorization"] = f"Bearer {self.key}"
        if style in ("x-api-key", "both"):
            h["x-api-key"] = self.key
        if fmt == "anthropic":
            h.setdefault("anthropic-version", "2023-06-01")
        return h

    def _log(self, rec: dict) -> None:
        self.records.append(rec)
        if not self.log_path:
            return
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    @staticmethod
    def _redact(h: dict[str, str]) -> dict[str, str]:
        return {k: ("<redacted>" if k.lower() in REDACT_HEADERS else v) for k, v in h.items()}

    # ------------------------------------------------------------------
    def raw(self, method: str, path: str, body: dict | None = None, fmt: str | None = None,
            stream: bool = False, headers: dict[str, str] | None = None, tag: str = "") -> Response:
        """One logical request. Transient failures (transport error, 429, 5xx) are retried with
        backoff; every attempt is logged. 4xx other than 429 are never retried: validation probes
        depend on seeing those statuses."""
        if self.n_requests >= self.max_requests:
            raise BudgetExceeded(f"request budget of {self.max_requests} reached")
        self.n_requests += 1
        resp = self._attempt(method, path, body, fmt, stream, headers, tag)
        for attempt in range(1, self.max_retries + 1):
            if not self._retryable(resp):
                break
            time.sleep(self._backoff(resp, attempt))
            resp = self._attempt(method, path, body, fmt, stream, headers, f"{tag}:retry{attempt}")
        return resp

    @staticmethod
    def _retryable(resp: "Response") -> bool:
        """429/5xx, or a transport error where the request never reached the server. Read timeouts
        and dropped connections are NOT retried: the server may already have generated (and billed)
        the response."""
        if resp.status == 0:
            return (resp.error or "").startswith(("ConnectError", "ConnectTimeout", "PoolTimeout"))
        return resp.status == 429 or resp.status >= 500

    @staticmethod
    def _backoff(resp: "Response", attempt: int) -> float:
        ra = {k.lower(): v for k, v in resp.headers.items()}.get("retry-after")
        try:
            if ra is not None:
                return min(max(float(ra), 0.0), 30.0)
        except ValueError:
            pass
        return min(2.0 ** attempt, 15.0)

    def _attempt(self, method: str, path: str, body: dict | None, fmt: str | None,
                 stream: bool, headers: dict[str, str] | None, tag: str) -> Response:
        fmt = fmt or self.format
        h = self._headers(fmt)
        if headers:
            h.update(headers)
        url = self.base + path
        t0 = time.perf_counter()
        resp: Response
        try:
            if stream:
                events: list[StreamEvent] = []
                ttft = None
                with self.http.stream(method, url, headers=h, json=body) as r:
                    status, rh = r.status_code, dict(r.headers)
                    if status >= 400:
                        raw_text = r.read().decode("utf-8", "replace")
                        resp = Response(status, rh, _maybe_json(raw_text), time.perf_counter() - t0)
                    else:
                        cur_event = ""
                        for line in r.iter_lines():
                            now = time.perf_counter() - t0
                            if line.startswith("event:"):
                                cur_event = line[6:].strip()
                                continue
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                break
                            txt, kind = _extract_delta(data, cur_event)
                            if txt and ttft is None:
                                ttft = now
                            events.append(StreamEvent(now, data, txt, kind))
                        resp = Response(status, rh, None, time.perf_counter() - t0, ttft, events)
            else:
                r = self.http.request(method, url, headers=h, json=body)
                resp = Response(r.status_code, dict(r.headers), _maybe_json(r.text),
                                time.perf_counter() - t0)
        except (httpx.HTTPError, UnicodeError) as e:
            resp = Response(0, {}, None, time.perf_counter() - t0, error=f"{type(e).__name__}: {e}")
        self._log({
            "tag": tag, "method": method, "url": url, "request_headers": self._redact(h),
            "request_body": body, "status": resp.status, "response_headers": self._redact(resp.headers),
            "response_body": resp.body, "elapsed": resp.elapsed, "ttft": resp.ttft,
            "stream_events": [{"t": e.t, "data": e.raw} for e in resp.events],
            "error": resp.error,
        })
        return resp

    # ------------------------------------------------------------------
    def chat(self, messages: list[dict], max_tokens: int = 256, system: str | None = None,
             stream: bool = False, extra: dict | None = None, model: str | None = None,
             tag: str = "", fmt: str | None = None) -> Response:
        """Send a chat request in whichever format the endpoint speaks.

        `messages` use Anthropic-style roles (user/assistant) with string
        content; translated for OpenAI format.
        """
        fmt = fmt or self.format
        model = model or self.model
        if fmt == "anthropic":
            body: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": messages}
            if system is not None:
                body["system"] = system
            if stream:
                body["stream"] = True
            if extra:
                body.update(extra)
            return self.raw("POST", "/messages", body, fmt, stream, tag=tag)
        msgs = ([{"role": "system", "content": system}] if system is not None else []) + messages
        body = {"model": model, "max_tokens": max_tokens, "messages": msgs}
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        if self.use_max_completion_tokens:
            body["max_completion_tokens"] = body.pop("max_tokens")
        if extra:
            body.update(extra)
        r = self.raw("POST", "/chat/completions", body, fmt, stream, tag=tag)
        if (r.status == 400 and not self.use_max_completion_tokens
                and "max_completion_tokens" in r.error_message()):
            self.use_max_completion_tokens = True
            body["max_completion_tokens"] = body.pop("max_tokens", max_tokens)
            r = self.raw("POST", "/chat/completions", body, fmt, stream, tag=tag + ":retry_mct")
        return r

    def ask(self, prompt: str, **kw) -> Response:
        return self.chat([{"role": "user", "content": prompt}], **kw)

    # ------------------------------------------------------------------
    def detect_format(self) -> str:
        """Figure out which API format the endpoint speaks."""
        if self.format != "auto":
            return self.format
        results = {}
        for fmt in ("anthropic", "openai"):
            r = self.chat([{"role": "user", "content": "Say OK."}], max_tokens=16, fmt=fmt,
                          tag=f"detect_format:{fmt}")
            results[fmt] = r
            if r.ok and r.text().strip():
                self.format = fmt
                return fmt
        # neither returned text: pick the one with a non-404 status
        for fmt, r in results.items():
            if r.status not in (0, 404, 405):
                self.format = fmt
                return fmt
        raise RuntimeError("Endpoint did not respond to either Anthropic or OpenAI format: "
                           + "; ".join(f"{k}: {v.status} {v.error or v.error_message()[:200]}"
                                       for k, v in results.items()))


def _maybe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text


def _extract_delta(data: str, event: str) -> tuple[str, str]:
    try:
        d = json.loads(data)
    except json.JSONDecodeError:
        return "", event
    if not isinstance(d, dict):
        return "", event
    kind = d.get("type") or event
    if kind == "content_block_delta":
        delta = d.get("delta") if isinstance(d.get("delta"), dict) else {}
        if delta.get("type") == "text_delta":
            return delta.get("text", ""), "text_delta"
        return "", delta.get("type", kind)
    ch = d.get("choices")
    if ch and isinstance(ch, list) and isinstance(ch[0], dict):
        delta = ch[0].get("delta") or {}
        c = delta.get("content") if isinstance(delta, dict) else None
        return (c if isinstance(c, str) else ""), "chunk"
    return "", kind
