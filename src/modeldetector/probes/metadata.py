"""Post-pass over every logged request: IDs, headers, leaked model names."""

from __future__ import annotations

import json
import re
from collections import Counter

from .. import hypotheses as H
from ..evidence import Evidence, expand_family
from . import Ctx

KNOWN_HEADERS = {
    "anthropic-ratelimit-": "Anthropic rate-limit headers (forwarded from Anthropic)",
    "anthropic-ratelimit-unified-": "Anthropic *unified* rate-limit headers (reported on subscription traffic)",
    "anthropic-organization-id": "Anthropic organization id",
    "request-id": "request-id header",
    "openai-": "OpenAI headers",
    "x-ratelimit-": "OpenAI-style rate-limit headers",
    "x-oneapi-request-id": "one-api / new-api relay panel",
    "x-new-api-version": "new-api relay panel",
    "x-litellm-": "LiteLLM proxy",
    "llm_provider-": "LiteLLM proxy (provider passthrough)",
    "x-openrouter": "OpenRouter",
    "cf-ray": "Cloudflare",
    "x-amzn-requestid": "AWS (Bedrock?)",
    "x-goog-": "Google",
    "x-vercel-": "Vercel",
}

ID_PREFIXES = [
    (r"^msg_bdrk_", "claude", "Anthropic Messages via Amazon Bedrock"),
    (r"^msg_vrtx_", "claude", "Anthropic Messages via Google Vertex"),
    (r"^msg_01", "claude", "Anthropic first-party message id"),
    (r"^chatcmpl-[A-Za-z0-9]{29}$", "gpt", "OpenAI-style chatcmpl id (29 chars, matches OpenAI)"),
    (r"^chatcmpl-", None, "generic chatcmpl id (converters emit these too)"),
    (r"^gen-", None, "OpenRouter generation id"),
    (r"^resp_", "gpt", "OpenAI Responses id"),
]


def _match_model(text: str) -> list[str]:
    hits = []
    for pat, hyp in H.MODEL_ID_PATTERNS:
        if re.search(pat, text, re.I):
            hits.append(hyp)
    # Most specific claude match first; drop generic families if a claude model matched
    return hits


def run(ctx: Ctx) -> list[Evidence]:
    recs = ctx.client.records
    requested = ctx.client.model.lower()
    full_ids: list[str] = []
    models, header_names, fps = Counter(), Counter(), Counter()
    leaks: list[tuple[str, str]] = []
    for rec in recs:
        body = rec.get("response_body")
        for k in (rec.get("response_headers") or {}):
            header_names[k.lower()] += 1
        bodies = [body] if isinstance(body, dict) else []
        for ev in rec.get("stream_events") or []:
            if ev["data"].startswith("{") and ('"message_start"' in ev["data"] or '"id"' in ev["data"][:40]):
                try:
                    d = json.loads(ev["data"])
                    bodies.append(d.get("message", d))
                except json.JSONDecodeError:
                    pass
                break
        for b in bodies:
            if b.get("id"):
                full_ids.append(str(b["id"]))
            if b.get("model"):
                models[str(b["model"])] += 1
            if b.get("system_fingerprint"):
                fps[str(b["system_fingerprint"])] += 1
            err = b.get("error")
            msg = err.get("message") if isinstance(err, dict) else (err if isinstance(err, str) else "")
            if msg:
                for m in re.findall(r"[A-Za-z0-9._:/-]*(?:claude|gpt|qwen|deepseek|llama|gemini|glm|kimi|"
                                    r"mistral|grok|minimax)[A-Za-z0-9._:/-]*", msg, re.I):
                    if m.lower() != requested:
                        leaks.append((m, "error message"))
    for m in models:
        if m.lower() != requested:
            leaks.append((m, "response.model field"))

    out: list[Evidence] = []
    # ---- response id format ----
    id_fams = Counter()
    id_notes = set()
    for i in full_ids:
        for pat, fam, note in ID_PREFIXES:
            if re.search(pat, i):
                id_notes.add(note)
                if fam:
                    id_fams[fam] += 1
                break
    if id_fams:
        fam, n = id_fams.most_common(1)[0]
        ll = expand_family({fam: 1.5})  # weak-moderate: relays can rewrite ids
        out.append(Evidence("metadata", "id_format", f"response ids look like: {'; '.join(sorted(id_notes))}",
                            ll, details={"sample_ids": full_ids[:5]}))
    else:
        out.append(Evidence("metadata", "id_format",
                            f"response ids: {'; '.join(sorted(id_notes)) or 'none/unrecognised'}",
                            usable=False, details={"sample_ids": full_ids[:5]}))

    # ---- leaked model ids ----
    if leaks:
        ll: dict[str, float] = {}
        seen = []
        for name, where in leaks:
            hyps = _match_model(name)
            claude_specific = [h for h in hyps if h.startswith("claude:")]
            for h in (claude_specific[:1] or hyps[:1]):
                ll[h] = ll.get(h, 0.0) + 3.0
                if h.startswith("claude:"):
                    # also lift the whole Claude family a bit
                    for ch in H.CLAUDE_HYPS:
                        ll[ch] = max(ll.get(ch, 0.0), 1.0) if ch != h else ll[ch]
            seen.append(f"{name} ({where})")
        out.append(Evidence("metadata", "leaked_model_id",
                            "model names differing from the requested one appeared: " + ", ".join(sorted(set(seen))[:6]),
                            {h: min(v, 6.0) for h, v in ll.items()}, details={"leaks": leaks[:20]}))

    # ---- headers ----
    found = {}
    for prefix, desc in KNOWN_HEADERS.items():
        names = sorted(h for h in header_names if h.startswith(prefix))
        if names:
            found[desc] = names
    ll = {}
    if any(k.startswith("anthropic-") for k in header_names):
        ll = expand_family({"claude": 1.0})
    ctx.obs["header_names"] = sorted(header_names)
    ctx.obs["header_hits"] = found
    out.append(Evidence("metadata", "headers",
                        "headers: " + ("; ".join(found) if found else "nothing identifying"),
                        ll, usable=bool(ll), details={"found": found, "all": sorted(header_names)}))
    if fps:
        out.append(Evidence("metadata", "system_fingerprint",
                            f"system_fingerprint present ({', '.join(list(fps)[:3])}) — OpenAI-style backends set this",
                            expand_family({"gpt": 0.7}), details={"values": list(fps)}))
    ctx.obs["response_models"] = dict(models)
    return out
