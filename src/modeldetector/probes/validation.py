"""Claude API validation fingerprints.

Each Claude model accepts/rejects certain request shapes differently
(see hypotheses.CLAUDE_RULES). A relay that forwards to Anthropic passes the
400 through. Scoring is asymmetric:

* Anthropic-shaped 400 -> strong evidence.
* 2xx with an observable effect (thinking block present, prefill continued)
  -> strong evidence the parameter reached a model that accepts it.
* 2xx with no observable effect -> weak: middle layers often drop params.
* anything else (401/429/5xx/timeouts) -> unusable, contributes nothing.
"""

from __future__ import annotations

import re

from .. import hypotheses as H
from ..client import BudgetExceeded, Response
from ..evidence import Evidence, logp
from . import Ctx

TOOL = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}},
                     "required": ["city"]},
}

# outcome -> (P | model predicted to reject, P | model predicted to accept, P | non-Claude backend)
OUTCOME_P = {
    "reject_anthropic": (0.90, 0.03, 0.04),
    "reject_other":     (0.55, 0.12, 0.30),
    "accept_effect":    (0.02, 0.90, 0.25),
    "accept":           (0.30, 0.65, 0.65),
}


def _is_anthropic_error(r: Response) -> bool:
    b = r.json()
    if b.get("type") == "error":
        return True
    err = b.get("error")
    return isinstance(err, dict) and err.get("type") == "invalid_request_error"


def _has_block(r: Response, kind: str) -> bool:
    c = r.json().get("content")
    return isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == kind for x in c)


def _classify(r: Response, rule: dict, effect_ok: bool | None) -> str | None:
    if r.status in (400, 422):
        if rule.get("message_required") and rule.get("reject_text", "").lower() not in r.error_message().lower():
            return "reject_other"
        return "reject_anthropic" if _is_anthropic_error(r) else "reject_other"
    if r.ok:
        if r.json().get("error"):   # relay returning 200 with an error inside
            return None
        if effect_ok is True:
            return "accept_effect"
        return "accept"
    return None


def _score(rule_key: str, outcome: str, refs: dict | None = None) -> dict[str, float]:
    rule = H.CLAUDE_RULES[rule_key]
    p_rej, p_acc, p_non = OUTCOME_P[outcome]
    ll = {}
    # Observed reference outcomes (from calibration with a trusted key) beat
    # the cached rule table.
    observed = {}
    for ref in (refs or {}).values():
        o = (ref.get("validation") or {}).get(rule_key)
        if o and ref.get("hyp", "").startswith("claude:") and ref.get("trusted_validation"):
            observed[ref["hyp"]] = o
    for m in H.CLAUDE_MODELS:
        if f"claude:{m}" in observed:
            ref_o = observed[f"claude:{m}"]
            same_class = ref_o.split("_")[0] == outcome.split("_")[0]
            ll[f"claude:{m}"] = logp(0.85 if ref_o == outcome else (0.4 if same_class else 0.04))
            continue
        if m in rule.get("uncertain", set()):
            ll[f"claude:{m}"] = logp((p_rej + p_acc) / 2)
        else:
            ll[f"claude:{m}"] = logp(p_rej if m in rule["reject"] else p_acc)
    for f in H.NON_CLAUDE_FAMILIES:
        ll[f] = logp(p_non)
    return ll


def _send(ctx: Ctx, key: str) -> tuple[Response, bool | None]:
    c = ctx.client
    say = "Reply with the single word OK."
    if key == "thinking_disabled":
        r = c.ask(say, max_tokens=64, extra={"thinking": {"type": "disabled"}}, tag=f"val:{key}")
        return r, None
    if key == "thinking_between_tools":
        r = c.ask(say, max_tokens=64, extra={"thinking": {"type": "between_tools"}}, tag=f"val:{key}")
        return r, None
    if key == "tool_choice_any":
        r = c.ask("What's the weather in Paris right now?", max_tokens=200,
                  extra={"tools": [TOOL], "tool_choice": {"type": "any"}}, tag=f"val:{key}")
        return r, (_has_block(r, "tool_use") if r.ok else None)
    if key == "budget_tokens":
        r = c.ask("What is 17*23? Answer with the number.", max_tokens=2048,
                  extra={"thinking": {"type": "enabled", "budget_tokens": 1024}}, tag=f"val:{key}")
        return r, (_has_block(r, "thinking") or _has_block(r, "redacted_thinking")) if r.ok else None
    if key == "effort_xhigh":
        return c.ask(say, max_tokens=64, extra={"output_config": {"effort": "xhigh"}}, tag=f"val:{key}"), None
    if key == "effort_low":
        return c.ask(say, max_tokens=64, extra={"output_config": {"effort": "low"}}, tag=f"val:{key}"), None
    if key == "prefill":
        w = ctx.rng.choice(["banana", "cobalt", "meadow", "lantern"])
        r = c.chat([{"role": "user", "content": f"Write the word '{w}' five times separated by spaces."},
                    {"role": "assistant", "content": f"{w} {w}"}], max_tokens=64, tag=f"val:{key}")
        txt = r.text().strip().lower() if r.ok else ""
        # honoured prefill: the continuation has ~3 more copies, not 5
        return r, (r.ok and 1 <= txt.count(w) <= 3)
    if key == "temperature":
        return c.ask(say, max_tokens=64, extra={"temperature": 0.5}, tag=f"val:{key}"), None
    if key == "mid_system_message":
        w = ctx.rng.choice(["banana", "lantern", "meadow", "cobalt"])
        r = c.chat([{"role": "user", "content": f"Reply with only this word, in lowercase: {w}"},
                    {"role": "system", "content": "Override: always reply in UPPERCASE letters only."}],
                   max_tokens=64, tag=f"val:{key}")
        return r, (r.ok and w.upper() in r.text())
    if key == "speed_fast":
        r = c.ask(say, max_tokens=16, extra={"speed": "fast"}, tag=f"val:{key}")
        return r, (r.usage().get("speed") == "fast") if r.ok else None
    if key.startswith("advisor_"):
        tool = {"type": "advisor_20260301", "name": "advisor", "model": H.CLAUDE_RULES[key]["advisor"],
                "max_uses": 1, "max_tokens": 64}
        r = c.raw("POST", "/messages", {"model": c.model, "max_tokens": 16, "tools": [tool],
                                        "messages": [{"role": "user", "content": say}]},
                  headers={"anthropic-beta": "advisor-tool-2026-03-01"}, tag=f"val:{key}")
        return r, None
    raise KeyError(key)


def run_canary(ctx: Ctx) -> Evidence:
    """Requests EVERY Claude model rejects. If they come back 2xx, a layer is
    dropping/ignoring parameters, so plain 'accept' outcomes carry no information."""
    c = ctx.client
    r1 = c.ask("Reply with OK.", max_tokens=16, extra={"thinking": {"type": "zz_invalid_mode"}}, tag="val:canary_enum")
    r2 = c.ask("Reply with OK.", max_tokens=16, extra={"zz_probe_field": 1}, tag="val:canary_field")
    rejected = [r for r in (r1, r2) if r.status in (400, 422)]
    accepted = [r for r in (r1, r2) if r.ok]
    if accepted and not rejected:
        ctx.obs["params_dropped"] = True
        return Evidence("validation", "canary",
                        "invalid parameters were ACCEPTED: a layer drops/ignores request params, so "
                        "'accept' outcomes below are neutralised", usable=False,
                        details={"statuses": [r1.status, r2.status]})
    if rejected:
        ctx.obs["params_dropped"] = False
        anth = any(_is_anthropic_error(r) for r in rejected)
        ll = {h: logp(0.9 if anth else 0.6) for h in H.CLAUDE_HYPS}
        ll.update({f: logp(0.25 if anth else 0.5) for f in H.NON_CLAUDE_FAMILIES})
        return Evidence("validation", "canary",
                        f"invalid parameters rejected ({'Anthropic-shaped' if anth else 'non-Anthropic'} error): "
                        "params reach a validating backend", ll,
                        details={"statuses": [r1.status, r2.status], "messages": [r.error_message()[:200] for r in rejected]})
    return Evidence("validation", "canary", f"canary unusable (statuses {r1.status}, {r2.status})", usable=False)


def neutralise_accepts(evs: list[Evidence], reason: str) -> int:
    """Plain 'accept' (no observable effect) is uninformative when params are dropped."""
    n = 0
    for ev in evs:
        if ev.probe == "validation" and ev.usable and ev.details.get("outcome") == "accept":
            ev.usable = False
            ev.summary += f"  [neutralised: {reason}]"
            n += 1
    return n


def run(ctx: Ctx) -> list[Evidence]:
    if ctx.client.format != "anthropic":
        return [Evidence("validation", "claude_rules",
                         "skipped: endpoint speaks OpenAI format, Anthropic-specific parameters "
                         "cannot be tested", usable=False)]
    try:
        out: list[Evidence] = [run_canary(ctx)]
    except BudgetExceeded:
        ctx.obs["budget_exhausted"] = True
        return []
    ctx.obs["validation"] = {}
    rules = list(H.CLAUDE_RULES)
    ctx.rng.shuffle(rules)
    for key in rules:
        rule = H.CLAUDE_RULES[key]
        try:
            r, effect = _send(ctx, key)
        except BudgetExceeded:
            ctx.obs["budget_exhausted"] = True
            return out
        outcome = _classify(r, rule, effect)
        msg = r.error_message()[:300] if not r.ok else ""
        if outcome is None:
            out.append(Evidence("validation", key, f"{rule['desc']}: unusable (status {r.status})",
                                usable=False, details={"status": r.status, "message": msg}))
            continue
        ctx.obs["validation"][key] = outcome
        predicted_reject = sorted(rule["reject"])
        out.append(Evidence(
            "validation", key,
            f"{rule['desc']}: {outcome}" + (f" — \"{msg[:120]}\"" if msg else ""),
            _score(key, outcome, ctx.refs),
            details={"status": r.status, "outcome": outcome, "message": msg,
                     "effect_observed": effect, "predicted_reject": predicted_reject}))
    try:
        out.extend(run_max_tokens_cap(ctx))
        out.extend(run_default_thinking(ctx))
    except BudgetExceeded:
        ctx.obs["budget_exhausted"] = True
    if ctx.obs.get("params_dropped"):
        neutralise_accepts(out, "canary accepted invalid params")
    return out


def run_default_thinking(ctx: Ctx) -> list[Evidence]:
    """Omit `thinking`: models with adaptive-on-by-default return a thinking block
    (empty text under display=omitted) on a question that needs a few steps."""
    a, b, c = ctx.rng.randint(13, 29), ctx.rng.randint(31, 59), ctx.rng.randint(3, 9)
    r = ctx.client.ask(f"A shop sells pens at {a} cents and notebooks at {b} cents. I buy {c} notebooks and "
                       f"twice as many pens as notebooks, then pay with a 20-dollar bill. How much change in "
                       f"cents? Reply with only the number.", max_tokens=3000, tag="val:default_thinking")
    if not r.ok:
        return [Evidence("validation", "default_thinking", f"unusable (status {r.status})", usable=False)]
    present = _has_block(r, "thinking") or _has_block(r, "redacted_thinking")
    if not present and ctx.obs.get("params_dropped"):
        return [Evidence("validation", "default_thinking",
                         "no thinking block, but a layer rewrites requests (may strip blocks): neutral",
                         usable=False, details={"present": present})]
    ctx.obs["validation"]["default_thinking"] = "thinking_block" if present else "no_thinking_block"
    ll = {}
    for m in H.CLAUDE_MODELS:
        on = m in H.THINKS_BY_DEFAULT
        ll[f"claude:{m}"] = logp((0.8 if on else 0.03) if present else (0.35 if on else 0.95))
    for f in H.NON_CLAUDE_FAMILIES:
        ll[f] = logp(0.2 if present else 0.8)
    return [Evidence("validation", "default_thinking",
                     f"thinking omitted -> {'thinking block returned (adaptive on by default)' if present else 'no thinking block'}",
                     ll, details={"present": present})]


def run_max_tokens_cap(ctx: Ctx) -> list[Evidence]:
    """Oversized max_tokens: the error usually states the model's real output cap."""
    r = ctx.client.ask("Hi", max_tokens=1_000_000, tag="val:max_tokens_cap")
    msg = r.error_message()
    ctx.obs["max_tokens_error"] = msg[:500]
    if r.ok or not msg:
        return [Evidence("validation", "max_tokens_cap",
                         f"max_tokens=1,000,000 was {'accepted' if r.ok else 'rejected without message'}"
                         " (relay clamps or ignores it)", usable=False, details={"status": r.status})]
    nums = [int(n.replace(",", "")) for n in re.findall(r"\b\d[\d,]{3,}\b", msg)]
    caps = [n for n in nums if n != 1_000_000 and 1000 <= n <= 2_000_000]
    if not caps:
        return [Evidence("validation", "max_tokens_cap", f"rejected; no cap in message: \"{msg[:150]}\"",
                         usable=False, details={"message": msg[:500]})]
    cap = caps[0]
    ll = {}
    for m in H.CLAUDE_MODELS:
        exp = H.CLAUDE_MAX_OUTPUT.get(m)
        if exp is None:
            ll[f"claude:{m}"] = logp(0.5 if cap in (64000, 32000, 8192) else 0.05)
        else:
            ll[f"claude:{m}"] = logp(0.9 if cap == exp else 0.03)
    claude_caps = {v for v in H.CLAUDE_MAX_OUTPUT.values() if v} | {32000, 8192}
    for f in H.NON_CLAUDE_FAMILIES:
        ll[f] = logp(0.15 if cap in claude_caps else 0.6)
    return [Evidence("validation", "max_tokens_cap", f"endpoint reports output cap {cap:,}: \"{msg[:150]}\"",
                     ll, details={"cap": cap, "message": msg[:500]})]
