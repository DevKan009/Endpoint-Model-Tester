"""Orchestrates detection and calibration runs."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import evidence as E
from . import tokenizers_registry as TR
from .client import BudgetExceeded, Client
from .probes import Ctx
from .probes import behavior, identity, metadata, sublayer, tokenizer, validation

REFS_DIR = Path("refs")
RUNS_DIR = Path("runs")


@dataclass
class Target:
    base_url: str
    api_key: str
    model: str
    api_format: str = "auto"
    auth_style: str = "auto"
    label: str = "target"


@dataclass
class Options:
    check_sublayer: bool = True
    check_model: bool = True
    n_strings: int = 12
    n_dist: int = 8
    capability: bool = True
    budget: int = 150
    seed: int | None = None
    exclude_refs: set[str] = field(default_factory=set)
    url_guard: object = None         # callable(url) that raises to block a request (web deployments)


def load_refs(exclude: set[str] = frozenset()) -> dict:
    refs = {}
    if REFS_DIR.exists():
        for p in sorted(REFS_DIR.glob("*.json")):
            if p.stem in exclude:
                continue
            try:
                refs[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
    return refs


def _make_ctx(t: Target, opts: Options, run_dir: Path) -> Ctx:
    seed = opts.seed if opts.seed is not None else random.SystemRandom().randint(0, 2**31)
    client = Client(t.base_url, t.api_key, t.model, t.api_format, t.auth_style,
                    log_dir=run_dir, max_requests=opts.budget)
    if opts.url_guard is not None:
        client.http.event_hooks["request"].append(lambda req: opts.url_guard(str(req.url)))
    return Ctx(client=client, seed=seed, rng=random.Random(seed), tokenizers=TR.load_all(cache=True),
               refs=load_refs(opts.exclude_refs))


def detect(t: Target, opts: Options, log=print, run_dir: Path | None = None) -> dict:
    run_dir = run_dir or RUNS_DIR / time.strftime("%Y%m%d-%H%M%S")
    ctx = _make_ctx(t, opts, run_dir)
    log(f"[setup] {len(ctx.tokenizers)} local tokenizers, {len(ctx.refs)} reference fingerprints, seed {ctx.seed}")
    fmt = ctx.client.detect_format()
    log(f"[setup] endpoint speaks {fmt} format")
    evs: list[E.Evidence] = []
    sub = None
    steps = []
    if opts.check_model:
        steps += [
            ("token counts", lambda: tokenizer.run_counts(ctx, k=opts.n_strings)),
            ("stream chunks", lambda: tokenizer.run_stream_boundaries(ctx)),
            ("claude validation rules", lambda: validation.run(ctx)),
            ("self-report", lambda: identity.run(ctx)),
            ("behaviour", lambda: behavior.run(ctx, n_dist=opts.n_dist, do_capability=opts.capability)),
        ]
    elif opts.check_sublayer:
        steps += [("stream chunks", lambda: tokenizer.run_stream_boundaries(ctx))]
    for name, fn in steps:
        log(f"[probe] {name} ...")
        try:
            evs.extend(fn())
        except BudgetExceeded as e:
            log(f"[budget] {e}; stopping probes")
            ctx.obs["budget_exhausted"] = True
            break
        except Exception as e:  # one broken probe must not discard the whole run
            log(f"[probe] {name} crashed: {type(e).__name__}: {e}")
            evs.append(E.Evidence("runner", name.replace(" ", "_"), f"probe crashed: {type(e).__name__}: {e}",
                                  usable=False))
        if ctx.obs.get("budget_exhausted"):
            log("[budget] request budget exhausted; skipping remaining probes")
            break
    try:
        evs.extend(metadata.run(ctx))
    except Exception as e:
        log(f"[probe] metadata crashed: {type(e).__name__}: {e}")
        evs.append(E.Evidence("runner", "metadata", f"probe crashed: {type(e).__name__}: {e}", usable=False))
    if opts.check_sublayer:
        log("[probe] sub-to-API layer checks ...")
        try:
            sub = sublayer.run(ctx)
        except BudgetExceeded as e:
            log(f"[budget] {e}")
        except Exception as e:
            log(f"[probe] sub-to-API checks crashed: {type(e).__name__}: {e}")
            sub = {"score": 0, "verdict": f"checks crashed: {type(e).__name__}: {e}", "checks": []}
    # A rejected canary proves request params reach a validating backend, so
    # only fall back to the sub-to-API verdict when the canary didn't prove that.
    if sub and ctx.obs.get("params_dropped") is not False:
        flagged = {c["name"] for c in sub["checks"] if c["result"] == "flag"}
        if sub["score"] >= 6 or flagged & {"max_tokens", "system_prompt", "stop_sequences"}:
            n = validation.neutralise_accepts(evs, "sub-to-API layer rewrites requests")
            if n:
                log(f"[score] neutralised {n} 'accept' validation outcomes (rewriting layer detected)")
    post = E.combine(evs)
    fam = E.family_posterior(post)
    cm = E.claude_model_posterior(post)
    flags: list[str] = []
    n_tok_loaded = len(ctx.tokenizers)
    if n_tok_loaded < len(TR.TOKENIZERS):
        missing = sorted(s.key for s in TR.TOKENIZERS if s.key not in ctx.tokenizers)
        flags.append(f"only {n_tok_loaded}/{len(TR.TOKENIZERS)} local tokenizers loaded (missing: {', '.join(missing)}): "
                     "families without a loaded tokenizer cannot be excluded, so 'Claude by elimination' is weaker "
                     "(run `modeldetector tokenizers`)")
    if ctx.obs.get("budget_exhausted"):
        flags.append(f"request budget ({opts.budget}) exhausted: later probes were skipped or cut short, so the "
                     "result rests on partial evidence (raise --budget)")
    if ctx.obs.get("usage_not_scaling"):
        flags.append("endpoint's usage.input_tokens does not scale with input (fixed/fabricated): token-count "
                     "evidence was discarded")
    # Metadata/identity are forgeable, so a verdict needs at least one usable tokenizer, validation or behaviour signal.
    informative = [ev for ev in evs if ev.usable and ev.loglik and ev.strength() > 0
                   and ev.probe in ("tokenizer", "validation", "behavior")]
    verdict = "n/a" if not opts.check_model else ("ok" if informative else "inconclusive")
    if verdict == "inconclusive":
        flags.append("INCONCLUSIVE: no usable tokenizer/validation/behaviour evidence (rate limits, errors or fixed "
                     "usage?); no percentages are reported because they would only reflect the prior")
    flags = consistency_flags(ctx, fam) + flags if verdict == "ok" else flags
    report = {
        "verdict": verdict,
        "tokenizers_loaded": n_tok_loaded,
        "target": {"base_url": t.base_url, "model": t.model, "format": fmt},
        "seed": ctx.seed, "requests_used": ctx.client.n_requests,
        "references_loaded": sorted(ctx.refs),
        "calibrated": any(ev.calibrated for ev in evs),
        "family_posterior": fam if opts.check_model else None,
        "claude_model_posterior": cm if opts.check_model else None,
        "evidence": [ev.__dict__ for ev in evs],
        "sublayer": sub,
        "flags": flags,
        "observations": ctx.obs,
        "run_dir": str(run_dir),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    return report


def consistency_flags(ctx: Ctx, fam: dict) -> list[str]:
    flags = []
    top = next(iter(fam)) if fam else None
    if ctx.obs.get("usage_matches_tiktoken") and top == "claude":
        flags.append("usage counts match tiktoken exactly while other signals say Claude: the relay is probably "
                     "ESTIMATING usage locally (and may bill you on estimates)")
    if ctx.obs.get("usage_matches_tiktoken") and top == "gpt":
        flags.append("tiktoken match could also mean relay-estimated usage; check stream-chunk and validation evidence")
    claimed = " ".join(ctx.obs.get("self_reports") or []).lower()
    if top and top != "claude" and ("claude" in claimed or "anthropic" in claimed):
        flags.append(f"model CLAIMS to be Claude but technical signals point to '{top}'")
    return flags


# ---------------------------------------------------------------------------
def calibrate(t: Target, hyp: str, opts: Options, trusted_validation: bool, log=print) -> Path:
    """Record a reference fingerprint for an endpoint whose model is known."""
    run_dir = RUNS_DIR / ("calib-" + t.label + "-" + time.strftime("%Y%m%d-%H%M%S"))
    opts.budget = max(opts.budget, 260)
    ctx = _make_ctx(t, opts, run_dir)
    fmt = ctx.client.detect_format()
    log(f"[calibrate] {t.label} ({hyp}) speaks {fmt}")
    ref: dict = {"label": t.label, "hyp": hyp, "model": t.model, "base_url": t.base_url, "format": fmt,
                 "trusted_validation": trusted_validation, "created": time.strftime("%Y-%m-%d %H:%M")}
    # full tokenizer pool
    base = [ctx.ask(tokenizer._content(None), max_tokens=16, tag="cal:base").input_tokens() for _ in range(2)]
    if base[0] is not None and base[0] == base[1]:
        diffs = {}
        for i, s in enumerate(tokenizer.POOL + tokenizer.SPECIAL_STRINGS):
            it = ctx.ask(tokenizer._content(s), max_tokens=16, tag=f"cal:s{i}").input_tokens()
            if it is not None:
                diffs[s] = it - base[0]
        # Some gateways *estimate* usage with tiktoken; such counts say nothing about the
        # real tokenizer and would poison the reference.
        for tk in ("o200k", "cl100k"):
            if tk in ctx.tokenizers and diffs:
                same = sum(tokenizer.expected_diff(ctx.tokenizers[tk], s) == d for s, d in diffs.items())
                if same / len(diffs) >= 0.9 and not hyp.startswith("gpt"):
                    log(f"[calibrate] WARNING: counts match {tk} on {same}/{len(diffs)} strings -> the gateway "
                        "estimates usage; dropping token counts from this reference")
                    diffs = {}
                    ref["token_diffs_dropped"] = f"matched {tk}"
                    break
        if diffs and not tokenizer.usage_scales({k: v for k, v in diffs.items() if k in tokenizer.POOL_SET}):
            log("[calibrate] WARNING: reported input_tokens do not scale with input -> dropping token counts")
            diffs = {}
            ref["token_diffs_dropped"] = "usage does not scale with input"
        ref["token_diffs"] = diffs
        log(f"[calibrate] recorded {len(diffs)} token counts")
    else:
        log(f"[calibrate] usage unusable for token counts: {base}")
    tokenizer.run_stream_boundaries(ctx)
    ref["stream"] = ctx.obs.get("stream")
    if fmt == "anthropic":
        validation.run(ctx)
        ref["validation"] = ctx.obs.get("validation")
        ref["max_tokens_error"] = ctx.obs.get("max_tokens_error")
    ref["distributions"] = behavior.sample_distributions(ctx, opts.n_dist)
    ref["capability"] = behavior.run_capability(ctx)
    s = ref["stream"] or {}
    if s.get("output_tokens") and s.get("last_t") and s.get("first_chunk_t") is not None:
        dur = s["last_t"] - s["first_chunk_t"]
        ref["tps"] = s["output_tokens"] / dur if dur > 0.2 else None
    identity.run(ctx)
    ref["self_reports"] = ctx.obs.get("self_reports")
    ref["claimed_cutoff"] = ctx.obs.get("claimed_cutoff")
    REFS_DIR.mkdir(exist_ok=True)
    out = REFS_DIR / f"{t.label}.json"
    out.write_text(json.dumps(ref, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"[calibrate] saved {out} ({ctx.client.n_requests} requests)")
    return out
