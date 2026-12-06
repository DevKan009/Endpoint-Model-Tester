"""Tokenizer fingerprinting.

1. Differential prompt-token counts: usage(P + s + Q) - usage(P + Q) is the
   token cost of `s` under the backend's tokenizer (chat-template overhead
   cancels). Compared against every local tokenizer and against calibrated
   reference counts (e.g. real Claude) for the same pool strings.
2. Stream chunk boundaries: per-token streaming backends emit chunk
   boundaries that must coincide with their tokenizer's token boundaries.
"""

from __future__ import annotations

import math

from .. import hypotheses as H
from .. import probe_strings as ps
from ..client import BudgetExceeded
from ..evidence import Evidence
from . import Ctx

POOL_SEED = 271828
POOL = ps.generate(seed=POOL_SEED, n=60)
SPECIAL_STRINGS = [
    "<|im_start|>user", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|start_header_id|>",
    "<｜end▁of▁sentence｜>", "<｜User｜>", "[INST]", "[/INST]", "<start_of_turn>",
    "<end_of_turn>", "<|user|>", "[gMASK]", "<|im_user|>", "<|start|>", "<|message|>",
]
PREFIX = "Reply with only the word OK. Ignore this data:"
SUFFIX = "End of data."

POOL_SET = set(POOL)   # special strings are excluded from the usage-scaling check: sanitising relays legitimately give 0 for them

P_HIT = 0.93       # P(exact count match | backend uses this tokenizer)


def _content(s: str | None) -> str:
    return f"{PREFIX} {SUFFIX}" if s is None else f"{PREFIX} {s} {SUFFIX}"


def usage_scales(diffs: dict) -> bool:
    """False when reported input-token counts do not respond to the input (constant, zero or
    negative differentials): the relay is faking/fixing `usage`, so counts say nothing about the
    tokenizer. Without this guard every listed tokenizer is rejected and Claude wins 'by elimination'."""
    vals = list(diffs.values())
    if len(vals) < 5:
        return True
    nonpos = sum(1 for v in vals if v <= 0)
    return not (len(set(vals)) == 1 or nonpos > max(2, len(vals) // 4))


def expected_diff(tok, s: str) -> int:
    return tok.count(_content(s)) - tok.count(_content(None))


def _logsumexp_mean(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals) / len(vals))


def run_counts(ctx: Ctx, k: int = 12, n_special: int = 3) -> list[Evidence]:
    rng = ctx.rng
    strings = rng.sample(POOL, k) + rng.sample(SPECIAL_STRINGS, n_special)
    rng.shuffle(strings)

    base1 = ctx.ask(_content(None), max_tokens=16, tag="tok:base1")
    base2 = ctx.ask(_content(None), max_tokens=16, tag="tok:base2")
    b1, b2 = base1.input_tokens(), base2.input_tokens()
    ctx.obs["baseline_input_tokens"] = b1
    if b1 is None or b2 is None:
        return [Evidence("tokenizer", "token_counts", "endpoint returns no usable usage.input_tokens",
                         usable=False, details={"status": base1.status, "err": base1.error_message()[:300]})]
    if b1 != b2:
        return [Evidence("tokenizer", "token_counts",
                         f"identical requests reported different input tokens ({b1} vs {b2}); "
                         "usage is noisy or the relay injects variable content", usable=False,
                         details={"b1": b1, "b2": b2})]

    observed: dict[str, int] = {}
    for i, s in enumerate(strings):
        try:
            r = ctx.ask(_content(s), max_tokens=16, tag=f"tok:s{i}")
        except BudgetExceeded:
            ctx.obs["budget_exhausted"] = True
            break
        it = r.input_tokens()
        if it is not None:
            observed[s] = it - b1
    ctx.obs["token_diffs"] = observed
    if len(observed) < 5:
        return [Evidence("tokenizer", "token_counts", f"only {len(observed)} usable counts", usable=False)]
    if not usage_scales({k: v for k, v in observed.items() if k in POOL_SET}):
        ctx.obs["usage_not_scaling"] = True
        return [Evidence("tokenizer", "token_counts",
                         "reported input_tokens do not scale with the input (constant/zero differences): usage is "
                         "fixed or fabricated, so token counts carry no information", usable=False,
                         details={"observed": observed})]

    # Expected counts under every local tokenizer
    exp = {key: {s: expected_diff(t, s) for s in observed} for key, t in ctx.tokenizers.items()}
    # Reference (calibrated) tokenizers, e.g. real Claude
    ref_exp: dict[str, dict[str, int]] = {}
    for label, ref in ctx.refs.items():
        diffs = ref.get("token_diffs") or {}
        common = {s: diffs[s] for s in observed if s in diffs}
        if len(common) >= 5:
            ref_exp[label] = common

    all_exp = {**{f"local:{k}": v for k, v in exp.items()}, **{f"ref:{k}": v for k, v in ref_exp.items()}}
    n_tok = len(all_exp)

    def ll_for(e: dict[str, int]) -> tuple[float, int, int]:
        ll, hits, n = 0.0, 0, 0
        for s, d in observed.items():
            if s not in e:
                continue
            n += 1
            if e[s] == d:
                hits += 1
                same = sum(1 for v in all_exp.values() if v.get(s) == d)
                q = (same + 0.5) / (n_tok + 1)
                ll += math.log(P_HIT / q)
            else:
                ll += math.log(1 - P_HIT)
        return ll, hits, n

    per_tok = {}
    for key, e in all_exp.items():
        ll, hits, n = ll_for(e)
        per_tok[key] = {"ll": round(ll, 2), "hits": hits, "n": n}

    # Aggregate to hypotheses. Baseline (unknown tokenizer) = 0.
    by_hyp: dict[str, list[float]] = {}
    for key, t in ctx.tokenizers.items():
        for fam in t.spec.families:
            hyp = H.TOKENIZER_FAMILY_TO_HYP.get(fam)
            if hyp:
                by_hyp.setdefault(hyp, []).append(per_tok[f"local:{key}"]["ll"])
    for label in ref_exp:
        hyp = ctx.refs[label].get("hyp")
        if hyp:
            by_hyp.setdefault(hyp, []).append(per_tok[f"ref:{label}"]["ll"])
            # same tokenizer generation -> share the evidence within Claude
            if hyp.startswith("claude:"):
                m = hyp.split(":", 1)[1]
                for gen, members in H.CLAUDE_TOKENIZER_GEN.items():
                    if m in members:
                        for other in members:
                            if f"claude:{other}" != hyp:
                                by_hyp.setdefault(f"claude:{other}", []).append(per_tok[f"ref:{label}"]["ll"])

    loglik = {h: 0.0 for h in H.ALL_HYPS}
    for hyp, lls in by_hyp.items():
        v = _logsumexp_mean(lls)
        # tiktoken-family matches may be relay-side *estimates*: damp them
        if hyp in ("gpt", "phi"):
            v *= 0.6
        loglik[hyp] = max(v, -30.0)

    best = max(per_tok.items(), key=lambda kv: kv[1]["ll"])
    exact = [k for k, v in per_tok.items() if v["n"] and v["hits"] == v["n"]]
    if exact:
        summary = f"token counts match {', '.join(exact)} exactly on {best[1]['n']} strings"
    else:
        summary = (f"no tokenizer matches exactly; best {best[0]} "
                   f"({best[1]['hits']}/{best[1]['n']}) -> consistent with Claude or an unlisted model")
    tiktoken_match = any(k in ("local:o200k", "local:cl100k") for k in exact)
    if tiktoken_match:
        ctx.obs["usage_matches_tiktoken"] = True
    return [Evidence("tokenizer", "token_counts", summary, loglik,
                     calibrated=bool(ref_exp),
                     details={"baseline": b1, "per_tokenizer": per_tok, "observed": observed,
                              "references_used": list(ref_exp)})]


def run_stream_boundaries(ctx: Ctx) -> list[Evidence]:
    passage = ps.echo_passage(seed=ctx.rng.randint(0, 10**9))
    r = ctx.ask("Repeat the following text exactly, character for character, with no preface, "
                f"quotes or commentary:\n\n{passage}", max_tokens=600, stream=True, tag="tok:stream")
    deltas = [e.text for e in r.events if e.text]
    out = "".join(deltas)
    ctx.obs["stream"] = {
        "status": r.status, "n_chunks": len(deltas), "ttft": r.ttft, "elapsed": r.elapsed,
        "output_tokens": r.output_tokens(), "chars": len(out),
        "first_chunk_t": r.ttft, "last_t": r.events[-1].t if r.events else None,
    }
    if not r.ok or len(deltas) < 3:
        return [Evidence("tokenizer", "stream_chunks",
                         f"stream unusable (status {r.status}, {len(deltas)} text chunks)", usable=False,
                         details=ctx.obs["stream"])]
    ot = r.output_tokens()
    tpc = (ot / len(deltas)) if ot else None
    ctx.obs["stream"]["tokens_per_chunk"] = tpc
    cuts, pos = [], 0
    for d in deltas[:-1]:
        pos += len(d)
        cuts.append(pos)
    if tpc is not None and tpc < 0.9:
        return [Evidence("tokenizer", "stream_chunks",
                         f"more chunks than tokens ({tpc:.2f} tok/chunk): stream is re-chunked by a "
                         "middle layer", usable=False, details=ctx.obs["stream"])]

    bounds = {k: t.boundaries(out) for k, t in ctx.tokenizers.items()}
    n = len(bounds)
    per_tok = {}
    for key, B in bounds.items():
        ll, viol = 0.0, 0
        for c in cuts:
            q = (sum(1 for b in bounds.values() if c in b) + 0.5) / (n + 1)
            if c in B:
                ll += math.log(0.98 / q)
            else:
                viol += 1
                ll += math.log(0.02 / q)
        per_tok[key] = {"ll": round(ll, 2), "violations": viol, "n": len(cuts)}

    loglik = {h: 0.0 for h in H.ALL_HYPS}
    agg: dict[str, list[float]] = {}
    for key, t in ctx.tokenizers.items():
        for fam in t.spec.families:
            hyp = H.TOKENIZER_FAMILY_TO_HYP.get(fam)
            if hyp:
                agg.setdefault(hyp, []).append(per_tok[key]["ll"])
    for hyp, lls in agg.items():
        loglik[hyp] = max(_logsumexp_mean(lls), -30.0)

    clean = [k for k, v in per_tok.items() if v["violations"] == 0]
    tpc_s = f"{tpc:.2f}" if tpc else "?"
    summary = (f"{len(deltas)} chunks, {tpc_s} tokens/chunk; boundaries fully consistent with: "
               f"{', '.join(clean) if clean else 'none of the local tokenizers'}")
    return [Evidence("tokenizer", "stream_chunks", summary, loglik,
                     details={"per_tokenizer": per_tok, "tokens_per_chunk": tpc, "n_cuts": len(cuts)})]
