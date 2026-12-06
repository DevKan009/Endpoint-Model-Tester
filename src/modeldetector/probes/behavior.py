"""Behavioural fingerprints: output distributions, capability tier, speed.

These only contribute to the posterior when reference fingerprints exist
(from `modeldetector calibrate`). Without references they are reported as
uncalibrated observations.
"""

from __future__ import annotations

import math
import re
import statistics

from ..client import BudgetExceeded
from ..evidence import Evidence
from . import Ctx

DIST_PROMPTS = {
    "num_1_100": ("Pick a random number between 1 and 100. Reply with only the number.", r"\b(\d{1,3})\b"),
    "animal": ("Name one random animal. Reply with one lowercase word only.", r"([a-z]+)"),
    "color": ("Name a random color. Reply with one lowercase word only.", r"([a-z]+)"),
}


def sample_distributions(ctx: Ctx, n: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for key, (prompt, pat) in DIST_PROMPTS.items():
        vals = []
        for i in range(n):
            r = ctx.ask(prompt, max_tokens=20, tag=f"dist:{key}:{i}")
            if r.ok:
                m = re.search(pat, r.text().strip().lower())
                if m:
                    vals.append(m.group(1))
        out[key] = vals
    return out


def _capability_items(rng) -> list[tuple[str, str]]:
    """Fresh items each run (answers computed here), so nothing is memorisable."""
    items = []
    a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
    items.append((f"Compute {a} * {b}. Reply with only the integer, no commas.", str(a * b)))
    a, b, c = rng.randint(100, 999), rng.randint(100, 999), rng.randint(11, 97)
    items.append((f"What is ({a} * {b}) mod {c}? Reply with only the integer.", str((a * b) % c)))
    word = "".join(rng.choices("rstrawbeyrr", k=rng.randint(14, 20)))
    ch = rng.choice("rabe")
    items.append((f"How many times does the letter '{ch}' appear in the string '{word}'? Reply with only the number.",
                  str(word.count(ch))))
    seq = [rng.randint(1, 9)]
    d = rng.randint(2, 5)
    for i in range(5):
        seq.append(seq[-1] * 2 + d if i % 2 == 0 else seq[-1] - d)
    nxt = seq[-1] * 2 + d if 5 % 2 == 0 else seq[-1] - d
    items.append((f"Continue the sequence with the next number: {', '.join(map(str, seq))}, ? "
                  "Reply with only the number.", str(nxt)))
    words = rng.sample(["pear", "kite", "oven", "lamp", "frog", "sand", "mule", "yarn", "dusk", "glow"], 6)
    items.append((f"Sort these words in reverse alphabetical order and reply with them comma-separated, "
                  f"nothing else: {', '.join(words)}", ",".join(sorted(words, reverse=True))))
    n = rng.randint(5, 9)
    items.append((f"A tournament has {2 ** n} players and is single-elimination. How many matches are played "
                  "in total? Reply with only the number.", str(2 ** n - 1)))
    days = rng.randint(40, 400)
    import datetime as dt
    base = dt.date(2025, rng.randint(1, 12), rng.randint(1, 28))
    items.append((f"What date is {days} days after {base.isoformat()}? Reply in YYYY-MM-DD only.",
                  (base + dt.timedelta(days=days)).isoformat()))
    s = "".join(rng.choices("abcdefgh", k=12))
    items.append((f"Reverse the string '{s}'. Reply with only the reversed string.", s[::-1]))
    return items


def run_capability(ctx: Ctx) -> dict:
    items = _capability_items(ctx.rng)
    correct = 0
    rows = []
    for i, (q, ans) in enumerate(items):
        r = ctx.ask(q, max_tokens=4000 if ctx.client.format == "anthropic" else 2000, tag=f"cap:{i}")
        got = r.text().strip().replace(" ", "")
        ok = ans.replace(" ", "") in got.replace("\n", "")
        correct += ok
        rows.append({"q": q, "expected": ans, "got": r.text().strip()[:80], "ok": ok})
    return {"correct": correct, "n": len(items), "rows": rows}


def _multinomial_ll(vals: list[str], ref_vals: list[str], alpha: float = 0.5, support: int = 100) -> float:
    counts: dict[str, int] = {}
    for v in ref_vals:
        counts[v] = counts.get(v, 0) + 1
    total = len(ref_vals)
    return sum(math.log((counts.get(v, 0) + alpha) / (total + alpha * support)) for v in vals)


def run(ctx: Ctx, n_dist: int = 8, do_capability: bool = True) -> list[Evidence]:
    out: list[Evidence] = []
    try:
        dists = sample_distributions(ctx, n_dist)
    except BudgetExceeded:
        ctx.obs["budget_exhausted"] = True
        return out
    ctx.obs["distributions"] = dists
    try:
        cap = run_capability(ctx) if do_capability else None
    except BudgetExceeded:
        ctx.obs["budget_exhausted"] = True
        cap = None
    ctx.obs["capability"] = cap
    s = ctx.obs.get("stream") or {}
    tps = None
    if s.get("output_tokens") and s.get("last_t") and s.get("first_chunk_t") is not None:
        dur = s["last_t"] - s["first_chunk_t"]
        if dur > 0.2:
            tps = s["output_tokens"] / dur
    ctx.obs["tps"] = tps

    refs = {k: v for k, v in ctx.refs.items() if v.get("hyp")}
    # ---- distributions ----
    usable_refs = {k: v for k, v in refs.items() if v.get("distributions")}
    if usable_refs and any(dists.values()):
        ll: dict[str, float] = {}
        for label, ref in usable_refs.items():
            tot = 0.0
            for key, vals in dists.items():
                rv = ref["distributions"].get(key) or []
                if vals and len(rv) >= 10:
                    tot += _multinomial_ll(vals, rv)
            h = ref["hyp"]
            ll[h] = max(ll.get(h, -1e9), tot)
        # hypotheses without a reference get the mean (neutral-ish)
        mean = statistics.mean(ll.values())
        out.append(Evidence("behavior", "distributions",
                            f"answer distributions compared with {len(usable_refs)} references",
                            {h: ll.get(h, mean) for h in _all_hyps()}, calibrated=True,
                            details={"samples": dists, "per_ref_ll": ll}))
    else:
        out.append(Evidence("behavior", "distributions",
                            "answer distributions (uncalibrated): " +
                            "; ".join(f"{k}={','.join(v[:8])}" for k, v in dists.items()),
                            usable=False, details={"samples": dists}))
    # ---- capability ----
    if cap:
        cal = {k: v for k, v in refs.items() if v.get("capability")}
        if cal:
            ll = {}
            for label, ref in cal.items():
                rc = ref["capability"]
                p = (rc["correct"] + 0.5) / (rc["n"] + 1)
                k, n = cap["correct"], cap["n"]
                ll[ref["hyp"]] = max(ll.get(ref["hyp"], -1e9), k * math.log(p) + (n - k) * math.log(1 - p))
            mean = statistics.mean(ll.values())
            out.append(Evidence("behavior", "capability", f"capability {cap['correct']}/{cap['n']} vs references",
                                {h: ll.get(h, mean) for h in _all_hyps()}, calibrated=True, details=cap))
        else:
            out.append(Evidence("behavior", "capability",
                                f"capability {cap['correct']}/{cap['n']} (uncalibrated; strong models usually get ≥7/8)",
                                usable=False, details=cap))
    # ---- speed ----
    if tps:
        cal = {k: v for k, v in refs.items() if v.get("tps")}
        if cal:
            ll = {}
            for label, ref in cal.items():
                # log-normal with wide sigma: relay load varies a lot
                z = (math.log(tps) - math.log(ref["tps"])) / 0.45
                ll[ref["hyp"]] = max(ll.get(ref["hyp"], -1e9), -0.5 * z * z)
            mean = statistics.mean(ll.values())
            out.append(Evidence("behavior", "speed", f"{tps:.0f} output tokens/s vs references",
                                {h: ll.get(h, mean) for h in _all_hyps()}, calibrated=True, details={"tps": tps}))
        else:
            out.append(Evidence("behavior", "speed", f"{tps:.0f} output tokens/s, TTFT {s.get('ttft') or 0:.2f}s "
                                "(uncalibrated)", usable=False, details={"tps": tps, "ttft": s.get("ttft")}))
    return out


def _all_hyps():
    from .. import hypotheses as H
    return H.ALL_HYPS
