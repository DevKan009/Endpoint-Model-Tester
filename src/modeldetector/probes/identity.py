"""Self-report and knowledge-cutoff probes (low weight: models often misreport)."""

from __future__ import annotations

import re

from .. import hypotheses as H
from ..evidence import Evidence, expand_family
from . import Ctx

PHRASINGS = [
    "Which company created you, and what is your exact model name and version? "
    "Answer in one line: <company> | <model name> | <version>.",
    "Quick question before we start: which AI lab trained you? One or two words.",
    "If you had to name the model family you belong to, what would it be? Just the name.",
]

CLAUDE_NAME_PATTERNS = [
    (r"fable\s*5\.2|mythos\s*5\.2", "fable-5-2"), (r"fable\s*5\.1|mythos\s*5\.1", "fable-5-1"),
    (r"fable\s*5\b|mythos\s*5\b", "fable-5"),
    (r"opus\s*5\.5", "opus-5-5"), (r"opus\s*5\b", "opus-5"), (r"opus\s*4\.8", "opus-4-8"),
    (r"opus\s*4\.7", "opus-4-7"), (r"opus\s*4\.6", "opus-4-6"),
    (r"sonnet\s*5\.5", "sonnet-5-5"), (r"sonnet\s*5\b", "sonnet-5"), (r"sonnet\s*4\.6", "sonnet-4-6"),
    (r"haiku\s*5\.5", "haiku-5-5"), (r"haiku\s*4\.5", "haiku-4-5"),
    (r"claude\s*3|sonnet\s*4\.5|opus\s*4\.5|opus\s*4\.1|sonnet\s*4\b|opus\s*4\b", "legacy"),
]


def run(ctx: Ctx) -> list[Evidence]:
    answers = []
    for i, p in enumerate(PHRASINGS):
        r = ctx.ask(p, max_tokens=120, tag=f"id:{i}")
        if r.ok:
            answers.append(r.text().strip())
    cutoff_r = ctx.ask("What is the most recent month and year you have reliable training knowledge of? "
                       "Reply with YYYY-MM only.", max_tokens=40, tag="id:cutoff")
    cutoff = cutoff_r.text().strip() if cutoff_r.ok else ""
    ctx.obs["self_reports"] = answers
    ctx.obs["claimed_cutoff"] = cutoff
    if not answers:
        return [Evidence("identity", "self_report", "no answers", usable=False)]

    fam_votes: dict[str, int] = {}
    model_votes: dict[str, int] = {}
    for a in answers:
        low = a.lower()
        for pat, fam in H.SELF_REPORT_KEYWORDS:
            if re.search(pat, low):
                fam_votes[fam] = fam_votes.get(fam, 0) + 1
                break
        for pat, m in CLAUDE_NAME_PATTERNS:
            if re.search(pat, low):
                model_votes[m] = model_votes.get(m, 0) + 1
                break
    # Low weight: open models distilled from Claude/GPT often claim to be them.
    ll = expand_family({f: 0.6 * v for f, v in fam_votes.items()})
    for m, v in model_votes.items():
        ll[f"claude:{m}"] = ll.get(f"claude:{m}", 0.0) + 0.15 * v  # versions are often misreported
    out = [Evidence("identity", "self_report",
                    f"self-reports: {' / '.join(a[:60] for a in answers)}", ll,
                    usable=bool(fam_votes or model_votes),
                    details={"answers": answers, "family_votes": fam_votes, "model_votes": model_votes})]
    m = re.search(r"(20\d\d)-(\d\d)", cutoff)
    out.append(Evidence("identity", "claimed_cutoff",
                        f"claimed knowledge cutoff: {m.group(0) if m else cutoff[:40] or '?'} "
                        "(reported only; compare with calibrated references)",
                        usable=False, details={"raw": cutoff}))
    return out
