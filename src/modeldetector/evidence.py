"""Evidence objects and Bayesian combination."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from . import hypotheses as H


@dataclass
class Evidence:
    probe: str                       # probe/module name
    signal: str                      # short signal id
    summary: str                     # human-readable one-liner
    loglik: dict[str, float] = field(default_factory=dict)  # hyp -> log-likelihood (nats)
    usable: bool = True
    calibrated: bool = False         # True if derived from reference fingerprints
    details: dict[str, Any] = field(default_factory=dict)

    def strength(self) -> float:
        """Spread of the log-likelihoods: how much this signal discriminates."""
        if not self.loglik:
            return 0.0
        v = list(self.loglik.values())
        return max(v) - min(v)


def expand_family(ll_by_family: dict[str, float], default: float = 0.0) -> dict[str, float]:
    """Turn a family-level loglik dict into a hypothesis-level dict."""
    out = {}
    for h in H.ALL_HYPS:
        out[h] = ll_by_family.get(H.family_of(h), default)
    return out


def combine(evidence: list[Evidence], cap_per_signal: float = 12.0) -> dict[str, float]:
    """Posterior over hypotheses.

    Each signal's log-likelihoods are centred and clipped to `cap_per_signal`
    nats of spread so that one runaway signal (e.g. a relay faking usage)
    cannot dominate everything else.
    """
    logp = {h: math.log(p) for h, p in H.prior().items()}
    for ev in evidence:
        if not ev.usable or not ev.loglik:
            continue
        vals = {h: ev.loglik.get(h, 0.0) for h in H.ALL_HYPS}
        top = max(vals.values())
        for h, v in vals.items():
            logp[h] += max(v - top, -cap_per_signal)
    m = max(logp.values())
    z = sum(math.exp(v - m) for v in logp.values())
    return {h: math.exp(v - m) / z for h, v in logp.items()}


def family_posterior(post: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for h, p in post.items():
        f = H.family_of(h)
        out[f] = out.get(f, 0.0) + p
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def claude_model_posterior(post: dict[str, float]) -> dict[str, float]:
    sub = {h.split(":", 1)[1]: p for h, p in post.items() if h.startswith("claude:")}
    z = sum(sub.values()) or 1.0
    return dict(sorted(((k, v / z) for k, v in sub.items()), key=lambda kv: -kv[1]))


def logp(p: float) -> float:
    return math.log(min(max(p, 1e-6), 1 - 1e-6))
