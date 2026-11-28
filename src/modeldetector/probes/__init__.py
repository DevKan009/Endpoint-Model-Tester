from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from ..client import Client, Response


@dataclass
class Ctx:
    client: Client
    seed: int
    rng: random.Random
    tokenizers: dict            # key -> LocalTokenizer
    refs: dict                  # reference fingerprints (label -> data)
    notes: list[str] = field(default_factory=list)
    obs: dict[str, Any] = field(default_factory=dict)   # raw observations shared across probes

    def ask(self, prompt: str, **kw) -> Response:
        return self.client.ask(prompt, **kw)

    def chat(self, messages: list[dict], **kw) -> Response:
        return self.client.chat(messages, **kw)

    def nonce(self, n: int = 6) -> str:
        return "".join(self.rng.choices("ABCDEFGHJKMNPQRSTUVWXYZ23456789", k=n))
