"""Local tokenizers for open / known model families.

Used for *exclusion*: if the endpoint's token counts match a local tokenizer
exactly on many varied strings, the backend almost certainly uses that
tokenizer. Claude's tokenizer is not public, so Claude can only be identified
by matching none of these (plus reference fingerprints from calibration).
"""

from __future__ import annotations

import base64
import os
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore", module="huggingface_hub")


@dataclass(frozen=True)
class TokenizerSpec:
    key: str            # unique id
    families: tuple[str, ...]  # family hypotheses this tokenizer supports
    kind: str           # "hf" | "tiktoken" | "kimi"
    source: str         # HF repo or tiktoken encoding name
    note: str = ""


# One entry per *distinct* vocabulary. Families that share a tokenizer are
# grouped. Order does not matter.
TOKENIZERS: list[TokenizerSpec] = [
    TokenizerSpec("o200k", ("gpt-4o", "gpt-4.1", "gpt-5", "o-series", "gpt-oss"), "tiktoken", "o200k_base"),
    TokenizerSpec("cl100k", ("gpt-4", "gpt-3.5", "phi"), "tiktoken", "cl100k_base",
                  note="phi-4 uses cl100k; relays often *estimate* usage with cl100k/o200k"),
    TokenizerSpec("qwen3", ("qwen",), "hf", "Qwen/Qwen3-8B", note="identical to Qwen2.5 vocab"),
    TokenizerSpec("qwen3.5", ("qwen",), "hf", "Qwen/Qwen3.5-35B-A3B"),
    TokenizerSpec("deepseek-v3", ("deepseek",), "hf", "deepseek-ai/DeepSeek-V3",
                  note="same vocab as V3.1/V3.2/R1"),
    TokenizerSpec("llama3", ("llama",), "hf", "unsloth/Llama-3.1-8B-Instruct"),
    TokenizerSpec("llama4", ("llama",), "hf", "unsloth/Llama-4-Scout-17B-16E-Instruct"),
    TokenizerSpec("mistral-v3", ("mistral",), "hf", "unsloth/mistral-7b-instruct-v0.3"),
    TokenizerSpec("mistral-tekken", ("mistral",), "hf", "unsloth/Mistral-Small-3.2-24B-Instruct-2506"),
    TokenizerSpec("gemma3", ("gemma", "gemini"), "hf", "unsloth/gemma-3-27b-it",
                  note="Gemini is believed to share Gemma's SentencePiece vocab; unverified"),
    TokenizerSpec("glm4.5", ("glm",), "hf", "zai-org/GLM-4.6"),
    TokenizerSpec("minimax-m2", ("minimax",), "hf", "MiniMaxAI/MiniMax-M2"),
    TokenizerSpec("grok2", ("grok",), "hf", "alvarobartt/grok-2-tokenizer"),
    TokenizerSpec("kimi-k2", ("kimi",), "kimi", "moonshotai/Kimi-K2-Instruct"),
]

_KIMI_PAT = "|".join([
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])


class LocalTokenizer:
    """Uniform wrapper: encode(text) -> list[int], pieces(text) -> list[str]."""

    def __init__(self, spec: TokenizerSpec):
        self.spec = spec
        self._encode: Callable[[str], list[int]]
        self._decode_one: Callable[[int], bytes]
        if spec.kind == "tiktoken":
            import tiktoken
            enc = tiktoken.get_encoding(spec.source)
            self._encode = lambda t: enc.encode(t, disallowed_special=())
            self._decode_one = lambda i: enc.decode_single_token_bytes(i)
        elif spec.kind == "kimi":
            import tiktoken
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(spec.source, "tiktoken.model")
            ranks: dict[bytes, int] = {}
            with open(path, "rb") as f:
                for line in f:
                    if line.strip():
                        tok, rank = line.split()
                        ranks[base64.b64decode(tok)] = int(rank)
            enc = tiktoken.Encoding(name="kimi", pat_str=_KIMI_PAT,
                                    mergeable_ranks=ranks, special_tokens={})
            self._encode = lambda t: enc.encode(t, disallowed_special=())
            self._decode_one = lambda i: enc.decode_single_token_bytes(i)
        else:
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(hf_hub_download(spec.source, "tokenizer.json"))
            # Raw counts without BOS/EOS so differentials are clean.
            self._encode = lambda t: tok.encode(t, add_special_tokens=False).ids
            self._decode_one = lambda i: tok.decode([i], skip_special_tokens=False).encode("utf-8")
            self._hf = tok

    def count(self, text: str) -> int:
        return len(self._encode(text))

    def encode(self, text: str) -> list[int]:
        return self._encode(text)

    def boundaries(self, text: str) -> set[int]:
        """Character offsets where token boundaries fall (best effort).

        Uses byte-level decoding so multi-byte chars split across tokens are
        handled; boundaries inside a multi-byte char are dropped.
        """
        ids = self._encode(text)
        out: set[int] = set()
        if hasattr(self, "_hf"):
            enc = self._hf.encode(text, add_special_tokens=False)
            for (_s, e) in enc.offsets:
                out.add(e)
            return out
        buf = b""
        for i in ids:
            buf += self._decode_one(i)
            try:
                out.add(len(buf.decode("utf-8")))
            except UnicodeDecodeError:
                continue
        return out


@lru_cache(maxsize=None)
def get(key: str) -> LocalTokenizer:
    spec = next(s for s in TOKENIZERS if s.key == key)
    return LocalTokenizer(spec)


_ALL_CACHE: dict[str, LocalTokenizer] | None = None


def load_all(verbose: bool = False, cache: bool = False) -> dict[str, LocalTokenizer]:
    """cache=True keeps the loaded set in memory (long-running server: load once at startup)."""
    global _ALL_CACHE
    if cache and _ALL_CACHE is not None:
        return _ALL_CACHE
    out: dict[str, LocalTokenizer] = {}
    for s in TOKENIZERS:
        try:
            out[s.key] = get(s.key)
        except Exception as e:  # network / missing file: skip, never fake
            if verbose:
                print(f"[tokenizers] could not load {s.key}: {type(e).__name__}: {e}")
    if cache:
        _ALL_CACHE = out
    return out
