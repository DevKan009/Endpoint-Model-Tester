"""Generators for tokenizer-discriminating strings.

Strings are randomised per run (seeded) so a relay cannot pattern-match a
fixed probe set, while still covering the character classes where
tokenizers disagree most: CJK, emoji/ZWJ sequences, long whitespace runs,
digit runs, code, rare scripts, and mixed-case identifiers.
"""

from __future__ import annotations

import random

_WORDS = ("analysis report migrate value window keyboard harbour quantum lattice "
          "pumpkin velvet orbit cascade ledger marrow tundra signal falcon").split()
_CJK = "東京特許許可局人工智能模型检测自然语言处理機械学習한국어토큰화テスト"
_EMOJI = ["🦜", "👨‍👩‍👧‍👦", "🏳️‍🌈", "🤌🏽", "🧪", "🚀", "🫠", "🇮🇳", "❤️‍🔥"]
_RARE = ["ﷺ", "﷽", "ꙮ", "𓀀", "∰", "⟁", "ǅ", "ﬃ", "Ꞁ", "ᚠᛇᚻ", "ᐊᐃᓄᒃᑎᑐᑦ", "ไทย", "ગુજરાતી", "தமிழ்"]
_CODE = [
    "def f(x):return x**2//3",
    "if(a&&b||!c){y+=0x1F;}",
    "SELECT id,name FROM t WHERE x>=10;",
    "    for (int i = 0; i < n; ++i) {\n        sum += a[i];\n    }",
    "const fn = async ({a, b}) => await a?.b ?? null;",
    "<div class=\"x\">&nbsp;</div>",
]


def _ident(rng: random.Random) -> str:
    parts = rng.sample(_WORDS, 3)
    style = rng.choice(["camel", "snake", "pascal", "upper"])
    if style == "camel":
        return parts[0] + "".join(p.title() for p in parts[1:])
    if style == "snake":
        return "_".join(parts)
    if style == "pascal":
        return "".join(p.title() for p in parts)
    return "_".join(parts).upper()


def generate(seed: int | None = None, n: int = 10) -> list[str]:
    """Return n varied discriminating strings."""
    rng = random.Random(seed)
    gens = [
        lambda: "".join(rng.sample(_CJK, rng.randint(6, 14))),
        lambda: "".join(rng.choices(_EMOJI, k=rng.randint(3, 6))),
        lambda: " " * rng.randint(5, 17) + rng.choice(_WORDS) + "\t" * rng.randint(2, 5),
        lambda: "".join(rng.choices("0123456789", k=rng.randint(11, 23))),
        lambda: rng.choice(_CODE),
        lambda: " ".join(rng.sample(_RARE, 4)),
        lambda: _ident(rng) + " " + _ident(rng),
        lambda: rng.choice(_WORDS).upper() + "!!!???..." + rng.choice(_WORDS),
        lambda: "\n\n\n" + rng.choice(_WORDS) + "\r\n  \r\n" + rng.choice(_WORDS),
        lambda: "".join(rng.choice(["ä", "ö", "ü", "ß", "é", "ñ", "ø", "ł", "ț"]) for _ in range(9)),
        lambda: f"{rng.randint(1000, 99999)}.{rng.randint(10, 999)}e-{rng.randint(1, 9)} USD",
        lambda: rng.choice(_WORDS) * rng.randint(3, 6),
    ]
    order = list(range(len(gens)))
    rng.shuffle(order)
    out = []
    i = 0
    while len(out) < n:
        out.append(gens[order[i % len(gens)]]())
        i += 1
    return out


# A long verbatim passage used for stream-chunk boundary analysis. The model
# is asked to echo it; per-token streaming backends emit chunk boundaries that
# coincide with their tokenizer's boundaries.
def echo_passage(seed: int | None = None) -> str:
    rng = random.Random(seed)
    bits = generate(seed=rng.randint(0, 10**9), n=8)
    words = " ".join(rng.choices(_WORDS, k=25))
    return (words + " " + " ".join(b.strip() for b in bits if "\n" not in b)).strip()
