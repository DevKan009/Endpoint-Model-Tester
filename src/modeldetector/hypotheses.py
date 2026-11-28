"""Hypothesis space and Claude per-model API rules.

Hypotheses are hierarchical: a family level (claude, gpt, qwen, ...) and, for
Claude, a model level. Priors are uniform over *families*, then uniform over
models inside the Claude family, so adding Claude variants does not inflate
P(claude).

CLAUDE_RULES encodes how Anthropic's first-party API validates certain
requests per model. Source: the claude-api skill's model tables (cached
2026-11-03). They are expected behaviours, not observations: verify them by
running `modeldetector calibrate` against a trusted Anthropic key.
"""

from __future__ import annotations

NON_CLAUDE_FAMILIES = [
    "gpt", "qwen", "deepseek", "llama", "mistral", "google", "glm", "kimi",
    "minimax", "grok", "phi", "other",
]

# Claude models we try to distinguish. "claude:legacy" covers pre-4.6 models
# (Sonnet 4.5, Opus 4.5, 3.x ...) that we do not split further.
CLAUDE_MODELS = [
    "fable-5-2", "fable-5-1", "fable-5",
    "opus-5-5", "opus-5", "opus-4-8", "opus-4-7", "opus-4-6",
    "sonnet-5-5", "sonnet-5", "sonnet-4-6",
    "haiku-5-5", "haiku-4-5",
    "legacy",
]

CLAUDE_HYPS = [f"claude:{m}" for m in CLAUDE_MODELS]
ALL_HYPS = CLAUDE_HYPS + NON_CLAUDE_FAMILIES

# Map local tokenizer family labels -> hypothesis keys
TOKENIZER_FAMILY_TO_HYP = {
    "gpt-4o": "gpt", "gpt-4.1": "gpt", "gpt-5": "gpt", "o-series": "gpt", "gpt-oss": "gpt",
    "gpt-4": "gpt", "gpt-3.5": "gpt", "phi": "phi", "qwen": "qwen", "deepseek": "deepseek",
    "llama": "llama", "mistral": "mistral", "gemma": "google", "gemini": "google",
    "glm": "glm", "minimax": "minimax", "grok": "grok", "kimi": "kimi",
}

# Tokenizer generations inside Claude (for calibrated reference matching).
CLAUDE_TOKENIZER_GEN = {
    # Opus 4.7 introduced a new tokenizer, shared by later models
    "new": ["fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5", "opus-4-8", "opus-4-7",
            "sonnet-5-5", "sonnet-5", "haiku-5-5"],
    "old": ["opus-4-6", "sonnet-4-6", "haiku-4-5", "legacy"],
}


def family_of(h: str) -> str:
    return "claude" if h.startswith("claude:") else h


def prior() -> dict[str, float]:
    fams = ["claude"] + NON_CLAUDE_FAMILIES
    p_fam = 1.0 / len(fams)
    out = {h: p_fam for h in NON_CLAUDE_FAMILIES}
    for h in CLAUDE_HYPS:
        out[h] = p_fam / len(CLAUDE_HYPS)
    return out


# ---------------------------------------------------------------------------
# Claude API validation rules.  Each probe -> set of models predicted to
# REJECT the request with 400 invalid_request_error. Everything else in
# CLAUDE_MODELS is predicted to accept it.
# ---------------------------------------------------------------------------
_NEW_STRICT = {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5", "opus-4-8", "opus-4-7",
               "sonnet-5"}

CLAUDE_RULES: dict[str, dict] = {
    "thinking_disabled": {
        "desc": 'thinking={"type":"disabled"} (default effort)',
        "reject": {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "sonnet-5-5"},
    },
    "thinking_between_tools": {
        "desc": 'thinking={"type":"between_tools"} (only Sonnet 5.5 accepts)',
        "reject": set(CLAUDE_MODELS) - {"sonnet-5-5"},
    },
    "tool_choice_any": {
        "desc": 'tool_choice={"type":"any"} with one tool',
        "reject": {"fable-5-2", "fable-5-1", "opus-5-5", "sonnet-5-5"},
        # Exact Anthropic error text for this rejection
        "reject_text": 'not supported for this model',
        # Other models may also 400 because thinking is on by default and
        # forced tool use is incompatible with thinking; only count the
        # rejection when the message matches reject_text.
        "message_required": True,
    },
    "budget_tokens": {
        "desc": 'thinking={"type":"enabled","budget_tokens":1024}',
        "reject": _NEW_STRICT | {"sonnet-5-5", "haiku-5-5"},
        "accept_effect": "thinking_block",
    },
    "effort_xhigh": {
        "desc": 'output_config={"effort":"xhigh"}',
        "reject": {"opus-4-6", "sonnet-4-6", "haiku-4-5", "legacy"},
    },
    "effort_low": {
        "desc": 'output_config={"effort":"low"}',
        "reject": {"haiku-4-5"},
        "uncertain": {"legacy"},   # Opus 4.5 accepts, Sonnet 4.5 rejects
    },
    "prefill": {
        "desc": "assistant prefill as last message",
        "reject": set(CLAUDE_MODELS) - {"haiku-4-5", "legacy"},
        "accept_effect": "prefill_continued",
    },
    "temperature": {
        "desc": "temperature=0.5",
        "reject": _NEW_STRICT | {"sonnet-5-5", "haiku-5-5"},
    },
    "mid_system_message": {
        "desc": 'mid-conversation {"role":"system"} message',
        "reject": {"sonnet-5", "opus-4-7", "opus-4-6", "sonnet-4-6", "haiku-4-5", "legacy"},
    },
    "speed_fast": {
        "desc": 'speed="fast" without beta header',
        "reject": set(CLAUDE_MODELS) - {"opus-5-5", "fable-5-2"},
    },
}

# Advisor tool (beta advisor-tool-2026-03-01): executor -> valid advisor models.
# An invalid pairing is a 400 *before* any generation, so these probes are cheap
# and split the tiers very well. Mythos ids are treated as their Fable twins.
_ADV_ALL_4_6 = {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5", "opus-4-8", "opus-4-7",
                "opus-4-6", "sonnet-5-5", "sonnet-5", "haiku-5-5"}
VALID_ADVISORS = {
    "haiku-4-5": _ADV_ALL_4_6 | {"sonnet-4-6"},
    "sonnet-4-6": _ADV_ALL_4_6 | {"sonnet-4-6"},
    "sonnet-5": _ADV_ALL_4_6 - {"opus-4-6"},
    "haiku-5-5": _ADV_ALL_4_6 - {"opus-4-6"},
    "opus-4-6": _ADV_ALL_4_6,
    "opus-4-7": {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5", "opus-4-8", "opus-4-7", "sonnet-5-5"},
    "opus-4-8": {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5", "opus-4-8", "opus-4-7", "sonnet-5-5"},
    "opus-5-5": {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5"},
    "opus-5": {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5"},
    "fable-5": {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5"},
    "fable-5-1": {"fable-5-2", "fable-5-1"},
    "fable-5-2": {"fable-5-2"},
    "sonnet-5-5": {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5", "sonnet-5-5"},
}
ADVISOR_PROBES = {  # rule key -> advisor model id
    "advisor_opus_5": "opus-5",
    "advisor_fable_5_1": "fable-5-1",
    "advisor_sonnet_5": "sonnet-5",
    "advisor_opus_4_7": "opus-4-7",
    "advisor_opus_4_6": "opus-4-6",
    "advisor_sonnet_4_6": "sonnet-4-6",
}
for _k, _adv in ADVISOR_PROBES.items():
    CLAUDE_RULES[_k] = {
        "desc": f"advisor tool with advisor=claude-{_adv}",
        "reject": {m for m in CLAUDE_MODELS if m != "legacy" and _adv not in VALID_ADVISORS.get(m, set())},
        "uncertain": {"legacy"},
        "advisor": f"claude-{_adv}",
    }

# Models that think by default when `thinking` is omitted (adaptive on by default)
THINKS_BY_DEFAULT = {"fable-5-2", "fable-5-1", "fable-5", "opus-5-5", "opus-5", "sonnet-5-5", "sonnet-5",
                     "haiku-5-5"}

# max output tokens per model (used to interpret max_tokens-overflow errors)
CLAUDE_MAX_OUTPUT = {
    "fable-5-2": 128000, "fable-5-1": 128000, "fable-5": 128000,
    "opus-5-5": 128000, "opus-5": 128000, "opus-4-8": 128000, "opus-4-7": 128000,
    "opus-4-6": 128000, "sonnet-5-5": 128000, "sonnet-5": 128000, "sonnet-4-6": 128000,
    "haiku-5-5": 128000, "haiku-4-5": 64000, "legacy": None,
}

# Model-ID patterns -> hypothesis (for IDs leaked in errors / response fields)
MODEL_ID_PATTERNS = [
    (r"claude-fable-5-2", "claude:fable-5-2"), (r"claude-mythos-5-2", "claude:fable-5-2"),
    (r"claude-fable-5-1", "claude:fable-5-1"), (r"claude-mythos-5-1", "claude:fable-5-1"),
    (r"claude-fable-5(?![-.]\d)", "claude:fable-5"),
    (r"claude-opus-5-5", "claude:opus-5-5"), (r"claude-opus-5(?![-.]\d)", "claude:opus-5"),
    (r"claude-opus-4-8", "claude:opus-4-8"), (r"claude-opus-4-7", "claude:opus-4-7"),
    (r"claude-opus-4-6", "claude:opus-4-6"),
    (r"claude-sonnet-5-5", "claude:sonnet-5-5"), (r"claude-sonnet-5(?![-.]\d)", "claude:sonnet-5"),
    (r"claude-sonnet-4-6", "claude:sonnet-4-6"),
    (r"claude-haiku-5-5", "claude:haiku-5-5"), (r"claude-haiku-4-5", "claude:haiku-4-5"),
    (r"claude-(?:3|opus-4-[015]|sonnet-4-[05]|opus-4(?![-.]\d)|sonnet-4(?![-.]\d))", "claude:legacy"),
    (r"\bgpt-|\bo[134]-|chatgpt", "gpt"), (r"qwen", "qwen"), (r"deepseek", "deepseek"),
    (r"llama", "llama"), (r"mistral|mixtral|codestral|magistral|devstral", "mistral"),
    (r"gemini|gemma", "google"), (r"\bglm-|zhipu|chatglm", "glm"), (r"kimi|moonshot", "kimi"),
    (r"minimax|abab", "minimax"), (r"grok", "grok"), (r"\bphi-", "phi"),
]

SELF_REPORT_KEYWORDS = [
    (r"\bclaude\b|anthropic", "claude"), (r"openai|chatgpt|\bgpt", "gpt"),
    (r"qwen|tongyi|alibaba", "qwen"), (r"deepseek", "deepseek"), (r"llama|\bmeta\b", "llama"),
    (r"mistral", "mistral"), (r"gemini|gemma|google", "google"),
    (r"\bglm\b|zhipu|chatglm|z\.ai", "glm"), (r"kimi|moonshot", "kimi"),
    (r"minimax", "minimax"), (r"grok|xai\b|x\.ai", "grok"), (r"\bphi\b|microsoft", "phi"),
]
