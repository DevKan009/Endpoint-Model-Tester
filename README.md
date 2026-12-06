# modeldetector

A personal black-box tool that answers three questions about an LLM API endpoint:

1. **Which family is really behind it?** Claude, or a substitute: GPT, Qwen, DeepSeek, Llama, Mistral, Gemini/Gemma, GLM, Kimi, MiniMax, Grok, Phi, or an unknown model.
2. **If it's Claude, which model?** Fable 5.2/5.1/5, Opus 5.5/5/4.8/4.7/4.6, Sonnet 5.5/5/4.6, Haiku 5.5/4.5, or an older model.
3. **(Optional) Is a subscription-to-API or harness layer in between?** For example, Claude Code or claude.ai repackaged as an API.

No single signal decides the answer. Each probe produces log-likelihoods for every hypothesis, and these are combined into a posterior. Each signal's influence is capped, so one faked signal can't take over.

## Quick start

```bash
uv sync
uv run modeldetector tokenizers          # one-time: download 14 open tokenizers
cp .env.example .env                     # fill TARGET_BASE_URL / TARGET_API_KEY / TARGET_MODEL
uv run modeldetector detect              # full run (~90 small requests)
uv run modeldetector detect --quick      # ~45 requests
uv run modeldetector detect --sublayer-only
uv run modeldetector detect --no-sublayer
```

Each run writes `runs/<timestamp>/report.json` and `raw.jsonl`. `raw.jsonl` holds every request and response, with API keys redacted.

## Web UI

```bash
uv run modeldetector ui                 # http://127.0.0.1:8765
uv run modeldetector ui --host 0.0.0.0 --port 8080   # public: put HTTPS in front (visitors paste API keys)
uv run modeldetector ui --allow-local   # dev only: lets targets on 127.0.0.1/private ranges through
```

Plain stdlib server, no extra dependencies. Visitors paste a base URL, key and model; the run streams live and ends in a readable report with a walkthrough.

- The key is held in memory for one run and scrubbed from logs, `raw.jsonl` and `report.json`. It never falls back to `TARGET_API_KEY`.
- Each run has an unguessable id and its own folder under `runs/web/`. There is no global run list; a browser remembers only its own ids. Reports are kept in memory for 24 hours.
- The target URL is resolved and refused when non-public (rechecked on every redirect). A DNS-rebinding race between check and connect is not closed.
- Limits: 3 concurrent runs, 6 runs per IP per hour, server-side request budgets.

## Signals

| Probe | What it measures | Separates |
|---|---|---|
| `tokenizer/token_counts` | `usage(P+s+Q) − usage(P+Q)` on randomly sampled tricky strings (CJK, emoji, whitespace runs, code, special tokens), compared against 14 local tokenizers and calibrated reference counts | Families (strong). Claude by elimination, or directly with references |
| `tokenizer/stream_chunks` | Whether streamed chunk boundaries line up with each tokenizer's token boundaries | Families (strong for per-token streaming servers such as vLLM and OpenAI) |
| `validation/*` | How the endpoint validates Anthropic-specific requests: thinking modes, `tool_choice`, `budget_tokens`, effort levels, prefill, temperature, mid-conversation system messages, fast mode, **advisor-tool pairing rules**, the `max_tokens` cap message, default thinking | Individual Claude models. All 14 have a unique expected signature |
| `metadata/*` | Response ID formats (`msg_01`, `msg_bdrk_`, `msg_vrtx_`, `chatcmpl-`), identifying headers, model names leaked in errors or in the `model` field | Provider and family hints |
| `identity/*` | Self-report and claimed knowledge cutoff | Low weight, since distilled models often claim to be Claude or GPT |
| `behavior/*` | Answer distributions, a capability check with fresh random questions each run, tokens/sec | Model tier, but **only with references** |
| sub-to-API layer | Input tokens for a bare "hi", hidden cache reads, whether `system`, `max_tokens` and stop sequences are obeyed, whether multi-turn history survives, harness leaks (tools, cwd, Claude Code prompt), count_tokens/batches endpoints, buffered streams, unified rate-limit headers | Separate points-based verdict |

## Calibration (needed for real confidence)

Claude's tokenizer isn't public. The per-model API rules come from a cached table dated 2026-11, and the behavior checks need something to compare against. Calibration records fingerprints from endpoints you trust:

```bash
cp refs_config.example.json refs_config.json   # edit model ids, set keys in .env
uv run modeldetector models --base-url https://openrouter.ai/api/v1 --key-env OPENROUTER_API_KEY
uv run modeldetector calibrate-all             # ~150-260 requests per reference
uv run modeldetector evaluate                  # leave-one-out accuracy table
```

- `trusted_validation: true` is only for Anthropic first-party keys. It replaces the cached rule table with the outcomes you actually observed.
- `evaluate` runs detection against each reference endpoint with that endpoint's own fingerprint held out, and reports family and model accuracy. That is how you measure the tool's error rate instead of trusting its percentages.

## Limits (read these)

- **100% is impossible.** A middle layer can recognize probes and route them to the real model while serving everything else from something cheaper. Probes are randomized per run, but the tool can't defeat a layer built specifically to dodge it. Run it repeatedly, at different times and from different keys.
- **Relay-estimated usage.** Panels such as one-api and new-api sometimes compute `usage` with tiktoken. An exact cl100k or o200k match is therefore damped, and the report flags it when other signals say Claude.
- **Without references:**
  - Telling Claude from "an unknown non-listed model" relies on validation errors that look like Anthropic's and on exclusion of the listed tokenizers.
  - Behavior signals are reported but not scored.
  - The per-model rules are expected behaviors, not observed ones.
- The tests in `tests/mock_server.py` only show that the pipeline works. They are not evidence of accuracy.
- **Inconclusive runs.** If no tokenizer, validation or behaviour signal produced usable evidence (all requests rate-limited, errors, or `usage` that doesn't scale with the input), the report says `INCONCLUSIVE` and prints no percentages. Transient failures (transport errors, 429, 5xx) are retried twice with backoff, honouring `Retry-After`.
- **Paths.** `refs/`, `runs/` and `refs_config.json` are resolved against the current working directory, and `.env` is searched from it upwards: run the tool from one directory consistently.
- **Budget.** `--budget` counts logical requests. Retries of 429/5xx and connection failures aren't counted; read timeouts are never retried (the server may have billed them).
- **Base URL.** `/v1` is appended unless the URL already ends in a version segment (`/v1`, `/v4`, `/v1beta`).
- **Tokenizers.** If fewer than 14 local tokenizers load, the report flags it; families without a loaded tokenizer can't be excluded.
