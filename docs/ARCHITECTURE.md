# modeldetector: architecture and agent context

Read the TL;DR for the whole picture; the rest is reference. Function and file names are used instead of line numbers because line numbers drift. Anything marked **(unverified)** was not observed on a real endpoint.

## TL;DR

- **What:** a black-box CLI that probes an LLM HTTP endpoint and answers (1) which model family is behind it (Claude, GPT, Qwen, DeepSeek, Llama, Mistral, Google, GLM, Kimi, MiniMax, Grok, Phi, other), (2) if Claude, which model, (3) optionally whether a subscription or harness layer sits in between ("sub-to-API layer").
- **How:** every probe emits `Evidence` (log-likelihoods per hypothesis). `evidence.combine` adds them to a uniform-over-families prior, clipping each signal to 12 nats. Output is a posterior, plus a separate points-based sub-layer verdict.
- **Entry:** `modeldetector detect` (`cli.main` -> `runner.detect`). Writes `runs/<timestamp>/report.json` and `raw.jsonl`.
- **Claude's tokenizer is not public.** Claude is found mainly by elimination (matches no listed tokenizer) plus Anthropic-style validation errors. Calibration against trusted endpoints (`calibrate`, `refs/*.json`) is what makes percentages meaningful. Without it the report says so.
- **Verdict gating:** `verdict` is `ok`, `inconclusive` (no usable tokenizer, validation or behaviour evidence) or `n/a` (sublayer-only). Inconclusive runs print no percentages.
- **Branch `fix/robustness`** hardened the tool: retry policy, crash isolation, fake-usage guard, inconclusive verdict, empty-output handling in sub-layer checks, partial evidence on budget exhaustion, CLI fixes. See the changelog.
- **Do not break:** never retry 4xx except 429; `usage_scales` looks at pool strings only; top-family flags fire only when verdict is `ok`; `--budget` counts logical requests.
- **Verify:** `uv run python tests/baseline.py` (4 mock modes, must stay identical) and `tests/fault_stub.py` modes (see "How to verify").
- **Not committed.** Work is on branch `fix/robustness`, uncommitted.

## 1. Purpose and the three questions

| Question | Where answered | Output field |
|---|---|---|
| Which family? | `evidence.family_posterior` | `family_posterior` |
| Which Claude model? | `evidence.claude_model_posterior` (P given Claude) | `claude_model_posterior` |
| Is a layer in between? | `probes/sublayer.run` | `sublayer` (`score`, `verdict`, `checks`) |

No single signal decides. 100% is impossible: a middle layer built to recognise probes can defeat them. Run repeatedly, at different times and keys.

## 2. File map

| Path | Role / key symbols |
|---|---|
| `src/modeldetector/cli.py` | argparse CLI. `main`, `_target_from_env(a, need_model)`, `evaluate`. Loads `.env` from the CWD upwards (`find_dotenv(usecwd=True)`). |
| `src/modeldetector/runner.py` | Orchestration. `Target`, `Options`, `detect`, `calibrate`, `consistency_flags`, `load_refs`, `_make_ctx`. `REFS_DIR=Path("refs")`, `RUNS_DIR=Path("runs")` (CWD-relative). |
| `src/modeldetector/client.py` | Raw httpx client. `Client.raw` (retry loop), `_attempt`, `_retryable`, `_backoff`, `chat`, `ask`, `detect_format`; `Response` accessors (`text`, `usage`, `input_tokens`, `output_tokens`, `stop_reason`, `error_message`) are type-safe; `BudgetExceeded`; SSE parsing `_extract_delta`. |
| `src/modeldetector/evidence.py` | `Evidence` dataclass, `combine` (cap 12 nats), `family_posterior`, `claude_model_posterior`, `expand_family`, `logp`. |
| `src/modeldetector/hypotheses.py` | Hypothesis space (`CLAUDE_MODELS`, `NON_CLAUDE_FAMILIES`, `ALL_HYPS`), `prior`, `CLAUDE_RULES` (cached 2026-11 table), advisor pairing `VALID_ADVISORS`, `THINKS_BY_DEFAULT`, `CLAUDE_MAX_OUTPUT`, `MODEL_ID_PATTERNS`, `SELF_REPORT_KEYWORDS`. |
| `src/modeldetector/probes/__init__.py` | `Ctx` (client, seed, rng, tokenizers, refs, `obs` shared observations, `ask`, `chat`, `nonce`). |
| `src/modeldetector/probes/tokenizer.py` | `run_counts` (differential input-token counts), `usage_scales`, `POOL`, `POOL_SET`, `SPECIAL_STRINGS`, `run_stream_boundaries`. |
| `src/modeldetector/probes/validation.py` | `run`, `run_canary`, `_send`, `_classify`, `_score`, `OUTCOME_P`, `neutralise_accepts`, `run_max_tokens_cap`, `run_default_thinking`. |
| `src/modeldetector/probes/metadata.py` | Post-pass over logged requests: response ids, headers, leaked model ids, `system_fingerprint`. No requests of its own. |
| `src/modeldetector/probes/identity.py` | Self-report and claimed cutoff. Low weight (0.6 per family vote, 0.15 per model vote). |
| `src/modeldetector/probes/behavior.py` | Answer distributions, capability questions, tokens/sec. Scored only when references exist. |
| `src/modeldetector/probes/sublayer.py` | `run`: 9 checks, points-based verdict. |
| `src/modeldetector/tokenizers_registry.py` | 14 local tokenizers (tiktoken + Hugging Face), `load_all`, `LocalTokenizer.count/boundaries`. `load_all` silently skips failures. |
| `src/modeldetector/probe_strings.py` | `generate` (tricky strings), `echo_passage`. |
| `src/modeldetector/report.py` | rich rendering, `render`. Shows INCONCLUSIVE panel instead of tables. |
| `tests/mock_server.py` | Mock endpoints: `qwen-vllm` 8701, `claude-sub` 8702, `fake-claude` 8703, `claude-strip` 8704. Pipeline self-test only, not accuracy evidence. |
| `tests/fault_stub.py` | Fault injection, Anthropic format: modes `429`, `retry`, `thinking`, `garbage`, `plain`. |
| `tests/baseline.py` | Starts the 4 mocks, runs `detect` with `seed=7`, prints top family/model/sublayer/flags/requests. Regression check. |
| `src/modeldetector/web/`, `.impeccable/`, `DESIGN.md`, `PRODUCT.md` | **Not part of this work.** Appeared untracked from a separate session (a web UI in progress). Untouched. |
| `refs/*.json`, `runs/`, `refs_config.json`, `.env` | Local state, see section 8. `runs/` is git-ignored. |

## 3. The `detect` pipeline (`runner.detect`)

1. `_make_ctx`: seed (given or `SystemRandom`), `Client` (log dir = run dir, `max_requests = --budget`), load tokenizers, load `refs/*.json` except `exclude_refs`.
2. `Client.detect_format`: if format is `auto`, try Anthropic then OpenAI with "Say OK."; first with non-empty text wins, else the first with a status not in {0, 404, 405}; else `RuntimeError` (CLI prints `detect failed: ...` and exits).
3. If `check_model`, run in order (each isolated by try/except):
   1. `tokenizer.run_counts` (2 baselines, 11 strings: `n_strings` pool + 3 special)
   2. `tokenizer.run_stream_boundaries` (1 streaming request)
   3. `validation.run`: `run_canary` (2), then every rule in `CLAUDE_RULES` shuffled (10 plain rules + 6 advisor rules), `run_max_tokens_cap`, `run_default_thinking`. Skipped (one unusable evidence) when format is not `anthropic`.
   4. `identity.run` (3 phrasings + cutoff)
   5. `behavior.run` (3 distributions x `n_dist`, plus 8 capability questions unless disabled)
   If only `check_sublayer`, run just the stream probe.
4. After each step: `BudgetExceeded` or `ctx.obs["budget_exhausted"]` stops further probes; partial evidence already gathered is kept.
5. `metadata.run` (wrapped in try/except).
6. `sublayer.run` if `check_sublayer` (wrapped).
7. **Neutralise decision:** if a sub-layer result exists and `ctx.obs["params_dropped"] is not False` (canary did not prove params reach a validating backend) and (`score >= 6` or any of `max_tokens`, `system_prompt`, `stop_sequences` flagged), call `validation.neutralise_accepts` on the evidence.
8. `evidence.combine` -> `family_posterior`, `claude_model_posterior`.
9. Flags: tokenizer coverage (fewer than 14 loaded), `usage_not_scaling`, `budget_exhausted`, INCONCLUSIVE.
10. Verdict (section 6). `consistency_flags` (tiktoken match, model claims Claude but signals disagree) are added **only when verdict is `ok`**.
11. Write `report.json` (`run_dir` created by the client). `cli` renders via `report.render` or prints JSON (`--json`).

Measured request counts (mock servers, `--quick`, `seed=7`, capability off): 39 for OpenAI format, 61 for Anthropic format. A full-mode count was not measured; the README's "~90" is the author's estimate **(unverified)**. `calibrate` forces `budget >= 260`.

## 4. Evidence model

- **Hypotheses:** 13 families (`claude` + 12 non-Claude) with uniform prior 1/13 each. Claude's 1/13 is split uniformly over 14 Claude models (`CLAUDE_MODELS`, includes `legacy`). Adding Claude variants does not inflate P(claude).
- **Evidence:** `loglik` maps hypothesis -> nats. Missing hypotheses count as 0. `usable=False` evidence is ignored by `combine`.
- **Combination (`combine`):** for each usable signal, subtract the max, clip at `-cap_per_signal` (12.0), add to the log prior, softmax. Only relative values matter, so a signal that is 0 for Claude and negative for everyone else favours Claude. This is why fake usage once yielded "Claude by elimination".
- **Strength** = max - min of the loglik (shown in the report).

### Signals

| Signal | Mechanism | Weight notes |
|---|---|---|
| `token_counts` | `usage(P+s+Q) - usage(P+Q)` for random pool strings vs 14 local tokenizers and calibrated reference counts. Hit probability `P_HIT=0.93`. | tiktoken families (`gpt`, `phi`) damped x0.6 (relays estimate usage with tiktoken). Floor -30. Discarded when `usage_scales` is false. |
| `stream_chunks` | Whether SSE chunk boundaries fall on a tokenizer's token boundaries. | Unusable if tokens per chunk < 0.9 (re-chunked) or fewer than 3 chunks. |
| `validation/*` | Accept/reject outcomes of Anthropic-specific requests vs `CLAUDE_RULES`. | See `OUTCOME_P` below. |
| `canary` | Two requests every Claude model rejects (invalid `thinking.type`, unknown field). | See below. |
| `max_tokens_cap` | `max_tokens=1_000_000`; parse cap from error text. | Unusable if accepted or no cap found. |
| `default_thinking` | Omit `thinking`; models in `THINKS_BY_DEFAULT` should return a thinking block. | Neutral when params are dropped and no block seen. |
| `id_format` | `msg_01`, `msg_bdrk_`, `msg_vrtx_`, `chatcmpl-` (29 chars), `resp_` | +1.5 nats, forgeable. |
| `leaked_model_id` | Model names in errors or `response.model` differing from the request. | +3 each, capped at 6. |
| `headers`, `system_fingerprint` | `anthropic-*` headers: +1.0 Claude; fingerprint +0.7 gpt. | Weak. |
| `self_report` | Regex over 3 answers. | 0.6 per family vote, 0.15 per Claude-model vote. |
| behaviour (`distributions`, `capability`, `speed`) | Compared with references only. | Without references these are unusable observations. |

### `OUTCOME_P` (validation scoring)

Probability of the outcome given (model predicted to reject, model predicted to accept, non-Claude backend):

| Outcome | P(reject-predicted) | P(accept-predicted) | P(non-Claude) |
|---|---|---|---|
| `reject_anthropic` | 0.90 | 0.03 | 0.04 |
| `reject_other` | 0.55 | 0.12 | 0.30 |
| `accept_effect` | 0.02 | 0.90 | 0.25 |
| `accept` | 0.30 | 0.65 | 0.65 |

`_classify`: 400/422 -> `reject_anthropic` if body looks Anthropic-shaped (`type: error` or `invalid_request_error`) else `reject_other`; 2xx -> `accept_effect` when an observable effect was seen (tool_use block, thinking block, prefill continued, uppercase mid-system obeyed, `usage.speed == fast`) else `accept`; a 2xx with an `error` body, 401/5xx, timeouts -> unusable. Rules with `message_required` need the exact text. Trusted references (`trusted_validation: true`, Anthropic first-party) override the cached table with observed outcomes.

### Canary and neutralisation

- `run_canary`: if both canary requests are accepted -> `ctx.obs["params_dropped"]=True`, canary evidence unusable. If at least one is rejected -> `params_dropped=False` (params reach a validating backend) with positive evidence for Claude (0.9 if Anthropic-shaped, else 0.6). Otherwise unknown (`None`).
- `neutralise_accepts` marks every plain `accept` validation evidence unusable (it carries no information when a layer strips parameters). `accept_effect` and rejections are kept.
- Applied in `validation.run` when `params_dropped` is true, and again in `runner.detect` when the sub-layer verdict says a rewriting layer exists and the canary did not prove otherwise.
- A layer that drops only unknown fields but forwards `thinking` is treated as "not dropped" (one canary rejected). Design limit.

## 5. Sub-to-API layer checks (`sublayer.run`)

Points are added for each `flag` result; `n/a` and `pass` add nothing.

| Check | Flag condition | Points |
|---|---|---|
| `hi_input_tokens` | `"hi"` costs > 200 input tokens (> 40) | 3 (1) |
| `hidden_cache` | cache read/creation tokens on a first-time prompt | 3 |
| `system_prompt` | `max_tokens=400`; reply is not the nonce word (partly obeyed: 1). Empty text -> `n/a`. | 3 (1) |
| `max_tokens` | `max_tokens=8` ignored (>12 tokens or >15 words) 3; wrong stop_reason 1 | 3 / 1 |
| `stop_sequences` | text contains 14 or 17 after stop on "13". Empty text -> `n/a`. | 2 |
| `history_fidelity` | `max_tokens=400`; fake assistant turn code word not recalled. Empty text -> `n/a`. | 2 |
| `harness_leak` | answers mention Claude Code, tools, cwd (Claude Code / official CLI: 4, else 2) | 4 / 2 |
| `count_tokens_endpoint`, `batches_endpoint` | Anthropic format only; not OK | 1 each |
| `models_endpoint` | informational | 0 |
| `stream_buffered`, `unified_ratelimit_headers`, `ttft` | buffered stream 2, unified rate-limit headers 2, TTFT > 6s 1 | |

Verdict: score >= 6 "LIKELY a subscription/harness layer", >= 3 "SOME signs", else "behaves like a raw API pass-through". The sub-layer result is separate from the model posterior (a harness still reaches a real Claude).

## 6. Verdict gating and flags

- `informative` = usable evidence with non-zero strength from probes `tokenizer`, `validation` or `behavior`. Metadata and identity are forgeable and do not count.
- `verdict`: `n/a` if `check_model` is false; `ok` if `informative`; else `inconclusive`.
- `inconclusive`: `report.render` prints a red panel, no tables; `cli.evaluate` skips the row; `consistency_flags` is not run.
- Flags in `report.flags`: fewer than 14 tokenizers loaded; `usage_not_scaling`; `budget_exhausted`; INCONCLUSIVE; and for `ok` runs the tiktoken-match and "claims Claude but signals say X" flags.

## 7. Client behaviour (`client.py`)

- Base URL: strip trailing `/`, `/chat/completions`, `/messages`; append `/v1` unless the URL already ends in a version segment matching `/v\d+[a-z0-9]*$` (`/v1`, `/v4`, `/v1beta`). `/v1beta/openai` therefore still gets `/v1` appended **(known limit)**.
- Auth: `auto` sends `Authorization: Bearer` for OpenAI format; both bearer and `x-api-key` for Anthropic format. `anthropic-version: 2023-06-01` default.
- `max_tokens` vs `max_completion_tokens`: one automatic retry on a 400 mentioning `max_completion_tokens`.
- **Retry policy (`raw`, `_retryable`, `_backoff`):** `max_retries=2`. Retried: 429, any 5xx, and transport errors whose type name starts with `ConnectError`, `ConnectTimeout` or `PoolTimeout` (request never reached the server). Not retried: other 4xx (validation probes depend on them), read timeouts and dropped connections (server may have billed them), `UnicodeError`. Backoff: `Retry-After` seconds (clamped 0..30) else `min(2^attempt, 15)`. Every attempt is logged with tag suffix `:retryN`.
- **Budget:** `n_requests` increments once per logical request; retries do not count, so `--budget` does not cap HTTP calls. Exceeding it raises `BudgetExceeded` before sending.
- Logging: every attempt appended to `raw.jsonl` with auth headers redacted (`authorization`, `x-api-key`, `api-key`, `cookie`, `set-cookie`). Other secret-bearing headers (for example `x-goog-api-key`) are not redacted **(known gap)**.
- Timeout 180s, redirects followed.

## 8. Data and files

- **`.env`** (see `.env.example`): `TARGET_BASE_URL`, `TARGET_API_KEY`, `TARGET_MODEL`, `TARGET_FORMAT` (`auto|anthropic|openai`), `TARGET_AUTH` (`auto|bearer|x-api-key|both`), `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`. `--key-env NAME` reads the key from another variable. Optional `HF_TOKEN` for Hugging Face rate limits.
- **`runs/<YYYYmmdd-HHMMSS>/report.json`**: `verdict`, `tokenizers_loaded`, `target`, `seed`, `requests_used`, `references_loaded`, `calibrated`, `family_posterior`, `claude_model_posterior` (both `null` for sublayer-only), `evidence[]` (probe, signal, summary, loglik, usable, calibrated, details), `sublayer`, `flags`, `observations` (`ctx.obs`), `run_dir`. **`raw.jsonl`**: one record per HTTP attempt (tag, method, url, redacted headers, bodies, status, elapsed, ttft, stream events). `runs/evaluation.json` from `evaluate`; calibration runs in `runs/calib-<label>-<ts>/`.
- **`refs/<label>.json`** (written by `calibrate`): `label`, `hyp`, `model`, `base_url`, `format`, `trusted_validation`, `created`, `token_diffs` (string -> count; dropped with `token_diffs_dropped` if usage is estimated by tiktoken or does not scale), `stream`, `validation` (Anthropic format only), `max_tokens_error`, `distributions`, `capability`, `tps`, `self_reports`, `claimed_cutoff`. Reference tokenizer evidence is shared across a Claude tokenizer generation (`CLAUDE_TOKENIZER_GEN`).
- **`refs_config.json`** (copy of `refs_config.example.json`): list of `{label, hyp, base_url, key_env, model, format, auth?, trusted_validation?}` for `calibrate-all` and `evaluate`.
- All of `refs/`, `runs/`, `refs_config.json` are resolved against the **current working directory**; `.env` is searched from the CWD upwards, then from the package directory. Run from one directory.
- Hugging Face cache holds tokenizer files downloaded by `modeldetector tokenizers`.

## 9. CLI

```
modeldetector detect  [--base-url U --key-env VAR --model M --format F --auth A --label L --budget N --seed S]
                      [--sublayer-only | --no-sublayer] [--quick] [--no-capability] [--json]
modeldetector calibrate --hyp claude:opus-5-5 --label X [--trusted-validation] [target options]
modeldetector calibrate-all          # every refs_config.json entry; one failure does not stop the rest
modeldetector evaluate [--quick]     # leave-one-out accuracy; broken or inconclusive references are skipped
modeldetector models  --base-url U --key-env VAR   # no model required
modeldetector tokenizers             # download/verify the 14 local tokenizers
```

`--quick`: `n_strings=8`, `n_dist=4`, capability off. Default budget 150. Unreachable endpoint: `detect failed: ...` and exit status 1.

## 10. Invariants (do not break)

1. Never retry 4xx other than 429; validation probes interpret 400/422/404 themselves.
2. Never retry read timeouts or dropped connections (possible double billing).
3. `usage_scales` is evaluated on pool strings only (`POOL_SET`), in both `run_counts` and `calibrate`; special strings legitimately give 0 on sanitising relays.
4. Flags that depend on the top family (`consistency_flags`) fire only when `verdict == "ok"`.
5. `--budget` counts logical requests, not HTTP attempts.
6. A probe crash or `BudgetExceeded` never discards other probes' evidence; crashes become unusable `Evidence(probe="runner")`.
7. Metadata and identity evidence never makes a run `ok` by itself.
8. Scoring constants (`OUTCOME_P`, the 12-nat cap, sub-layer points, thresholds) are tuning decisions, not bug-fix territory; change them only deliberately.
9. Only `Response` accessors should interpret response bodies; they tolerate non-dict bodies.

## 11. Known limits

- **Elimination:** Claude vs "other" rests on matching none of the listed tokenizers plus forgeable metadata. A relay whose usage scales but is fake (for example characters / 4) is not detected.
- **Rule table:** `CLAUDE_RULES`, `VALID_ADVISORS` and `CLAUDE_MAX_OUTPUT` are cached expectations dated 2026-11 **(unverified)** against live Anthropic. `calibrate --trusted-validation` with a first-party key replaces them with observations.
- **Thinking models and tiny `max_tokens`:** the false sub-layer flag was reproduced with a stub that assumed a thinking model spends a small budget on thinking; this was **not observed on a real endpoint**. Empty text is now `n/a` regardless.
- **Fixed probe pool:** `POOL` uses a fixed seed (271828), so a relay could memorise those 60 strings; the subset sampled per run is random.
- `/v1beta/openai` style URLs still get `/v1` appended.
- `.env` resolution walks parent directories.
- Canary treats a layer that only drops unknown fields as "params not dropped".
- Partial tokenizer set weakens exclusion: families without a loaded tokenizer tie with Claude at 0.
- Behaviour signals are unscored without references.

## 12. Changelog (branch `fix/robustness`, uncommitted)

| Change | Where |
|---|---|
| Fake or constant usage no longer reads as Claude; evidence discarded and flagged | `tokenizer.usage_scales`, `run_counts`, `calibrate` |
| Malformed bodies cannot crash; per-probe isolation | `Response` accessors, `runner.detect` |
| `inconclusive` verdict, no percentages, `evaluate` skips | `runner.detect`, `report.render`, `cli.evaluate` |
| Retry on 429/5xx/connect failures with backoff | `Client.raw`, `_retryable`, `_backoff` |
| Empty text is `n/a` in sub-layer checks; `max_tokens` 400 | `sublayer.run` |
| Partial evidence kept on budget exhaustion; flag | `validation.run`, `run_counts`, `behavior.run`, `runner.detect` |
| Unreachable endpoint exits cleanly; `evaluate` isolates failures | `cli.main`, `cli.evaluate` |
| `models` no longer needs `--model`; `.env` from CWD; `/v1` rule; tokenizer coverage flag | `cli`, `client`, `runner` |
| `speed_fast` reads `r.usage()` | `validation._send` |
| Tests moved into repo | `tests/fault_stub.py`, `tests/baseline.py` |

## 13. How to verify

Run from the repo root (Windows, `uv` with Python 3.13). Stop servers by PID afterwards (`netstat -ano | findstr :<port>`, `taskkill /PID <pid> /F`).

```
# regression: 4 mocks on 8701-8704, prints one line per mode; compare with the table
uv run python tests/baseline.py
```

Expected (seed 7, quick, capability off): `qwen-vllm` qwen 1.0, no layer, 39 requests; `claude-sub` claude 1.0, opus-5-5 0.816, layer score 24, 61 requests; `fake-claude` qwen 0.994, score 8, 1 flag, 61; `claude-strip` claude 0.987, score 24, 61.

Fault stubs (Anthropic format; `K` is any non-empty key in an env var):

```
python tests/fault_stub.py 429      9101 &   # always 429 -> verdict inconclusive
python tests/fault_stub.py thinking 9102 &   # constant usage + empty text on small max_tokens
python tests/fault_stub.py garbage  9103 &   # malformed bodies -> probe crash isolated
python tests/fault_stub.py retry    9105 &   # 429 twice per request then 200 -> raw.jsonl has :retry1/:retry2
export K=k
uv run modeldetector detect --base-url http://127.0.0.1:9101 --key-env K --model m --format anthropic --quick --no-capability
uv run modeldetector detect --base-url http://127.0.0.1:9 --key-env K --model m --quick      # clean "detect failed"
python tests/mock_server.py claude-sub 8702 &
uv run modeldetector detect --base-url http://127.0.0.1:8702 --key-env K --model m --format anthropic --quick --budget 20  # partial evidence + budget flag
```

Verified in this session: all of the above behaved as described. Nothing was run against a real provider; no API credits were spent.
