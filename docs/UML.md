# modeldetector: UML diagrams (Mermaid)

Companion to [ARCHITECTURE.md](ARCHITECTURE.md). Diagrams render on GitHub. Mermaid has no native use-case or deployment diagram, so those two are flowchart renderings of the UML forms.

## 1. Sequence: one `detect` run

```mermaid
sequenceDiagram
    autonumber
    actor Op as Operator
    participant CLI as cli.main
    participant RUN as runner.detect
    participant CL as Client
    participant EP as Target endpoint
    participant PR as probes
    participant EV as evidence.combine
    participant FS as runs dir

    Op->>CLI: modeldetector detect
    CLI->>RUN: detect(Target, Options)
    RUN->>CL: detect_format()
    CL->>EP: POST messages then chat completions
    alt neither format answers
        CL-->>CLI: RuntimeError
        CLI-->>Op: detect failed, exit 1
    else format found
        CL-->>RUN: anthropic or openai
    end

    loop each probe step, isolated by try/except
        RUN->>PR: tokenizer.run_counts
        PR->>CL: ask(...)
        Note over CL,EP: Client.raw retry loop
        loop up to 3 attempts
            CL->>EP: HTTP request
            EP-->>CL: response
            alt 429 or 5xx or ConnectError
                CL->>CL: backoff, Retry-After honoured
            else other status or read timeout
                CL->>CL: return, no retry
            end
        end
        CL-->>PR: Response
        PR-->>RUN: list of Evidence
    end
    RUN->>PR: tokenizer.run_stream_boundaries
    RUN->>PR: validation.run
    Note over PR: run_canary, then rules shuffled, then run_max_tokens_cap, then run_default_thinking
    RUN->>PR: identity.run
    RUN->>PR: behavior.run
    opt BudgetExceeded or budget_exhausted
        RUN->>RUN: stop probes, keep partial evidence
    end
    RUN->>PR: metadata.run over logged requests
    opt check_sublayer
        RUN->>PR: sublayer.run
        PR-->>RUN: score, verdict, checks
    end
    alt params_dropped is not False and sublayer says rewriting layer
        RUN->>PR: neutralise_accepts(evidence)
    end
    RUN->>EV: combine(evidence)
    EV-->>RUN: posterior
    RUN->>RUN: verdict ok or inconclusive, flags
    RUN->>FS: write report.json, raw.jsonl
    RUN-->>CLI: report
    CLI-->>Op: render or JSON
```

### 1b. Sequence: `calibrate`

```mermaid
sequenceDiagram
    autonumber
    actor Op as Operator
    participant CLI as cli.main
    participant RUN as runner.calibrate
    participant CL as Client
    participant REF as Trusted endpoint
    participant FS as refs dir

    Op->>CLI: modeldetector calibrate --hyp H
    CLI->>RUN: calibrate(Target, hyp, trusted_validation)
    RUN->>CL: detect_format()
    RUN->>CL: base prompt twice, then every pool and special string
    CL->>REF: requests
    REF-->>CL: usage counts
    alt counts match tiktoken or do not scale with input
        RUN->>RUN: drop token_diffs, record token_diffs_dropped
    end
    RUN->>CL: stream boundaries, validation rules if anthropic
    RUN->>CL: distributions, capability, identity
    RUN->>FS: write refs/label.json
    RUN-->>Op: saved path and request count
```

## 2. State machines

### 2a. Request lifecycle inside `Client.raw`

```mermaid
stateDiagram-v2
    [*] --> BudgetCheck
    BudgetCheck --> BudgetExceeded: n_requests at max_requests
    BudgetCheck --> Attempt: n_requests incremented once
    Attempt --> Classify: response or transport error
    Classify --> Done: 2xx or non-429 4xx
    Classify --> Done: read timeout or dropped connection
    Classify --> Retryable: 429, 5xx, ConnectError, ConnectTimeout, PoolTimeout
    Retryable --> Backoff: attempts left
    Retryable --> Done: retries exhausted
    Backoff --> Attempt: sleep Retry-After or 2 to the attempt
    Done --> [*]
    BudgetExceeded --> [*]
```

### 2b. Validation outcome classification

```mermaid
stateDiagram-v2
    [*] --> Sent
    Sent --> Unusable: 401, 5xx, timeout, 200 with error body
    Sent --> Rejected: status 400 or 422
    Sent --> Accepted: 2xx
    Rejected --> RejectAnthropic: Anthropic shaped error
    Rejected --> RejectOther: other body or message_required text missing
    Accepted --> AcceptEffect: observable effect seen
    Accepted --> AcceptPlain: no observable effect
    AcceptPlain --> Neutralised: params_dropped or rewriting layer detected
    AcceptPlain --> Scored
    AcceptEffect --> Scored
    RejectAnthropic --> Scored
    RejectOther --> Scored
    Unusable --> [*]
    Neutralised --> [*]
    Scored --> [*]
```

### 2c. Run verdict

```mermaid
stateDiagram-v2
    [*] --> Collecting
    Collecting --> Gating: probes finished or budget exhausted
    Gating --> NotApplicable: sublayer only
    Gating --> Ok: usable tokenizer, validation or behaviour evidence
    Gating --> Inconclusive: none of those
    Ok --> Reported: percentages, family flags
    Inconclusive --> Reported: INCONCLUSIVE panel, no percentages
    NotApplicable --> Reported: sub-layer table only
    Reported --> [*]
```

## 3. Use case (flowchart rendering of a use-case diagram)

```mermaid
flowchart LR
    Op(["Actor: Operator"])
    Tgt(["Actor: Target endpoint"])
    Ref(["Actor: Trusted reference endpoint"])
    HF(["Actor: Hugging Face Hub"])

    subgraph SYS["System boundary: modeldetector"]
        UC1("Detect model family")
        UC2("Identify Claude model")
        UC3("Detect sub-to-API layer")
        UC4("Calibrate reference fingerprint")
        UC5("Evaluate accuracy, leave one out")
        UC6("List endpoint models")
        UC7("Download local tokenizers")
        UC8("Review report and raw log")
    end

    Op --- UC1
    Op --- UC3
    Op --- UC4
    Op --- UC5
    Op --- UC6
    Op --- UC7
    Op --- UC8
    UC2 -. "extends" .-> UC1
    UC1 -. "includes" .-> UC8
    UC3 -. "includes" .-> UC8
    UC1 --- Tgt
    UC3 --- Tgt
    UC6 --- Tgt
    UC4 --- Ref
    UC5 --- Ref
    UC7 --- HF
```

## 4. Component diagram

```mermaid
flowchart TB
    subgraph CLI_["CLI"]
        cli["cli.py: main, evaluate"]
    end

    subgraph ORCH["Orchestration"]
        runner["runner.py: detect, calibrate, consistency_flags"]
    end

    subgraph NET["Transport"]
        client["client.py: Client.raw, Response, retry and budget"]
    end

    subgraph PROBES["probes package"]
        tok["tokenizer.py"]
        val["validation.py"]
        meta["metadata.py"]
        ident["identity.py"]
        beh["behavior.py"]
        sub["sublayer.py"]
        ctx["Ctx in __init__.py"]
    end

    subgraph MODEL["Inference model"]
        evid["evidence.py: combine"]
        hyp["hypotheses.py: rules and priors"]
    end

    subgraph OUT["Presentation"]
        report["report.py: render"]
    end

    subgraph REG["Tokenizers"]
        treg["tokenizers_registry.py"]
        pstr["probe_strings.py"]
    end

    subgraph LIBS["External libraries"]
        httpx["httpx"]
        tiktoken["tiktoken"]
        hfh["huggingface-hub and tokenizers"]
        rich["rich"]
        dotenv["python-dotenv"]
    end

    subgraph STORE["Local data stores"]
        envf[".env"]
        refs["refs/*.json"]
        runs["runs/timestamp: report.json, raw.jsonl"]
        rcfg["refs_config.json"]
        hfc["Hugging Face cache"]
    end

    cli --> runner
    cli --> report
    cli --> dotenv
    dotenv --> envf
    cli --> rcfg
    runner --> client
    runner --> ctx
    runner --> evid
    runner --> treg
    runner --> refs
    runner --> runs
    ctx --> client
    tok --> pstr
    tok --> treg
    tok --> hyp
    val --> hyp
    meta --> hyp
    ident --> hyp
    beh --> hyp
    evid --> hyp
    runner --> tok
    runner --> val
    runner --> meta
    runner --> ident
    runner --> beh
    runner --> sub
    client --> httpx
    treg --> tiktoken
    treg --> hfh
    hfh --> hfc
    report --> rich
```

## 5. Deployment diagram (flowchart rendering)

```mermaid
flowchart LR
    subgraph HOST["Operator workstation: Windows 11, PowerShell or Git Bash"]
        subgraph VENV["uv virtualenv .venv, Python 3.13"]
            app["modeldetector CLI process"]
        end
        subgraph FSYS["Project directory"]
            f1[".env"]
            f2["refs/ and refs_config.json"]
            f3["runs/"]
        end
        subgraph LOCAL["localhost test doubles"]
            m1["tests/mock_server.py: ports 8701 to 8704"]
            m2["tests/fault_stub.py: ports 9101 to 9106"]
        end
        cache["Hugging Face cache"]
    end

    subgraph REMOTE["Internet, HTTPS"]
        hub["Hugging Face Hub"]
        tgt["Target endpoint under test"]
        orr["OpenRouter reference"]
        ant["Anthropic API reference"]
    end

    app --- f1
    app --- f2
    app --- f3
    app --- cache
    app -->|"HTTP, test runs"| m1
    app -->|"HTTP, fault tests"| m2
    app -->|"tokenizer files, one-time"| hub
    hub --> cache
    app -->|"detect"| tgt
    app -->|"calibrate, evaluate"| orr
    app -->|"calibrate, optional"| ant
```
