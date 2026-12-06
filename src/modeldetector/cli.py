"""Command line interface.

  modeldetector detect                 # uses TARGET_* from .env
  modeldetector detect --sublayer-only
  modeldetector calibrate --label X --hyp claude:opus-5-5 --base-url ... --key-env ... --model ...
  modeldetector calibrate-all          # every entry in refs_config.json
  modeldetector evaluate               # leave-one-out confusion matrix over refs_config.json
  modeldetector models --base-url ... --key-env ...
  modeldetector tokenizers             # pre-download local tokenizers
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from . import hypotheses as H
from . import report as R
from . import runner


def _target_from_env(a, need_model: bool = True) -> runner.Target:
    base = a.base_url or os.getenv("TARGET_BASE_URL")
    key = os.getenv(a.key_env) if a.key_env else os.getenv("TARGET_API_KEY")
    model = a.model or os.getenv("TARGET_MODEL")
    if not (base and key and (model or not need_model)):
        sys.exit("Missing target: set TARGET_BASE_URL, TARGET_API_KEY, TARGET_MODEL in .env "
                 "(or pass --base-url/--key-env/--model)")
    return runner.Target(base, key, model, a.format or os.getenv("TARGET_FORMAT", "auto"),
                         a.auth or os.getenv("TARGET_AUTH", "auto"), a.label or "target")


def _common(p):
    p.add_argument("--base-url")
    p.add_argument("--key-env", help="name of the env var holding the API key")
    p.add_argument("--model")
    p.add_argument("--format", choices=["auto", "anthropic", "openai"])
    p.add_argument("--auth", choices=["auto", "bearer", "x-api-key", "both"])
    p.add_argument("--label")
    p.add_argument("--budget", type=int, default=150, help="max requests for this run")
    p.add_argument("--seed", type=int)


def main(argv=None) -> None:
    # prefer a .env in the working directory (refs/, runs/ and refs_config.json are CWD-relative too)
    load_dotenv(find_dotenv(usecwd=True) or find_dotenv())
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="modeldetector")
    sp = ap.add_subparsers(dest="cmd", required=True)

    d = sp.add_parser("detect", help="identify the model behind an endpoint")
    _common(d)
    d.add_argument("--sublayer-only", action="store_true", help="only check for a sub-to-API layer")
    d.add_argument("--no-sublayer", action="store_true", help="skip the sub-to-API layer checks")
    d.add_argument("--quick", action="store_true", help="fewer requests (~40)")
    d.add_argument("--json", action="store_true", help="print the JSON report")
    d.add_argument("--no-capability", action="store_true",
                   help="skip the 8 capability questions (they can burn thinking tokens on Opus-class models)")

    c = sp.add_parser("calibrate", help="record a reference fingerprint from a trusted endpoint")
    _common(c)
    c.add_argument("--hyp", required=True, choices=H.ALL_HYPS)
    c.add_argument("--trusted-validation", action="store_true",
                   help="endpoint is Anthropic first-party: use its validation outcomes as ground truth")

    sp.add_parser("calibrate-all", help="calibrate every entry in refs_config.json")
    ev = sp.add_parser("evaluate", help="leave-one-out confusion matrix over calibrated references")
    ev.add_argument("--quick", action="store_true")

    m = sp.add_parser("models", help="list models an endpoint offers")
    _common(m)
    sp.add_parser("tokenizers", help="download/verify local tokenizers")
    u = sp.add_parser("ui", help="serve the web UI (visitors paste their own endpoint + key)")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=8765)
    u.add_argument("--allow-local", action="store_true",
                   help="dev only: allow targets on loopback/private addresses (disables the SSRF guard)")

    a = ap.parse_args(argv)

    if a.cmd == "ui":
        from .web import server
        server.serve(a.host, a.port, a.allow_local)
        return

    if a.cmd == "tokenizers":
        from . import tokenizers_registry as TR
        toks = TR.load_all(verbose=True)
        print(f"{len(toks)}/{len(TR.TOKENIZERS)} tokenizers ready: {', '.join(toks)}")
        return

    if a.cmd == "models":
        from .client import Client
        t = _target_from_env(a, need_model=False)
        cl = Client(t.base_url, t.api_key, t.model or "x", "openai", t.auth_style)
        r = cl.raw("GET", "/models", None)
        data = r.json().get("data") if r.ok else None
        if not data:
            sys.exit(f"/models -> {r.status}: {str(r.body)[:300]}")
        for x in data:
            print(x.get("id"))
        return

    if a.cmd == "detect":
        t = _target_from_env(a)
        opts = runner.Options(check_sublayer=not a.no_sublayer, check_model=not a.sublayer_only,
                              budget=a.budget, seed=a.seed)
        if a.quick:
            opts.n_strings, opts.n_dist, opts.capability = 8, 4, False
        if a.no_capability:
            opts.capability = False
        log = (lambda s: print(s, file=sys.stderr)) if a.json else (lambda s: R.console.print(f"[dim]{s}[/]"))
        try:
            rep = runner.detect(t, opts, log=log)
        except RuntimeError as ex:  # endpoint unreachable / speaks neither format
            sys.exit(f"detect failed: {ex}")
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
        else:
            R.render(rep)
        return

    if a.cmd == "calibrate":
        t = _target_from_env(a)
        if not a.label:
            sys.exit("--label is required for calibrate")
        runner.calibrate(t, a.hyp, runner.Options(budget=a.budget, seed=a.seed, n_dist=25),
                         a.trusted_validation)
        return

    cfg_path = Path("refs_config.json")
    if a.cmd in ("calibrate-all", "evaluate"):
        if not cfg_path.exists():
            sys.exit("refs_config.json not found (copy refs_config.example.json)")
        entries = json.loads(cfg_path.read_text(encoding="utf-8"))
        if a.cmd == "calibrate-all":
            for e in entries:
                key = os.getenv(e["key_env"])
                if not key:
                    print(f"skip {e['label']}: ${e['key_env']} not set")
                    continue
                t = runner.Target(e["base_url"], key, e["model"], e.get("format", "auto"),
                                  e.get("auth", "auto"), e["label"])
                try:
                    runner.calibrate(t, e["hyp"], runner.Options(n_dist=25), e.get("trusted_validation", False))
                except Exception as ex:  # keep going: one bad reference should not stop the rest
                    print(f"[calibrate] {e['label']} failed: {type(ex).__name__}: {ex}")
            return
        evaluate(entries, quick=a.quick)


def evaluate(entries: list[dict], quick: bool) -> None:
    """Run detection against each reference endpoint with its own fingerprint held out."""
    from rich.table import Table
    rows = []
    for e in entries:
        key = os.getenv(e["key_env"])
        if not key or not (runner.REFS_DIR / f"{e['label']}.json").exists():
            continue
        t = runner.Target(e["base_url"], key, e["model"], e.get("format", "auto"), e.get("auth", "auto"), e["label"])
        opts = runner.Options(check_sublayer=False, exclude_refs={e["label"]})
        if quick:
            opts.n_strings, opts.n_dist, opts.capability = 8, 4, False
        R.console.print(f"[dim]evaluating {e['label']} ...[/]")
        try:
            rep = runner.detect(t, opts, log=lambda s: None)
        except Exception as ex:  # one broken reference must not stop the evaluation
            R.console.print(f"[yellow]{e['label']}: failed ({type(ex).__name__}: {ex}), skipped[/]")
            continue
        if rep.get("verdict") != "ok":
            R.console.print(f"[yellow]{e['label']}: inconclusive run, excluded from accuracy[/]")
            continue
        fam = rep["family_posterior"]
        top_fam = next(iter(fam))
        cm = rep["claude_model_posterior"]
        top_m = next(iter(cm))
        true_fam = H.family_of(e["hyp"])
        rows.append({"label": e["label"], "true": e["hyp"], "pred_family": top_fam, "p_family": fam[top_fam],
                     "pred_model": top_m if top_fam == "claude" else None,
                     "p_model": cm[top_m], "family_ok": top_fam == true_fam,
                     "model_ok": (true_fam != "claude") or (f"claude:{top_m}" == e["hyp"])})
    if not rows:
        sys.exit("nothing to evaluate: calibrate first")
    tb = Table(title="Leave-one-out evaluation")
    for col in ("label", "true", "predicted", "P", "family", "model"):
        tb.add_column(col)
    for r in rows:
        pred = r["pred_family"] + (f":{r['pred_model']}" if r["pred_model"] else "")
        tb.add_row(r["label"], r["true"], pred, f"{r['p_family']:.0%}",
                   "✔" if r["family_ok"] else "✘", "✔" if r["model_ok"] else "✘")
    R.console.print(tb)
    n = len(rows)
    fa = sum(r["family_ok"] for r in rows) / n
    claude_rows = [r for r in rows if H.family_of(r["true"]) == "claude"]
    ma = sum(r["model_ok"] for r in claude_rows) / len(claude_rows) if claude_rows else float("nan")
    R.console.print(f"family accuracy {fa:.0%} over {n} endpoints; Claude-model accuracy {ma:.0%} "
                    f"over {len(claude_rows)} Claude endpoints (leave-one-out, small sample)")
    out = runner.RUNS_DIR / "evaluation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
