"""Terminal rendering of a detection report."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

PRETTY = {
    "fable-5-2": "Claude Fable 5.2 / Mythos 5.2", "fable-5-1": "Claude Fable 5.1 / Mythos 5.1",
    "fable-5": "Claude Fable 5", "opus-5-5": "Claude Opus 5.5", "opus-5": "Claude Opus 5",
    "opus-4-8": "Claude Opus 4.8", "opus-4-7": "Claude Opus 4.7", "opus-4-6": "Claude Opus 4.6",
    "sonnet-5-5": "Claude Sonnet 5.5", "sonnet-5": "Claude Sonnet 5", "sonnet-4-6": "Claude Sonnet 4.6",
    "haiku-5-5": "Claude Haiku 5.5", "haiku-4-5": "Claude Haiku 4.5",
    "legacy": "older Claude (≤4.5 / 3.x)",
}


def _bar(p: float, width: int = 24) -> str:
    n = round(p * width)
    return "█" * n + "·" * (width - n)


def render(rep: dict) -> None:
    t = rep["target"]
    console.print(Panel.fit(f"[bold]{t['base_url']}[/]  model=[cyan]{t['model']}[/]  format={t['format']}\n"
                            f"requests used: {rep['requests_used']}   seed: {rep['seed']}   "
                            f"references: {len(rep['references_loaded'])}",
                            title="modeldetector"))
    if not rep["calibrated"]:
        console.print("[yellow]No reference fingerprints matched this run: probabilities rely on local "
                      "tokenizers + cached Claude API rules and are NOT calibrated. Run `modeldetector "
                      "calibrate` with a trusted source to make them meaningful.[/]")

    fam = rep.get("family_posterior")
    if rep.get("verdict") == "inconclusive":
        console.print(Panel.fit("[bold red]INCONCLUSIVE[/]: no usable tokenizer, validation or behaviour evidence "
                                "was collected. Any percentages would just be the prior, so none are shown. "
                                "See the evidence table for what failed (429/5xx, fixed usage, errors).",
                                border_style="red"))
        fam = None
    if fam:
        tb = Table(title="Model family", show_edge=False)
        tb.add_column("family"); tb.add_column("P", justify="right"); tb.add_column("")
        for f, p in list(fam.items())[:6]:
            tb.add_row(f, f"{p:.1%}", _bar(p))
        console.print(tb)
        cm = rep.get("claude_model_posterior") or {}
        if fam.get("claude", 0) < 0.05:
            cm = {}
            console.print("[dim](Claude family too unlikely to rank Claude models)[/]")
        tb = Table(title=f"If Claude (P={fam.get('claude', 0):.1%}): which model", show_edge=False)
        tb.add_column("model"); tb.add_column("P | Claude", justify="right"); tb.add_column("")
        for m, p in list(cm.items())[:6]:
            tb.add_row(PRETTY.get(m, m), f"{p:.1%}", _bar(p))
        if cm:
            console.print(tb)
            top_p = next(iter(cm.values()))
            if top_p < 0.5:
                console.print("[yellow]Claude model is UNDETERMINED from these signals. If a layer rewrites "
                              "requests, per-model API rules can't be observed; only calibrated capability/"
                              "speed/distribution references can separate models here.[/]")

    tb = Table(title="Evidence (strongest first)", show_lines=False, show_edge=False)
    tb.add_column("probe", style="dim"); tb.add_column("signal"); tb.add_column("strength", justify="right")
    tb.add_column("observation", overflow="fold")
    evs = sorted(rep["evidence"], key=lambda e: (not e["usable"], -_strength(e)))
    for e in evs:
        s = f"{_strength(e):.1f}" if e["usable"] else "—"
        tag = " [green](cal)[/]" if e.get("calibrated") else ""
        style = "" if e["usable"] else "dim"
        tb.add_row(e["probe"], e["signal"] + tag, s, f"[{style}]{e['summary']}[/]" if style else e["summary"])
    console.print(tb)

    sub = rep.get("sublayer")
    if sub:
        tb = Table(title=f"Sub-to-API layer: {sub['verdict']} (score {sub['score']})", show_edge=False)
        tb.add_column("check"); tb.add_column("result"); tb.add_column("detail", overflow="fold")
        for c in sub["checks"]:
            col = {"flag": "red", "pass": "green"}.get(c["result"], "dim")
            tb.add_row(c["name"], f"[{col}]{c['result']}[/]", c["detail"])
        console.print(tb)
    for f in rep.get("flags") or []:
        console.print(f"[bold red]⚠ {f}[/]")
    console.print(f"[dim]full report + raw request log: {rep['run_dir']}[/]")


def _strength(e: dict) -> float:
    ll = e.get("loglik") or {}
    if not ll:
        return 0.0
    v = list(ll.values())
    return max(v) - min(v)
