import json, subprocess, sys, time, os, io
sys.path.insert(0, "src")
from modeldetector import runner
modes = [("qwen-vllm", 8701, "openai"), ("claude-sub", 8702, "anthropic"), ("fake-claude", 8703, "anthropic"), ("claude-strip", 8704, "anthropic")]
procs = [subprocess.Popen([sys.executable, "tests/mock_server.py", m, str(p)]) for m, p, _ in modes]
time.sleep(3)
os.environ["K"] = "k"
res = {}
try:
    for m, p, fmt in modes:
        t = runner.Target(f"http://127.0.0.1:{p}", "k", "claude-opus-5-5", fmt, "auto", m)
        o = runner.Options(seed=7, n_strings=8, n_dist=4, capability=False)
        rep = runner.detect(t, o, log=lambda s: None)
        fam = rep["family_posterior"]; cm = rep["claude_model_posterior"]
        res[m] = {"fam": [(k, round(v, 3)) for k, v in list(fam.items())[:2]], "model": [(k, round(v, 3)) for k, v in list(cm.items())[:2]],
                  "sub": rep["sublayer"] and (rep["sublayer"]["verdict"][:30], rep["sublayer"]["score"]), "flags": len(rep["flags"]),
                  "req": rep["requests_used"], "verdict": rep.get("verdict")}
finally:
    for pr in procs: pr.terminate()
print(json.dumps(res, indent=1))
