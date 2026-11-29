"""Self-restoring probe: minimal fresh provider, does pi still send max_tokens=1?"""
import json
import os
import shutil
import subprocess

WORKDIR = r"C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade"
MODELS = os.path.join(os.path.expanduser("~"), ".pi", "agent", "models.json")
BAK = MODELS + ".bak_fresh_20261128"
CAPTURE = os.path.join(WORKDIR, "reports", "pi_request_capture_usage_2026-11-28.json")

shutil.copy2(MODELS, BAK)
try:
    cfg = json.load(open(MODELS, encoding="utf-8"))
    cfg["providers"]["probezz"] = {
        "name": "probe",
        "baseUrl": "http://127.0.0.1:8199/v1",
        "api": "openai-completions",
        "apiKey": "local",
        "models": [{
            "id": "probe-model",
            "name": "probe",
            "input": ["text"],
            "contextWindow": 4096,
            "maxTokens": 999,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        }],
    }
    json.dump(cfg, open(MODELS, "w", encoding="utf-8"), indent=4)
    run = subprocess.run(
        ["pi", "--provider", "probezz", "--model", "probe-model", "-p", "hi", "--no-session"],
        cwd=WORKDIR, capture_output=True, text=True, timeout=120, shell=True,
    )
    print("pi_exit:", run.returncode, "out:", run.stdout.strip()[:200])
    obj = json.load(open(CAPTURE, encoding="utf-8"))
    print("model:", obj.get("model"), "max_tokens:", obj.get("max_tokens"),
          "max_completion_tokens:", obj.get("max_completion_tokens"))
finally:
    shutil.copy2(BAK, MODELS)
    print("restored models.json")
