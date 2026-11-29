"""Temporary, self-restoring probe: does `reasoning:true` change pi's max_tokens?

Backs up ~/.pi/agent/models.json, patches the taylormade model, runs pi against
the capture proxy, prints the resulting max_tokens, and always restores the
original file in a finally block.
"""

import json
import os
import shutil
import subprocess
import sys

WORKDIR = r"C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade"
HOME = os.path.expanduser("~")
MODELS = os.path.join(HOME, ".pi", "agent", "models.json")
BAK = MODELS + ".bak_probe_20261128"
CAPTURE = os.path.join(WORKDIR, "reports", "pi_request_capture_2026-11-28.json")

shutil.copy2(MODELS, BAK)
try:
    cfg = json.load(open(MODELS, encoding="utf-8"))
    models = cfg["providers"]["taylormade"]["models"]
    target = [m for m in models if m["id"] == "taylormade-qwen38-flash-next"][0]
    print("before:", {k: target.get(k) for k in ("reasoning", "maxTokens", "compat")})
    target["reasoning"] = True
    target["thinkingLevelMap"] = {"off": None, "minimal": "minimal", "low": "low"}
    json.dump(cfg, open(MODELS, "w", encoding="utf-8"), indent=4)
    print("patched reasoning=true; running pi capture", flush=True)

    run = subprocess.run(
        [
            "pi", "--provider", "taylormade",
            "--model", "taylormade-qwen38-flash-next",
            "-p", "hi", "--no-session",
        ],
        cwd=WORKDIR, capture_output=True, text=True, timeout=120, shell=True,
    )
    print("pi_exit:", run.returncode, "out:", run.stdout.strip()[:200])
    obj = json.load(open(CAPTURE, encoding="utf-8"))
    print("AFTER max_tokens:", obj.get("max_tokens"), "max_completion_tokens:",
          obj.get("max_completion_tokens"))
finally:
    shutil.copy2(BAK, MODELS)
    print("restored models.json from", BAK)
