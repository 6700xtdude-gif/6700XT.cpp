"""Self-restoring sweep: which maxTokens values does pi actually send?"""
import json
import os
import shutil
import subprocess

WORKDIR = r"C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade"
MODELS = os.path.join(os.path.expanduser("~"), ".pi", "agent", "models.json")
BAK = MODELS + ".bak_sweep_20261128"
CAPTURE = os.path.join(WORKDIR, "reports", "pi_request_capture_usage_2026-11-28.json")

shutil.copy2(MODELS, BAK)
try:
    for val in (512, 768, 1000, 1024, 1500, 2048, 4096):
        cfg = json.load(open(BAK, encoding="utf-8"))
        tgt = [m for m in cfg["providers"]["taylormade"]["models"]
               if m["id"] == "taylormade-qwen38-flash-next"][0]
        tgt["contextWindow"] = 32768
        tgt["maxTokens"] = val
        tgt.pop("compat", None)
        json.dump(cfg, open(MODELS, "w", encoding="utf-8"), indent=4)
        subprocess.run(
            ["pi", "--provider", "taylormade", "--model", "taylormade-qwen38-flash-next",
             "-p", "hi", "--no-session"],
            cwd=WORKDIR, capture_output=True, text=True, timeout=120, shell=True,
        )
        obj = json.load(open(CAPTURE, encoding="utf-8"))
        print(f"maxTokens={val:5d} -> max_tokens={obj.get('max_tokens')} "
              f"max_completion_tokens={obj.get('max_completion_tokens')}", flush=True)
finally:
    shutil.copy2(BAK, MODELS)
    print("restored models.json")
