"""Frozen timing harness for TAYLORMADE-QUANT-001.

Reads the frozen TEST_SPEC.md, verifies hashes, then runs each store cell in order:
start n22_serve, wait for /health, send frozen prompts, time SSE chunks, sample VRAM,
kill the server, and write one self-contained JSON artifact per cell.

ASCII-only. No third-party dependencies. No numbers are hand-typed into the report.

Usage:
  uv run --no-project python scripts/tm_quant_bench.py \
      specs/TAYLORMADE-QUANT-001/TEST_SPEC.md
"""

import hashlib
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime

FROZEN_SPEC_SHA256 = {
    "1": "37E69B3A7C033C4FFC41C122990EEF07D7F02A98BE8B40EE6737A1443E91582E",
    "2": "0C6093131A24F2E6D5827FEAC41F904E0FF3A4B6425AC13B3BDF5284153C6D64",
}
PROMPT = "The quick brown fox jumps over the lazy dog. " * 40
MAX_TOKENS = 64
SERVE_MAX_TOKENS = 128
SERVE_MAX_SEQ = 512
HEALTH_TIMEOUT_S = 300
VRAM_INTERVAL_S = 1.0


def sha256_file(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        remaining = limit
        while True:
            n = 1024 * 1024 if remaining is None else min(1024 * 1024, remaining)
            if n <= 0:
                break
            chunk = fh.read(n)
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return h.hexdigest().upper()


def now():
    return datetime.now().astimezone().isoformat()


def parse_frontmatter(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    m = re.match(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", text, re.DOTALL)
    if not m:
        raise SystemExit("spec has no frontmatter: " + path)
    data = {}
    for line in m.group(1).splitlines():
        top = re.match(r"^([A-Za-z0-9_]+):\s*(.*)$", line)
        if top:
            v = top.group(2).strip()
            if v.startswith("[") and v.endswith("]"):
                v = [x.strip().strip("'\"") for x in v[1:-1].split(",") if x.strip()]
            else:
                v = v.strip("'\"")
            data[top.group(1)] = v
    return data


def resolve(root, path):
    if not path:
        return ""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(root, path))


def port_open(port, timeout=0.5):
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout):
            return True
    except OSError:
        return False


def discover_vram_instance():
    """Pick the GPU Adapter Memory instance with the largest dedicated usage."""
    ps = (
        "$c=Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction Stop; "
        "foreach($x in $c.CounterSamples){ "
        "$p=$x.Path; $i=$p.IndexOf('('); $j=$p.IndexOf(')'); "
        "if($i -ge 0 -and $j -gt $i){ "
        "Write-Output ($p.Substring($i+1,$j-$i-1)+','+[math]::Round($x.CookedValue/1MB,1)) } }"
    )
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                         capture_output=True, text=True, errors="replace", timeout=60)
    best, best_val = "", -1.0
    for line in (out.stdout or "").splitlines():
        parts = line.strip().split(",")
        if len(parts) == 2:
            try:
                val = float(parts[1])
            except ValueError:
                continue
            if val > best_val:
                best, best_val = parts[0], val
    return best, best_val


class VramSampler:
    def __init__(self, instance, csv_path):
        self.instance = instance
        self.csv_path = csv_path
        self.proc = None
        self.fh = None
        self.thread = None
        self.stop = threading.Event()

    def start(self):
        self.fh = open(self.csv_path, "w", encoding="ascii")
        self.fh.write("timestamp,dedicated_used_mB,shared_used_mB\n")
        self.fh.flush()
        inst = self.instance.replace("'", "''")
        ps = (
            "$ErrorActionPreference='SilentlyContinue'; "
            "$p='\\GPU Adapter Memory(%s)'; " % inst +
            "while($true){ "
            "$c=Get-Counter ($p+'\\Dedicated Usage'),($p+'\\Shared Usage') "
            "-SampleInterval 1 -MaxSamples 1; "
            "if(-not $c){Start-Sleep -Milliseconds 250; continue}; "
            "$d=($c.CounterSamples | Where-Object {$_.Path -like '*dedicated usage*'})[0].CookedValue/1MB; "
            "$s=($c.CounterSamples | Where-Object {$_.Path -like '*shared usage*'})[0].CookedValue/1MB; "
            "Write-Output ((Get-Date -Format o)+','+[math]::Round($d,1)+','+[math]::Round($s,1)) }"
        )
        self.stop.clear()
        self.proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", ps],
            stdout=self.fh, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def finish(self):
        self.stop.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.fh:
            self.fh.close()


def http_request(port, payload, stream, timeout=None):
    """Returns (status, list_of_data_event_timestamps, body_or_None)."""
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
    conn.request("POST", "/v1/chat/completions", body=body,
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    status = resp.status
    stamps = []
    raw = b""
    if stream:
        while True:
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").strip()
            if text.startswith("data: "):
                payload_text = text[6:].strip()
                if payload_text == "[DONE]":
                    break
                stamps.append(time.monotonic())
                raw += line
    else:
        raw = resp.read()
    conn.close()
    return status, stamps, raw.decode("utf-8", errors="replace")


def store_manifest(store_dir):
    rows = []
    for name in sorted(os.listdir(store_dir)):
        path = os.path.join(store_dir, name)
        if not os.path.isfile(path) or name.startswith("ple") or name.startswith("intent"):
            continue
        st = os.stat(path)
        rows.append({"name": name, "bytes": st.st_size, "sha256": sha256_file(path)})
    return rows


def certified_layers(store_dir):
    """Read reserved0 bit 0 from each layer .n22 header; return (ok, detail)."""
    rows = []
    for name in sorted(os.listdir(store_dir)):
        # Only the numbered per-layer stores. Trial files such as layer0_gdn.n22 or
        # layer3_qsa_q3tail.n22 are deliberately partial and must not gate certification.
        if not re.match(r"^layer\d+\.n22$", name):
            continue
        path = os.path.join(store_dir, name)
        with open(path, "rb") as fh:
            head = fh.read(16)
        flag = int.from_bytes(head[12:16], "little") & 1 if len(head) >= 16 else 0
        rows.append({"name": name, "complete_bit": flag})
    return rows, all(r["complete_bit"] == 1 for r in rows) if rows else False


def vram_summary(csv_path):
    if not os.path.isfile(csv_path):
        return {"samples": 0, "dedicated_peak_mib": None, "shared_peak_mib": None}
    dedicated, shared = [], []
    with open(csv_path, "r", encoding="ascii") as fh:
        next(fh, None)
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) != 3:
                continue
            try:
                dedicated.append(float(parts[1]))
                shared.append(float(parts[2]))
            except ValueError:
                continue
    if not dedicated:
        return {"samples": 0, "dedicated_peak_mib": None, "shared_peak_mib": None}
    return {"samples": len(dedicated),
            "dedicated_peak_mib": round(max(dedicated), 1),
            "shared_peak_mib": round(max(shared), 1)}


def run_cell(cell, data, root, out_dir, harness_hash, spec_hash):
    label = cell["label"]
    store_dir = resolve(root, cell["store_dir"])
    port = int(data["router_port"])
    if not os.path.isdir(store_dir):
        raise SystemExit("store dir missing for %s: %s" % (label, store_dir))
    if not os.path.isfile(os.path.join(store_dir, "globals.n22")):
        raise SystemExit("globals.n22 missing for %s - store cannot load: %s" % (label, store_dir))
    if port_open(port):
        raise SystemExit("port %s already occupied; refusing to start %s" % (port, label))

    layers, certified = certified_layers(store_dir)
    if not certified:
        raise SystemExit("store %s has layer files without complete bit: %s" % (label, layers))
    max_layers = int(data["max_layers"]) if data.get("max_layers") else None
    if max_layers is not None and len(layers) != max_layers:
        raise SystemExit("store %s has %d layers, expected max_layers=%d" %
                         (label, len(layers), max_layers))

    engine = resolve(root, data["engine_exe"])
    spec_path = resolve(root, data.get("spec_path", "specs/qwen38_flash_next.model_spec.json"))
    ple_path = resolve(root, data.get("ple_path", "D:/taylormade_m4/store/ple.pler"))
    cmd = [engine, str(port), "--graph", "--store-dir", store_dir,
           "--spec", spec_path, "--ple", ple_path,
           "--max-tokens", str(SERVE_MAX_TOKENS), "--max-seq", str(SERVE_MAX_SEQ)]
    if max_layers is not None:
        cmd += ["--max-layers", str(max_layers)]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(out_dir, "serve_%s_%s.log" % (label.lower(), ts))
    vram_csv = os.path.join(out_dir, "vram_%s_%s.csv" % (label.lower(), ts))
    raw_path = os.path.join(out_dir, "cell_%s_%s.json" % (label.lower(), ts))

    instance, baseline = discover_vram_instance()
    record = {
        "spec_id": data["spec_id"], "spec_version": data.get("version"),
        "spec_sha256": spec_hash, "harness_sha256": harness_hash,
        "engine_sha256": sha256_file(engine), "cell": label,
        "created": now(), "command": cmd, "flags": cmd[2:],
        "store_dir": store_dir, "store_manifest": store_manifest(store_dir),
        "layer_completion_bits": layers,
        "vram_instance": instance, "vram_baseline_dedicated_mib": baseline,
        "prompt": PROMPT, "requested_max_tokens": MAX_TOKENS,
        "attempts": [], "server_log": log_path,
    }

    sampler = VramSampler(instance, vram_csv)
    proc = None
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=root)
            deadline = time.time() + HEALTH_TIMEOUT_S
            healthy = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                if port_open(port):
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                        conn.request("GET", "/health")
                        r = conn.getresponse()
                        healthy = r.status == 200
                        conn.close()
                    except OSError:
                        healthy = False
                if healthy:
                    break
                time.sleep(1)
            record["health_ok"] = healthy
            if not healthy:
                record["status"] = "FAILED_HEALTH"
                record["server_exit_code"] = proc.poll()
                return raw_path, record

            sampler.start()
            for rep in range(int(data.get("reps", 3))):
                t0 = time.monotonic()
                status, stamps, _ = http_request(port, {
                    "messages": [{"role": "user", "content": PROMPT}],
                    "max_tokens": MAX_TOKENS, "temperature": 0.0, "stream": True,
                }, stream=True)
                wall = time.monotonic() - t0
                attempt = {"rep": rep + 1, "http_status": status,
                           "sse_data_events": len(stamps), "wall_seconds": round(wall, 3)}
                if len(stamps) >= 2:
                    attempt["ttft_ms"] = round((stamps[0] - t0) * 1000.0, 1)
                    attempt["decode_tok_s"] = round(
                        (len(stamps) - 1) / (stamps[-1] - stamps[0]), 3)
                    attempt["decode_span_s"] = round(stamps[-1] - stamps[0], 3)
                record["attempts"].append(attempt)

            # One non-stream call reads token counts back from the API, as the spec requires.
            status, _, body = http_request(port, {
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": MAX_TOKENS, "temperature": 0.0,
            }, stream=False, timeout=1800)
            record["usage_http_status"] = status
            try:
                record["usage_from_api"] = json.loads(body).get("usage")
            except (ValueError, AttributeError):
                record["usage_from_api"] = None
            record["status"] = "OK"
    finally:
        sampler.finish()
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            record["server_exit_code"] = proc.returncode
        record["vram_csv"] = vram_csv
        record["vram"] = vram_summary(vram_csv)
        record["ended"] = now()
        with open(raw_path, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)

    ttft = [a["ttft_ms"] for a in record["attempts"] if "ttft_ms" in a]
    dec = [a["decode_tok_s"] for a in record["attempts"] if "decode_tok_s" in a]
    if dec:
        mean = sum(dec) / len(dec)
        var = sum((x - mean) ** 2 for x in dec) / len(dec)
        print("%-3s exit=%s ttft=%s ms decode=%0.2f +/- %0.2f tok/s vram=%s MiB" %
              (label, record.get("server_exit_code"),
               round(sum(ttft) / len(ttft), 1) if ttft else "n/a",
               mean, var ** 0.5, record["vram"]["dedicated_peak_mib"]))
    else:
        print("%-3s STATUS=%s - see %s" % (label, record.get("status"), raw_path))
    return raw_path, record


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: tm_quant_bench.py <TEST_SPEC.md>")
    spec_path = os.path.abspath(sys.argv[1])
    spec_hash = sha256_file(spec_path)
    data = parse_frontmatter(spec_path)
    spec_ver = str(data.get("version", "1"))
    expected_spec_hash = FROZEN_SPEC_SHA256.get(spec_ver)
    if not expected_spec_hash:
        raise SystemExit("unsupported frozen spec version: %s" % spec_ver)
    if spec_hash != expected_spec_hash:
        raise SystemExit("spec hash differs from frozen v%s value: %s != %s" %
                         (spec_ver, spec_hash, expected_spec_hash))
    root = os.path.normpath(data["repo_root"])
    out_dir = resolve(root, data["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    harness_hash = sha256_file(os.path.abspath(__file__))
    engine = resolve(root, data["engine_exe"])
    expected = data["engine_sha256"].upper()
    actual = sha256_file(engine)
    if actual != expected:
        raise SystemExit("engine hash mismatch: %s != %s" % (actual, expected))
    print("spec=%s harness=%s engine=%s" %
          (spec_hash[:12], harness_hash[:12], actual[:12]))

    cells = []
    i = 1
    while "store_%d_dir" % i in data:
        cells.append({"label": data["model_%d_label" % i],
                      "store_dir": data["store_%d_dir" % i]})
        i += 1
    if not cells:
        raise SystemExit("no store_N_dir fields in spec")

    for cell in cells:
        raw_path, rec = run_cell(cell, data, root, out_dir, harness_hash, spec_hash)
        print("ARTIFACT=" + raw_path)
        if rec.get("status") != "OK":
            print("STOPPING: cell %s did not complete; failure is data, kept on disk" %
                  cell["label"])
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
