#!/usr/bin/env python3
"""
build_m4_store.py — Reference-counted multi-shard build orchestrator for Taylormade M4.

Builds Qwen/Qwen3.8-Flash-Next into per-layer .n22 stores, globals.n22, and the
102.4 GB PLE row store (.pler), deleting raw safetensors shards ONLY when every
consumer task in the dependency DAG has completed and verified.

Usage:
  uv run --no-project python scripts/build_m4_store.py --self-test
  uv run --no-project python scripts/build_m4_store.py --plan [--include-mtp]
  uv run --no-project python scripts/build_m4_store.py --run --store-dir D:\\taylormade_m4\\store --stripe-dir C:\\taylormade_m4\\store
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main"
TREE_URL = "https://huggingface.co/api/models/Qwen/Qwen3.8-Flash-Next/tree/main"
DEFAULT_MAP = Path(r"D:\taylormade_m4\headers\map.json")
DEFAULT_HEADERS = Path(r"D:\taylormade_m4\headers")
DEFAULT_RAW = Path(r"D:\taylormade_m4\raw")
DEFAULT_SPEC = Path(r"specs\qwen38_flash_next.model_spec.json")


def shard_num(shard_file: str) -> int:
    # model-00037-of-00131.safetensors -> 37
    return int(shard_file.split("-")[1])


def build_dependency_dag(tmap: dict, include_mtp: bool = False) -> tuple[list[dict], dict[str, set[str]]]:
    """
    Returns (tasks, shard_consumers) where:
      - tasks is an ordered list of {"id": ..., "kind": ..., "shards": [...], ...}
      - shard_consumers maps shard_filename -> set of task_ids that read it.
    """
    ple_shards: set[str] = set()
    global_shards: set[str] = set()
    layer_shards: dict[int, set[str]] = {}
    mtp_shards: set[str] = set()

    global_keys = {
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    }

    for name, info in tmap.items():
        sh = info["shard"]
        if name in global_keys:
            global_shards.add(sh)
        elif name.startswith("model.language_model.layers."):
            parts = name.split(".")
            li = int(parts[3])
            if "ngram_embedding" in name:
                ple_shards.add(sh)
            else:
                layer_shards.setdefault(li, set()).add(sh)
        elif include_mtp and name.startswith("mtp."):
            mtp_shards.add(sh)

    tasks: list[dict] = []
    # Order tasks to minimize live raw shards:
    #   1) layer_0, layer_1 (shares shard 5 & 37 with PLE, shard 3 with layer_0, shard 1 with globals)
    #   2) ple (deletes 31 pure-PLE shards 6..36 as soon as done; keeps shard 37 for layer_10 / mtp!)
    #   3) layers 2..47 in ascending order
    #   4) globals (shards 1, 130, 131)
    #   5) optional mtp
    if 0 in layer_shards:
        tasks.append({"id": "layer_0", "kind": "layer", "layer": 0, "shards": sorted(layer_shards[0], key=shard_num)})
    if 1 in layer_shards:
        tasks.append({"id": "layer_1", "kind": "layer", "layer": 1, "shards": sorted(layer_shards[1], key=shard_num)})
    if ple_shards:
        tasks.append({"id": "ple", "kind": "ple", "shards": sorted(ple_shards, key=shard_num)})
    for li in sorted(layer_shards):
        if li in (0, 1):
            continue
        tasks.append({"id": f"layer_{li}", "kind": "layer", "layer": li, "shards": sorted(layer_shards[li], key=shard_num)})
    if global_shards:
        tasks.append({"id": "globals", "kind": "globals", "shards": sorted(global_shards, key=shard_num)})
    if include_mtp and mtp_shards:
        tasks.append({"id": "mtp", "kind": "mtp", "shards": sorted(mtp_shards, key=shard_num)})

    shard_consumers: dict[str, set[str]] = {}
    for t in tasks:
        for sh in t["shards"]:
            shard_consumers.setdefault(sh, set()).add(t["id"])
    return tasks, shard_consumers


def simulate_dag(tasks: list[dict], shard_consumers: dict[str, set[str]]) -> dict:
    """Dry-run refcount simulator proving zero premature deletions and zero re-downloads."""
    remaining = {sh: set(consumers) for sh, consumers in shard_consumers.items()}
    downloaded: set[str] = set()
    deleted: set[str] = set()
    redownloads: list[str] = []
    peak_live = 0
    history: list[dict] = []

    for t in tasks:
        for sh in t["shards"]:
            if sh in deleted:
                redownloads.append(f"{t['id']} needed deleted shard {sh}")
            downloaded.add(sh)
        live_now = len(downloaded - deleted)
        peak_live = max(peak_live, live_now)
        freed_here = []
        for sh in t["shards"]:
            remaining[sh].discard(t["id"])
            if not remaining[sh] and sh not in deleted:
                deleted.add(sh)
                freed_here.append(sh)
        history.append({"task": t["id"], "live_shards": live_now, "freed": freed_here})

    leaked = [sh for sh, rem in remaining.items() if rem]
    return {
        "tasks": len(tasks),
        "unique_shards": len(shard_consumers),
        "redownloads": redownloads,
        "leaked_shards": leaked,
        "peak_live_shards": peak_live,
        "deleted_shards": len(deleted),
        "history": history,
    }


def fetch_lfs_oids() -> dict[str, str]:
    headers = {"User-Agent": "taylormade-m4"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(TREE_URL, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    oids = {}
    for it in items:
        p = it.get("path", "")
        if p.endswith(".safetensors") and "lfs" in it and "oid" in it["lfs"]:
            oids[p] = it["lfs"]["oid"]
    return oids


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_shard(shard: str, raw_dir: Path, expected_sha256: str | None) -> Path:
    dst = raw_dir / shard
    if dst.exists():
        if expected_sha256:
            got = sha256_file(dst)
            if got == expected_sha256:
                return dst
            print(f"[orch] WARN: {shard} hash mismatch ({got} != {expected_sha256}), re-downloading")
            dst.unlink()
        else:
            return dst

    tmp = raw_dir / (shard + ".part")
    url = f"{BASE_URL}/{shard}"
    print(f"[orch] downloading {shard} ...")
    cmd = ["curl.exe", "-fL", "--retry", "3", "-C", "-", "--user-agent", "taylormade-m4"]
    # The token was already in the environment and simply never sent. Anonymous requests
    # get a public CDN grant, so this is not required for access, but authenticated
    # requests measured faster and are not subject to anonymous rate limits.
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    cmd += ["-o", str(tmp), url]
    subprocess.run(cmd, check=True)
    if expected_sha256:
        got = sha256_file(tmp)
        if got != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch on {shard}: {got} != {expected_sha256}")
    tmp.replace(dst)
    return dst


def run_self_test(map_path: Path) -> int:
    if not map_path.exists():
        print(f"[self-test] FAIL: {map_path} missing")
        return 1
    tmap = json.loads(map_path.read_text(encoding="utf-8"))

    tasks, consumers = build_dependency_dag(tmap, include_mtp=False)
    sim = simulate_dag(tasks, consumers)

    l1 = next(t for t in tasks if t["id"] == "layer_1")
    l1_nums = [shard_num(s) for s in l1["shards"]]
    s37_file = "model-00037-of-00131.safetensors"
    s3_file = "model-00003-of-00131.safetensors"
    s1_file = "model-00001-of-00131.safetensors"

    checks = [
        (l1_nums == [3, 4, 5, 37], f"Layer 1 shards == [3, 4, 5, 37], got {l1_nums}"),
        (consumers[s37_file] == {"layer_1", "ple", "layer_10"},
         f"Shard 37 consumers == {{layer_1, ple, layer_10}}, got {sorted(consumers[s37_file])}"),
        (consumers[s3_file] == {"layer_0", "layer_1"},
         f"Shard 3 consumers == {{layer_0, layer_1}}, got {sorted(consumers[s3_file])}"),
        (consumers[s1_file] == {"layer_0", "globals"},
         f"Shard 1 consumers == {{layer_0, globals}}, got {sorted(consumers[s1_file])}"),
        (len(sim["redownloads"]) == 0, f"Zero re-downloads in DAG: {sim['redownloads']}"),
        (len(sim["leaked_shards"]) == 0, f"Zero leaked refcounts: {sim['leaked_shards']}"),
        (sim["deleted_shards"] == sim["unique_shards"],
         f"All {sim['unique_shards']} touched shards cleanly retired"),
    ]

    # Also test with --include-mtp
    tasks_m, consumers_m = build_dependency_dag(tmap, include_mtp=True)
    sim_m = simulate_dag(tasks_m, consumers_m)
    checks.append(
        ("mtp" in consumers_m[s37_file] and len(sim_m["redownloads"]) == 0,
         f"Shard 37 includes mtp when enabled; 0 re-downloads (peak live {sim_m['peak_live_shards']} shards)")
    )

    ok = True
    for cond, msg in checks:
        print(f"[self-test] {'ok  ' if cond else 'FAIL'}: {msg}")
        ok = ok and cond

    print(f"[self-test] peak live shards (no-mtp / with-mtp): {sim['peak_live_shards']} / {sim_m['peak_live_shards']}")
    print(f"[self-test] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=Path, default=DEFAULT_MAP)
    ap.add_argument("--headers-dir", type=Path, default=DEFAULT_HEADERS)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    ap.add_argument("--store-dir", type=Path, default=Path(r"D:\taylormade_m4\store"))
    ap.add_argument("--stripe-dir", type=Path, default=None, help="Optional second drive store dir (e.g. C:\\taylormade_m4\\store)")
    ap.add_argument("--expert-quant", choices=["hot", "cold"], default="hot")
    ap.add_argument("--cold-after", type=int, default=None, help="Pack experts >= N as cold_expert_quant (D1 mixed)")
    ap.add_argument("--include-mtp", action="store_true")
    ap.add_argument("--no-delete", action="store_true")
    ap.add_argument("--layers", type=str, default=None,
                    help="Restrict to a layer range A-B (for splitting work across machines)")
    ap.add_argument("--with-ple", action="store_true",
                    help="Include the PLE table task when --layers is used")
    ap.add_argument("--with-globals", action="store_true",
                    help="Include the globals task when --layers is used")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.map)

    tmap = json.loads(args.map.read_text(encoding="utf-8"))
    tasks, consumers = build_dependency_dag(tmap, include_mtp=args.include_mtp)

    # Optional work split: one machine takes a layer range, another takes the rest.
    # Shards are quant-agnostic, so a split must be by layer (or shard) range, never by
    # quant -- both quants are packed from the same BF16 shards.
    if args.layers:
        lo_s, hi_s = args.layers.split("-")
        lo, hi = int(lo_s), int(hi_s)
        kept = []
        for t in tasks:
            if t["kind"] == "layer" and lo <= t["layer"] <= hi:
                kept.append(t)
            elif t["kind"] == "ple" and args.with_ple:
                kept.append(t)
            elif t["kind"] == "globals" and args.with_globals:
                kept.append(t)
            elif t["kind"] == "mtp" and args.include_mtp:
                kept.append(t)
        dropped = len(tasks) - len(kept)
        tasks = kept
        consumers = {}
        for t in tasks:
            for sh in t["shards"]:
                consumers.setdefault(sh, set()).add(t["id"])
        print(f"[split] layers {lo}-{hi}: kept {len(tasks)} task(s), dropped {dropped}, "
              f"{len(consumers)} shard(s)")

    sim = simulate_dag(tasks, consumers)

    if args.plan or not args.run:
        print(f"[plan] tasks={sim['tasks']}, unique_shards={sim['unique_shards']}, peak_live_shards={sim['peak_live_shards']}")
        for h in sim["history"][:10]:
            print(f"  {h['task']:10s} live={h['live_shards']:2d} freed={h['freed']}")
        print("  ...")
        for h in sim["history"][-5:]:
            print(f"  {h['task']:10s} live={h['live_shards']:2d} freed={h['freed']}")
        if not args.run:
            return 0

    args.store_dir.mkdir(parents=True, exist_ok=True)
    if args.stripe_dir:
        args.stripe_dir.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    state_file = args.store_dir / "build_state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {"done": []}
    done = set(state["done"])
    oids = fetch_lfs_oids()

    # Pre-seed remaining refcounts excluding already-done tasks.
    remaining = {sh: set(cs) - done for sh, cs in consumers.items()}

    for t in tasks:
        tid = t["id"]
        if tid in done:
            print(f"[orch] skip {tid} (already done)")
            continue
        if t["kind"] == "mtp":
            print("[orch] mtp packing not wired yet; skipping mtp task")
            continue

        for sh in t["shards"]:
            ensure_shard(sh, args.raw_dir, oids.get(sh))

        if t["kind"] == "layer":
            li = t["layer"]
            out_dir = args.stripe_dir if (args.stripe_dir and (li % 2 == 1)) else args.store_dir
            out_path = out_dir / f"layer{li}.n22"
            cmd = [
                "build/n22_pack_layer.exe",
                str(args.spec),
                str(li),
                str(args.raw_dir),
                str(args.headers_dir),
                str(out_path),
                "--complete",
                "--map",
                str(args.map),
                "--expert-quant",
                args.expert_quant,
            ]
            if args.cold_after is not None:
                cmd += ["--cold-after", str(args.cold_after)]
            subprocess.run(cmd, check=True)
        elif t["kind"] == "ple":
            out_path = args.store_dir / "ple.pler"
            cmd = [
                "build/n22_pack_ple.exe",
                str(args.map),
                str(args.raw_dir),
                str(out_path),
                "--expect-rows",
                "320001536",
            ]
            subprocess.run(cmd, check=True)
        elif t["kind"] == "globals":
            out_path = args.store_dir / "globals.n22"
            cmd = [
                "build/n22_pack_globals.exe",
                str(args.spec),
                str(args.raw_dir),
                str(args.map),
                str(out_path),
                "--complete",
            ]
            subprocess.run(cmd, check=True)

        done.add(tid)
        state["done"] = sorted(done)
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

        if not args.no_delete:
            for sh in t["shards"]:
                remaining[sh].discard(tid)
                if not remaining[sh]:
                    p = args.raw_dir / sh
                    if p.exists():
                        p.unlink()
                        print(f"[orch] retired shard {sh} (0 consumers left)")

    print("[orch] ALL SCHEDULED TASKS COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
