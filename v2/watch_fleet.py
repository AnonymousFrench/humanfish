"""Inspect GPU & CPU fleet coverage and optionally auto-replace any preempted GPU shards."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time


def list_shards(prefix: str) -> set[int]:
    r = subprocess.run(["gcloud", "storage", "ls", prefix], capture_output=True, text=True)
    return {int(m.group(1)) for m in re.finditer(r"shard_(\d+)\.parquet", r.stdout)}


def list_vms() -> list[dict]:
    r = subprocess.run(
        ["gcloud", "compute", "instances", "list", "--filter=labels.project=human-eval-bar", "--format=json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(r.stdout or "[]")


def get_vm_shards(vm: dict) -> list[int]:
    for item in vm.get("metadata", {}).get("items", []):
        if item.get("key") == "shards":
            return [int(x) for x in item["value"].replace("_", ",").split(",") if x.strip()]
    return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto-replace-gpu", action="store_true")
    args = parser.parse_args()

    gpu_done = list_shards("gs://claudetests-482301-human-eval-bar/v2/gpu_done/")
    full_done = list_shards("gs://claudetests-482301-human-eval-bar/v2/full_done/")
    vms = list_vms()

    active_gpu = [v for v in vms if v["name"].startswith("heb-gpu-") and v["status"] in ("RUNNING", "STAGING", "PROVISIONING")]
    active_cpu = [v for v in vms if v["name"].startswith("heb-cpu-") and v["status"] in ("RUNNING", "STAGING", "PROVISIONING")]
    stopped = [(v["name"], v["zone"].rsplit("/", 1)[-1], v["status"]) for v in vms if v["status"] not in ("RUNNING", "STAGING", "PROVISIONING")]

    covered_gpu = set(gpu_done)
    for v in active_gpu:
        covered_gpu.update(get_vm_shards(v))
    uncovered_gpu = sorted(set(range(64)) - covered_gpu)

    covered_cpu = set(full_done)
    for v in active_cpu:
        covered_cpu.update(get_vm_shards(v))
    uncovered_cpu = sorted(set(range(64)) - covered_cpu)

    print(f"GPU done: {len(gpu_done)}/64 | Full done: {len(full_done)}/64")
    print(f"Active VMs -> GPU: {len(active_gpu)}, CPU: {len(active_cpu)}, Stopped: {len(stopped)}")
    if uncovered_gpu:
        print(f"Uncovered GPU shards ({len(uncovered_gpu)}): {uncovered_gpu}")
    if args.auto_replace_gpu and uncovered_gpu:
        # Pair up uncovered shards (2 per L4) and relaunch
        ts = int(time.time()) % 10000
        procs = []
        for idx in range(0, len(uncovered_gpu), 2):
            pair = uncovered_gpu[idx : idx + 2]
            s_arg = "_".join(str(x) for x in pair)
            name = f"heb-gpu-x{ts}-{idx//2}"
            p = subprocess.Popen(
                ["/home/pmux/human-eval-bar/v2/create_gpu_vm.sh", name, s_arg, str(idx)]
            )
            procs.append(p)
        for p in procs:
            p.wait()


if __name__ == "__main__":
    main()
