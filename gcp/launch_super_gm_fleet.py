"""Turnkey GCP Spot fleet planner & launcher for scaling to the full Super-GM dataset (v2).

Generates exact gcloud commands (or executes them with --execute once `gcloud auth login` is active)
to extract 2M-10M elite OTB positions using:
  - GPU Spot workers (g2-standard-4 / NVIDIA L4): DSC-150M + Leela Chess Zero (Lc0, 600 nodes)
  - CPU Spot workers (c3-highcpu-44): Stockfish 19 (d6 + 750k nodes MultiPV=5 + top-k DSC candidates + 2-ply Expectimax)
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass


@dataclass
class FleetSpec:
    project: str
    region: str
    zone: str
    bucket: str
    n_positions: int
    n_gpu_workers: int
    n_cpu_workers: int
    gpu_machine: str = "g2-standard-4"
    cpu_machine: str = "c3-highcpu-44"


def estimate_cost(spec: FleetSpec) -> dict[str, float]:
    # Conservative GCP Spot estimates (us-west1 / us-central1)
    # DSC-150M + Lc0 600n on L4: ~18-25 pos/s per L4
    gpu_hours = spec.n_positions / (20.0 * 3600.0)
    # Stockfish 19 750k nodes MultiPV=5 + top human cands: ~1.5 core-sec/pos
    cpu_core_hours = (spec.n_positions * 1.5) / 3600.0
    cpu_vm_hours = cpu_core_hours / 44.0

    gpu_spot_rate = 0.28  # $/hr per g2-standard-4 Spot (L4)
    cpu_spot_rate = 0.45  # $/hr per c3-highcpu-44 Spot (44 vCPU)

    gpu_cost = gpu_hours * gpu_spot_rate
    cpu_cost = cpu_vm_hours * cpu_spot_rate
    wall_gpu_hr = gpu_hours / max(1, spec.n_gpu_workers)
    wall_cpu_hr = cpu_vm_hours / max(1, spec.n_cpu_workers)

    return {
        "gpu_vm_hours": round(gpu_hours, 2),
        "cpu_vm_hours": round(cpu_vm_hours, 2),
        "wall_time_gpu_min": round(wall_gpu_hr * 60.0, 1),
        "wall_time_cpu_min": round(wall_cpu_hr * 60.0, 1),
        "est_gpu_cost_usd": round(gpu_cost, 2),
        "est_cpu_cost_usd": round(cpu_cost, 2),
        "est_total_usd": round(gpu_cost + cpu_cost, 2),
    }


def build_commands(spec: FleetSpec) -> list[str]:
    cmds = [
        f"gcloud storage buckets create {spec.bucket} --project={spec.project} --location={spec.region} || true",
        (
            f"gcloud compute instance-templates create heb-gpu-worker "
            f"--project={spec.project} --machine-type={spec.gpu_machine} "
            f"--accelerator=type=nvidia-l4,count=1 --maintenance-policy=TERMINATE "
            f"--provisioning-model=SPOT --instance-termination-action=DELETE "
            f"--image-family=pytorch-latest-gpu --image-project=deeplearning-platform-release "
            f"--boot-disk-size=100GB --scopes=storage-full"
        ),
        (
            f"gcloud compute instance-templates create heb-cpu-worker "
            f"--project={spec.project} --machine-type={spec.cpu_machine} "
            f"--provisioning-model=SPOT --instance-termination-action=DELETE "
            f"--image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud "
            f"--boot-disk-size=50GB --scopes=storage-full"
        ),
        (
            f"gcloud compute instance-groups managed create heb-gpu-mig "
            f"--project={spec.project} --zone={spec.zone} --template=heb-gpu-worker --size={spec.n_gpu_workers}"
        ),
        (
            f"gcloud compute instance-groups managed create heb-cpu-mig "
            f"--project={spec.project} --zone={spec.zone} --template=heb-cpu-worker --size={spec.n_cpu_workers}"
        ),
    ]
    return cmds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="claudetests-482301")
    parser.add_argument("--region", default="us-west1")
    parser.add_argument("--zone", default="us-west1-b")
    parser.add_argument("--bucket", default="gs://claudetests-482301-human-eval-bar")
    parser.add_argument("--positions", type=int, default=2_000_000)
    parser.add_argument("--gpu-workers", type=int, default=24)
    parser.add_argument("--cpu-workers", type=int, default=32)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    spec = FleetSpec(
        project=args.project,
        region=args.region,
        zone=args.zone,
        bucket=args.bucket,
        n_positions=args.positions,
        n_gpu_workers=args.gpu_workers,
        n_cpu_workers=args.cpu_workers,
    )
    est = estimate_cost(spec)
    print("Super-GM GCP Fleet Plan:")
    print(json.dumps({"spec": asdict(spec), "estimate": est}, indent=2))
    cmds = build_commands(spec)
    print("\nCommands:")
    for c in cmds:
        print(" ", c)
    if args.execute:
        for c in cmds:
            subprocess.run(c, shell=True, check=True)


if __name__ == "__main__":
    main()
