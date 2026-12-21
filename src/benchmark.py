"""Step 10: CPU latency, memory and size of saved models. Run ALL models on the same machine.

Example:
  python src/benchmark.py results/checkpoints/osact5_*_full_seed1.pt

Writes results/tables/efficiency.csv and results/tables/machine.txt
"""
import argparse
import glob
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import psutil
import torch

from models.base import BaseModel


def machine_info():
    return (f"{platform.platform()} | {platform.processor()} | "
            f"{psutil.cpu_count(logical=False)} cores | "
            f"{psutil.virtual_memory().total / 1e9:.1f} GB RAM | torch {torch.__version__}")


def benchmark(path, tweets, warmup=50):
    proc = psutil.Process()
    ram_before = proc.memory_info().rss
    model = BaseModel.load(path)                      # loaded on CPU

    for t in tweets[:warmup]:
        model.predict([t])
    times = []
    for t in tweets:                                  # one tweet at a time = real-time case
        start = time.perf_counter()
        model.predict([t])
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    ram_used = proc.memory_info().rss - ram_before   # model + one prediction, fresh process
    return {
        "checkpoint": Path(path).stem, "model": model.cfg["model"],
        "parameters": model.num_parameters(),
        "file_mb": round(os.path.getsize(path) / 1e6, 1),
        "ram_mb": round(ram_used / 1e6, 1),
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(times[int(0.95 * len(times)) - 1], 3),
        "tweets": len(times),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--dataset", default="osact5")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if args.one:  # child process: time one checkpoint and print the result as JSON
        tweets = pd.read_csv(f"data/processed/{args.dataset}_test.csv")["tweet"].astype(str).tolist()[: args.n]
        print(json.dumps(benchmark(args.checkpoints[0], tweets)))
        return

    # Each model runs in its own fresh Python process so memory numbers don't mix.
    # Expand wildcards here too, because Windows terminals don't do it.
    paths = sorted({p for pattern in args.checkpoints for p in glob.glob(pattern)})
    rows = []
    for path in paths:
        print(f"Timing {path}")
        out = subprocess.run([sys.executable, __file__, path, "--one", "--dataset", args.dataset,
                              "--n", str(args.n), "--threads", str(args.threads)],
                             capture_output=True, text=True, check=True)
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(f"  {rows[-1]}")

    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "efficiency.csv", index=False)
    (out_dir / "machine.txt").write_text(machine_info() + f" | threads {args.threads}\n")
    print(machine_info())


if __name__ == "__main__":
    main()
