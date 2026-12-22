"""Step 10: CPU latency, memory, size and GPU throughput of saved models.
Run ALL models on the same machine.

Example:
  python src/benchmark.py results/checkpoints/shared_osact5_*_full_seed1.pt

For each checkpoint (each in a fresh Python process, so memory numbers don't mix):
  - median_ms / p95_ms: CPU time per tweet at batch size 1 (the real-time case), from the RAW
    tweet text: cleaning (normalise) + encoding + model. --threads CPU threads (default 1).
  - load_ram_mb:  extra process memory after loading the model
  - peak_ram_mb:  highest process memory during loading + prediction, minus memory before loading
  - gpu_tweets_per_s: tweets per second at batch size 64 on the GPU (empty without a GPU)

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
import threading
import time
from pathlib import Path

import pandas as pd
import psutil
import torch

from DataHandling.preprocess import normalise
from models.base import BaseModel


def machine_info():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    return (f"{platform.platform()} | {platform.processor()} | "
            f"{psutil.cpu_count(logical=False)} cores | "
            f"{psutil.virtual_memory().total / 1e9:.1f} GB RAM | {gpu} | torch {torch.__version__}")


class PeakMemory:
    """Samples this process's memory (RSS) every 5 ms in a background thread and keeps the highest."""

    def __init__(self):
        self.proc, self.peak, self._stop = psutil.Process(), 0, threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.005)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


def gpu_throughput(model, tweets, batch_size=64, rounds=3):
    """Tweets per second on the GPU at batch size 64 (cleaning not included)."""
    if not torch.cuda.is_available():
        return None
    model.to("cuda")
    texts = [normalise(t) for t in tweets]
    model.predict(texts[:batch_size], batch_size)  # warm-up
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(rounds):
        model.predict(texts, batch_size)
    torch.cuda.synchronize()
    speed = rounds * len(texts) / (time.perf_counter() - start)
    model.to_cpu()
    return round(speed, 1)


def benchmark(path, tweets, warmup=50):
    proc = psutil.Process()
    ram_before = proc.memory_info().rss
    with PeakMemory() as peak:
        model = BaseModel.load(path)                      # loaded on CPU
        ram_loaded = proc.memory_info().rss
        for t in tweets[:warmup]:
            model.predict([normalise(t)])
        times = []
        for t in tweets:                                  # one raw tweet at a time = real-time case
            start = time.perf_counter()
            model.predict([normalise(t)])
            times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {
        "checkpoint": Path(path).stem, "model": model.cfg["model"],
        "parameters": model.num_parameters(),
        "file_mb": round(os.path.getsize(path) / 1e6, 1),
        "load_ram_mb": round((ram_loaded - ram_before) / 1e6, 1),
        "peak_ram_mb": round((peak.peak - ram_before) / 1e6, 1),
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(times[int(0.95 * len(times)) - 1], 3),
        "tweets": len(times),
        "gpu_tweets_per_s": gpu_throughput(model, tweets),
    }


def load_tweets(dataset, n):
    df = pd.read_csv(f"data/processed/{dataset}_test.csv")
    column = "raw" if "raw" in df else "tweet"  # older processed files have no raw column
    return df[column].fillna("").astype(str).tolist()[:n]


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
        print(json.dumps(benchmark(args.checkpoints[0], load_tweets(args.dataset, args.n))))
        return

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
