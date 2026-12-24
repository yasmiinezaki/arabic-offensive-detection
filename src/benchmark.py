import argparse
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
from utils import find_files

N_TWEETS = 1000  # test tweets timed per model
THREADS = 1      # CPU threads used for the timing


# One line about the machine, saved next to the timings (all models must be timed on the same machine)
def machine_info():
    # name of the GPU, or "no GPU" when there is none
    gpu = "no GPU"
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    return (f"{platform.platform()} | {platform.processor()} | "
            f"{psutil.cpu_count(logical=False)} cores | "
            f"{psutil.virtual_memory().total / 1e9:.1f} GB RAM | {gpu} | torch {torch.__version__}")


# Used with `with`: a background thread reads this process's memory (RSS) every 5 ms and keeps the highest value
class PeakMemory:

    def __init__(self):
        self.proc = psutil.Process()
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    # keep reading the memory until __exit__ asks the thread to stop
    def _watch(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.005)

    # start watching when the `with` block starts
    def __enter__(self):
        self._thread.start()
        return self

    # stop the thread and read the memory one last time
    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


# Tweets per second on the GPU at batch size 64 (cleaning not included). None without a GPU
def gpu_throughput(model, tweets, batch_size=64, rounds=3):
    if not torch.cuda.is_available():
        return None
    model.to("cuda")

    # clean all tweets first, so only the model is timed
    texts = []
    for t in tweets:
        texts.append(normalise(t))

    model.predict(texts[:batch_size], batch_size)  # warm-up
    torch.cuda.synchronize()
    start = time.perf_counter()
    # predict the whole list `rounds` times
    for _ in range(rounds):
        model.predict(texts, batch_size)
    torch.cuda.synchronize()
    speed = rounds * len(texts) / (time.perf_counter() - start)
    return round(speed, 1)


# Time one checkpoint on the CPU, one RAW tweet at a time (the real-time case): cleaning + encoding + model.
# Memory numbers are the extra memory of the process after loading the model, and at its highest
def benchmark(path, tweets, warmup=50):
    proc = psutil.Process()
    ram_before = proc.memory_info().rss
    with PeakMemory() as peak:
        # kept on the CPU: the latency is measured on the CPU, and the GPU would add its own memory
        model = BaseModel.load(path, "cpu")
        ram_loaded = proc.memory_info().rss
        # a few tweets first, they are not timed
        for t in tweets[:warmup]:
            model.predict([normalise(t)])
        # time every tweet on its own, in milliseconds
        times = []
        for t in tweets:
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


# The first n raw test tweets of a dataset
def load_tweets(dataset, n):
    df = pd.read_csv(f"data/processed/{dataset}_test.csv")
    return df["raw"].fillna("").astype(str).tolist()[:n]


# CPU latency, memory, size and GPU throughput of saved models -> results/tables/efficiency.csv and machine.txt.
# Every checkpoint is timed in a new Python process (--one), so the memory numbers of two models don't mix.
#   python src/benchmark.py "results/checkpoints/shared_osact5_*_full_seed1.pt"
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--dataset", default="osact5")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    torch.set_num_threads(THREADS)
    # child process: time one checkpoint and print the result as json
    if args.one:
        print(json.dumps(benchmark(args.checkpoints[0], load_tweets(args.dataset, N_TWEETS))))
        return

    # start one child process per checkpoint and read its json line back
    rows = []
    for path in find_files(args.checkpoints):
        print(f"Timing {path}")
        out = subprocess.run([sys.executable, __file__, path, "--one", "--dataset", args.dataset],
                             capture_output=True, text=True, check=True)
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(f"  {rows[-1]}")

    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "efficiency.csv", index=False)
    (out_dir / "machine.txt").write_text(machine_info() + f" | threads {THREADS}\n")
    print(machine_info())


if __name__ == "__main__":
    main()
