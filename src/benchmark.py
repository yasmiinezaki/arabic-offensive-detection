"""Step 10: CPU latency, peak memory and size. Run ALL models on the same machine."""
import os
import platform
import statistics
import time

import psutil
import torch


def model_size(model: torch.nn.Module, path: str | None = None) -> dict:
    params = sum(p.numel() for p in model.parameters())
    size_mb = os.path.getsize(path) / 1e6 if path else None
    return {"parameters": params, "file_mb": size_mb}


@torch.inference_mode()
def cpu_latency(predict_one, tweets, warmup: int = 50, n: int = 1000) -> dict:
    """predict_one(text) -> label. Batch size 1, the real-time case."""
    torch.set_num_threads(1)
    for t in tweets[:warmup]:
        predict_one(t)
    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    times = []
    for t in tweets[:n]:
        start = time.perf_counter()
        predict_one(t)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {
        "median_ms": statistics.median(times),
        "p95_ms": times[int(0.95 * len(times)) - 1],
        "rss_mb": proc.memory_info().rss / 1e6,
        "rss_increase_mb": (proc.memory_info().rss - rss_before) / 1e6,
    }


def machine_info() -> str:
    return (f"{platform.platform()} | {platform.processor()} | "
            f"{psutil.cpu_count(logical=False)} cores | "
            f"{psutil.virtual_memory().total / 1e9:.1f} GB RAM | torch {torch.__version__}")


if __name__ == "__main__":
    print(machine_info())
    # TODO: load each trained model, wrap it in predict_one, run cpu_latency on the
    # OSACT 2022 test tweets, and write results/tables/efficiency.csv + machine.txt
