import glob
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

RESULTS = Path("results")
PREDICTIONS = RESULTS / "predictions"  # robustness.py writes here, gap_analysis.py and recovery.py read


# Read the shared settings (configs/base.yaml), put the model's own settings on top,
# then the command-line values that were given (None = not given on the command line)
def load_config(path, overrides):
    with open("configs/base.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(path, encoding="utf-8") as f:
        cfg.update(yaml.safe_load(f))
    # only the values given on the command line replace the config ones
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    return cfg


# Same seed -> same result. cuDNN is also told to use only deterministic algorithms,
# otherwise GPU runs with the same seed can still differ a little
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# "cuda" when there is a GPU, otherwise "cpu"
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# Name of a run: <recipe>_<dataset>_<model>_<train_size>_seed<seed>, e.g. shared_osact5_gru_full_seed1
# recipe can be given to name a new version of the same model (e.g. finetuned)
def make_run_name(cfg, recipe=None):
    # without a recipe the one of the config is used
    if recipe is None:
        recipe = cfg["recipe"]
    return f"{recipe}_{cfg['dataset']}_{cfg['model']}_{cfg['train_size']}_seed{cfg['seed']}"


# Windows terminals don't expand wildcards like *.pt, so we expand them here
def find_files(patterns):
    # a set, so a file matched by two patterns is listed once
    paths = set()
    for pattern in patterns:
        paths.update(glob.glob(pattern))
    return sorted(paths)


# Save the details of a run in results/runs/<name>.json and the model in results/checkpoints/<name>.pt
def save_run(name, details, model):
    for folder in ("runs", "checkpoints"):
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "runs" / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    model.save(RESULTS / "checkpoints" / f"{name}.pt")


# Add rows at the end of a csv table (the header is written only when the file is new)
def append_rows(table, rows):
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table, mode="a", header=not table.exists(), index=False)
