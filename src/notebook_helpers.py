import json
import os
import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import yaml
from IPython.display import display

from disguise import TRAIN_TRICKS
from utils import load_config

ON_KAGGLE = os.path.exists("/kaggle")
ARAVEC_URL = "https://bakrianoo.ewr1.vultrobjects.com/aravec/full_uni_cbow_300_twitter.zip"
SEEDS = (1, 2, 3)


# Run one of our scripts (src/<script>) and print its output in the notebook while it runs.
# Raises an error if the script fails, so the following cells don't run on missing results
def run_script(script, *args):
    command = [sys.executable, f"src/{script}"]
    for a in args:
        command.append(str(a))
    # utf-8 for the Arabic text, unbuffered so every line shows up as soon as it is printed
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", env=env)
    for line in process.stdout:
        print(line, end="")
    # a script that fails returns a code other than 0
    if process.wait() != 0:
        raise RuntimeError(f"{script} failed: the real error is in the output just above")


# Saved model of one run, e.g. checkpoint("cnn_bilstm", 1) -> results/checkpoints/shared_osact5_cnn_bilstm_full_seed1.pt
def checkpoint(model, seed, recipe="shared"):
    return f"results/checkpoints/{recipe}_osact5_{model}_full_seed{seed}.pt"


# Download and clean the datasets (only if they are not there yet; delete data/processed/*.csv to rebuild them)
def prepare_data():
    if not os.path.exists("data/processed/osact5_train.csv"):
        run_script("DataHandling/data_prep.py")
    return pd.read_csv("data/processed/osact5_train.csv").head()


# Download AraVec (Twitter CBOW 300 unigram, about 1 GB zipped) once, to the embedding_path of the config
def download_aravec(config):
    path = load_config(config, {})["embedding_path"]
    # nothing to do when the model is already unpacked
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # a zip left from an earlier try is used again
        if not os.path.exists("aravec.zip"):
            urllib.request.urlretrieve(ARAVEC_URL, "aravec.zip")
        with zipfile.ZipFile("aravec.zip") as z:
            z.extractall(os.path.dirname(path))
        os.remove("aravec.zip")
    print("AraVec model:", path)
    return path


# The settings the runs will use: configs/base.yaml with the model's own config on top
def show_settings(config):
    return pd.Series(load_config(config, {}), name="value").to_frame()


# The tries of tune.py for this model (the latest one of each setting), best val macro-F1 first.
# The sort is stable, so on a tie the setting tried first comes first
def tuning_results(model, params):
    if not os.path.exists("results/tables/tuning.csv"):
        return pd.DataFrame()
    tuning = pd.read_csv("results/tables/tuning.csv")
    # only the clean runs of this model
    tuning = tuning[(tuning["model"] == model) & (tuning["recipe"] == "shared")]
    tuning = tuning.drop_duplicates(params, keep="last")
    return tuning.sort_values("val_macro_f1", ascending=False, kind="stable")


# Try the settings under `tune:` in the config (validation scores only), then write the best one into the config.
# skip_done=True: don't tune again if all tries are already in tuning.csv
def tune_and_pick(config, model, skip_done=False):
    grid = load_config(config, {})["tune"]
    params = list(grid)
    # number of tries = product of the number of values of every setting
    needed = 1
    for values in grid.values():
        needed *= len(values)
    # tune unless skip_done is set and every try is already in the table
    if not skip_done or len(tuning_results(model, params)) < needed:
        run_script("tune.py", "--config", config)

    tuning = tuning_results(model, params)
    best = tuning.iloc[0]
    with open(config, encoding="utf-8") as f:
        text = f.read()
    # replace the value of every tuned setting in the text of the config, so its comments are kept
    for name in params:
        value = f"{float(best[name]):.10f}".rstrip("0")  # 0.00002, not 2e-05 (YAML would read that as text)
        text = re.sub(rf"(?m)^{name}: [\d.e-]+", f"{name}: {value}", text)
    with open(config, "w", encoding="utf-8") as f:
        f.write(text)

    # read the config back to show what was written
    chosen = yaml.safe_load(text)
    final = {}
    for name in params:
        final[name] = chosen[name]
    print("Final settings:", final)
    return tuning


# Final training: one run.py per seed. A seed whose model is already saved is skipped, so nothing is overwritten
# and runs.csv gets no duplicate rows. Returns the paths of the saved models
def train_seeds(config, model, seeds=SEEDS):
    paths = []
    for seed in seeds:
        path = checkpoint(model, seed)
        # never train a seed again when its model is saved
        if os.path.exists(path):
            print("already trained:", path)
        else:
            run_script("run.py", "--config", config, "--seed", seed)
        paths.append(path)
    return paths


# Clean test scores of the seeds: one row per run and test set, then the mean and std per test set
# (in test_set, `test` is OSACT 2022 and `lhsab` the unseen dataset)
def clean_results(model, seeds=SEEDS):
    # run names of the seeds, e.g. shared_osact5_gru_full_seed1
    names = []
    for seed in seeds:
        names.append(Path(checkpoint(model, seed)).stem)
    runs = pd.read_csv("results/tables/runs.csv")
    # a run trained twice keeps only its last rows
    runs = runs[runs["run"].isin(names)].drop_duplicates(["run", "test_set"], keep="last")
    display(runs[["run", "test_set", "macro_f1", "offensive_f1", "accuracy", "train_seconds"]])
    display(runs.groupby("test_set")[["macro_f1", "offensive_f1", "accuracy"]].agg(["mean", "std"]).round(4))


# Vocabulary numbers, confusion matrix and training curve of one clean run
def show_training(model, seed=1):
    name = Path(checkpoint(model, seed)).stem
    with open(f"results/runs/{name}.json", encoding="utf-8") as f:
        details = json.load(f)
    print("Vocabulary / unknown words:", details["model_info"])
    print(f"Confusion matrix (OSACT 2022 test, seed {seed}):", details["scores"]["test"]["confusion_matrix"])
    pd.DataFrame(details["epochs"]).plot(x="epoch", y=["train_loss", "dev_macro_f1"], marker="o",
                                         title=f"Training curve (seed {seed})")


# Flow 3: fine-tune the clean models on disguised OSACT 2020, then the control on clean OSACT 2020.
# Returns the paths of the two groups of new models
def finetune_models(model, clean):
    run_script("finetune.py", *clean)
    run_script("finetune.py", *clean, "--clean")
    finetuned = []
    control = []
    for seed in SEEDS:
        finetuned.append(checkpoint(model, seed, "finetuned"))
        control.append(checkpoint(model, seed, "finetunedclean"))
    return finetuned, control


# The robustness.py rows of these models on one test set, with a `model_version` column = the key of `flows`
# flows: {"clean model": [paths], "disguised fine-tune": [paths], ...}
def flow_rows(flows, test_set="osact4"):
    # run name -> name of its flow
    version_of = {}
    for flow, paths in flows.items():
        for path in paths:
            version_of[Path(path).stem] = flow
    rob = pd.read_csv("results/tables/robustness.csv")
    # only the rows of these models on this test set
    rob = rob[rob["run"].isin(version_of) & (rob["test_set"] == test_set)].copy()
    rob["model_version"] = rob["run"].map(version_of)
    return rob


# Macro-F1 per trick and share, mean and std over the seeds, one pair of columns per model version.
# `seen` = the trick was used in fine-tuning
def flows_table(rows, flows):
    table = rows.pivot_table(index=["trick", "share"], columns="model_version", values="macro_f1",
                             aggfunc=["mean", "std"]).round(4)
    # the columns come as (stat, flow) pairs: name them "<flow> <stat>"
    names = []
    for stat, flow in table.columns:
        names.append(f"{flow} {stat}")
    table.columns = names
    # put the columns in the order of `flows`, the mean and the std of each one next to each other
    order = []
    for flow in flows:
        for stat in ("mean", "std"):
            order.append(f"{flow} {stat}")
    table = table[order].reset_index()
    table.insert(2, "seen", table["trick"].isin(TRAIN_TRICKS))
    return table


# Bar plot of flows_table at 50% of the words changed (and the clean tweets), with the std as error bars
def plot_flows(table, flows, title, ylim):
    plot = table[table["share"].isin([0.0, 0.5])].set_index("trick")
    mean_columns = []
    std_columns = []
    for flow in flows:
        mean_columns.append(f"{flow} mean")
        std_columns.append(f"{flow} std")
    means = plot[mean_columns]
    stds = plot[std_columns]
    means.plot.bar(yerr=stds.values.T, capsize=3, ylim=ylim, ylabel="macro-F1", title=title)


# On Kaggle: pack the files into /kaggle/working/<name>.zip (download it from the Output panel before the
# session ends). Files that don't exist are left out
def zip_results(name, files):
    existing = []
    for f in files:
        if os.path.exists(f):
            existing.append(f)
    files = existing
    # outside Kaggle the files are already on the disk, only list them
    if ON_KAGGLE:
        out = f"/kaggle/working/{name}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for path in files:
                z.write(path)
        print(f"{out}: {os.path.getsize(out) / 1e6:.0f} MB")
    print("\n".join(files))
