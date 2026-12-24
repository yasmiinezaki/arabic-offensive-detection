import glob
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import torch
import yaml
from IPython.display import display

from disguise import TRAIN_TRICKS, disguise
from recognizer import Recognizer, words_of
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


# Find the 3 clean models of the first notebook (in results/checkpoints/ or, on Kaggle, in the inputs, zipped or not)
# and save them as shared_osact5_<model>_full_seed<seed>.pt, the name the other scripts expect.
# Returns their paths in seed order
def bring_clean_models(model):
    # names with or without "shared_" in front
    needed = []
    for seed in SEEDS:
        needed.append(f"osact5_{model}_full_seed{seed}")
    os.makedirs("results/checkpoints", exist_ok=True)
    os.makedirs("results/runs", exist_ok=True)

    found = glob.glob("results/checkpoints/*.pt")
    # on Kaggle the flow-1 models come as an input dataset, zipped or not
    if ON_KAGGLE:
        for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
            zipfile.ZipFile(z).extractall(f"/kaggle/working/flow1/{Path(z).stem}")
        found += glob.glob("/kaggle/input/**/*.pt", recursive=True)
        found += glob.glob("/kaggle/working/flow1/**/*.pt", recursive=True)

    clean = {}
    for pt in sorted(found):
        name = Path(pt).stem
        # not one of the clean runs of this model
        if name.removeprefix("shared_") not in needed:
            continue
        saved = torch.load(pt, weights_only=False, map_location="cpu")
        # e.g. the prelim runs
        if saved.cfg.get("recipe", "shared") != "shared":
            continue
        saved.cfg["recipe"] = "shared"
        target = checkpoint(model, saved.cfg["seed"])
        # copy it only when it is not already at the right place
        if os.path.abspath(pt) != os.path.abspath(target):
            torch.save(saved, target)
        clean[saved.cfg["seed"]] = target
        # its run file too, if it came with it
        run_file = f"results/runs/{Path(target).stem}.json"
        for js in glob.glob(f"{Path(pt).parent.parent}/**/{name}.json", recursive=True):
            if os.path.abspath(js) != os.path.abspath(run_file):
                shutil.copy(js, run_file)

    # seed -> path becomes a list of paths in seed order
    paths = []
    for seed in sorted(clean):
        paths.append(clean[seed])
    print("Clean models:", paths)
    return paths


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


# Share (%) of the words (3+ letters) that the recogniser gives back as the original.
# seen = the tweets it gets; only_disguised=True counts the disguised words, False the words left clean
def share_repaired(recognizer, raw, seen, backoff, keep_real, only_disguised):
    fixed_tweets = recognizer.correct(seen, backoff, keep_real)
    good = 0
    total = 0
    for i in range(len(raw)):
        original = words_of(raw[i])
        given = words_of(seen[i])
        fixed = words_of(fixed_tweets[i])
        # a trick can change the number of words; such tweets cannot be compared word by word
        if not len(original) == len(given) == len(fixed):
            continue
        for j in range(len(original)):
            was_disguised = original[j] != given[j]
            # only the words asked for (disguised or not), of 3+ letters
            if was_disguised != only_disguised or len(original[j]) < 3:
                continue
            total += 1
            if fixed[j] == original[j]:
                good += 1
    return round(100 * good / total, 1)


# The recogniser on its own, on the OSACT 2022 test with `share` of the words disguised.
# One row per repair option: the clean words it breaks and, per trick, the disguised words it repairs.
# options: {name: (backoff, keep_real)}
def recogniser_table(path, options, tricks=("lookalike", "symbol", "swap"), share=0.5):
    recognizer = Recognizer.load(path)
    raw = pd.read_csv("data/processed/osact5_test.csv")["raw"].fillna("").astype(str).tolist()
    disguised = {}
    for trick in tricks:
        disguised[trick] = disguise(raw, trick, share)[0]

    rows = []
    for name, (backoff, keep_real) in options.items():
        # on clean tweets, every word that does not come out the same was broken by the recogniser
        kept = share_repaired(recognizer, raw, raw, backoff, keep_real, False)
        row = {"option": name, "clean words broken %": round(100 - kept, 1)}
        for trick in tricks:
            row[f"{trick} repaired %"] = share_repaired(recognizer, raw, disguised[trick], backoff, keep_real, True)
        rows.append(row)
    return pd.DataFrame(rows).set_index("option")


# Vocabulary numbers, confusion matrix and training curve of one clean run
def show_training(model, seed=1):
    name = Path(checkpoint(model, seed)).stem
    with open(f"results/runs/{name}.json", encoding="utf-8") as f:
        details = json.load(f)
    print("Vocabulary / unknown words:", details["model_info"])
    print(f"Confusion matrix (OSACT 2022 test, seed {seed}):", details["scores"]["test"]["confusion_matrix"])
    pd.DataFrame(details["epochs"]).plot(x="epoch", y=["train_loss", "dev_macro_f1"], marker="o",
                                         title=f"Training curve (seed {seed})")


# The robustness.py rows of these models, with the share of offensive tweets caught and of normal tweets flagged.
# Both come from the saved predictions: the mean of the 0/1 predictions = share predicted offensive
def caught_and_alarms(table, folder, label, paths):
    runs = []
    for p in paths:
        runs.append(Path(p).stem)
    t = pd.read_csv(table)
    t = t[t["run"].isin(runs)].copy()
    caught = []
    alarm = []
    for r in t.itertuples():
        predictions = pd.read_csv(f"{folder}/{r.run}__{r.test_set}.csv")
        # the predictions of this trick and share
        column = predictions[f"{r.trick}_{float(r.share)}"]
        caught.append(column[predictions["label"] == 1].mean())
        alarm.append(column[predictions["label"] == 0].mean())
    t["caught"] = caught
    t["false_alarm"] = alarm
    t["recogniser"] = label
    return t


# The models without and with each recogniser option, mean of the seeds: a table of macro-F1, caught and
# false alarms, then a bar plot of macro-F1 on the OSACT 2022 test at 50% disguised.
# variants: {label: (robustness table, its predictions folder)}
def compare_recogniser(paths, variants, title):
    parts = []
    for label, (table, folder) in variants.items():
        parts.append(caught_and_alarms(table, folder, label, paths))
    both = pd.concat(parts)
    columns = ["macro_f1", "caught", "false_alarm"]
    table = both.groupby(["test_set", "trick", "share", "recogniser"])[columns].mean().round(3)
    display(table.unstack("recogniser"))

    # share 0 gives the "none" bar, the clean score
    plot = both[(both["test_set"] == "osact5") & both["share"].isin([0.0, 0.5])]
    plot.pivot_table(index="trick", columns="recogniser", values="macro_f1").plot.bar(
        ylabel="macro-F1", ylim=(0.5, 0.85), title=title)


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
