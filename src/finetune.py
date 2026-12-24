import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from DataHandling.DataLoaders import check_preprocessing, load_splits, recipe_name
from DataHandling.preprocess import normalise
from disguise import TRAIN_SEEDS, TRAIN_SHARES, TRAIN_TRICKS, disguise_for_training
from metrics import compute
from models.base import BaseModel
import trainer
from utils import RESULTS, find_files, make_run_name, save_run, set_seed

FINETUNE_DATA = "osact4"  # OSACT 2020: tweets the clean models never saw

# Teacher-student (--teacher), Hinton et al. 2015: loss = DISTILL_ALPHA * (loss vs the true label)
# + (1 - DISTILL_ALPHA) * (distance to the teacher's scores, both softened by DISTILL_TEMPERATURE)
DISTILL_ALPHA = 0.5
DISTILL_TEMPERATURE = 2.0


# OSACT 2020 train and val with a `text` column: what the model is fine-tuned on.
# disguised=True: one disguised copy of every tweet; False (the control): the clean tweets
def finetune_splits(disguised):
    splits = load_splits(FINETUNE_DATA)
    for split in ("train", "val"):
        df = splits[split]
        # the control keeps the clean tweets
        if not disguised:
            df["text"] = df["tweet"]
            continue

        # disguise the raw tweets, then clean them the same way as the normal ones
        raw_tweets = df["raw"].fillna("").astype(str).tolist()
        texts = []
        for t in disguise_for_training(raw_tweets, split):
            texts.append(normalise(t))
        df["text"] = texts

        # count the tweets that are not the same as the clean ones any more
        changed = 0
        for new, old in zip(df["text"], df["tweet"]):
            if new != old:
                changed += 1
        print(f"  {split}: {len(df)} tweets, {changed / len(df):.0%} differ from the clean ones")
    return splits["train"], splits["val"]


# Flow 3: continue training one clean model on OSACT 2020 with its own settings (configs/).
# The best epoch is picked on the val tweets; the test tweets are never used. The AraVec models keep their
# vocabulary, so a disguised word they do not know stays <unk>. The clean model file is not changed.
# A run that is already finished is skipped unless again=True.
# teacher: a csv of teacher.py. The model then also learns to give the teacher's answer (recipe `distilled`)
def finetune(path, disguised, again, teacher=None):
    model = BaseModel.load(path)
    cfg = model.cfg
    check_preprocessing(cfg, path)
    # never fine-tune a model that is already a fine-tuned one (the recipe may start with e.g. newprep-)
    if "finetuned" in str(cfg.get("recipe")) or "distilled" in str(cfg.get("recipe")):
        print(f"Skipped {path}: it is already fine-tuned")
        return

    recipe = "finetunedclean"
    if disguised:
        recipe = "finetuned"
    if teacher:
        recipe = "distilled"
    recipe = recipe_name(recipe)
    run_name = make_run_name(cfg, recipe)
    # the run is done when both its model and its json are saved
    model_saved = (RESULTS / "checkpoints" / f"{run_name}.pt").exists()
    json_saved = (RESULTS / "runs" / f"{run_name}.json").exists()
    if model_saved and json_saved and not again:
        print(f"Skipped {run_name}: already done (--again repeats it)")
        return

    kind = "clean"
    if disguised:
        kind = "disguised"
    print(f"Run: {run_name}  (starts from {Path(path).name}, fine-tunes on {kind} {FINETUNE_DATA})")
    train, val = finetune_splits(disguised)

    # the teacher's two scores for every train tweet (row i = the clean version of train tweet i)
    teacher_scores = None
    if teacher:
        teacher_scores = torch.tensor(pd.read_csv(teacher)[["score_0", "score_1"]].values, dtype=torch.float)
        if len(teacher_scores) != len(train):
            raise SystemExit(f"{teacher} has {len(teacher_scores)} rows, but there are {len(train)} train tweets")
        cfg = {**cfg, "teacher": Path(teacher).stem, "distill_alpha": DISTILL_ALPHA,
               "distill_temperature": DISTILL_TEMPERATURE}

    set_seed(cfg["seed"])
    labels = val["label"].tolist()
    # val score before and after the extra training
    before = compute(labels, model.predict(val["text"].tolist()))["macro_f1"]
    start = time.time()
    epoch_log = trainer.train(model.net, model.encode, train["text"].tolist(), train["label"].tolist(),
                              val["text"].tolist(), labels, cfg, model.device, teacher_scores)
    train_seconds = round(time.time() - start, 1)
    after = compute(labels, model.predict(val["text"].tolist()))["macro_f1"]

    # the old settings plus how this model was fine-tuned
    model.cfg = {**cfg, "recipe": recipe, "finetune_dataset": FINETUNE_DATA, "finetune_disguised": disguised}
    disguise_settings = None
    if disguised:
        disguise_settings = {"tricks": TRAIN_TRICKS, "shares": TRAIN_SHARES, "seeds": TRAIN_SEEDS}
    details = {"run": run_name, "started_from": Path(path).stem, "config": model.cfg, "disguise": disguise_settings,
               "sizes": {"train": len(train), "val": len(val)}, "train_seconds": train_seconds, "epochs": epoch_log,
               "val_macro_f1_before": before, "val_macro_f1_after": after}
    save_run(run_name, details, model)
    print(f"  {FINETUNE_DATA} val macro-F1: {before} before -> {after} after fine-tuning")


# Fine-tune the clean models on disguised OSACT 2020 tweets (or on the clean ones with --clean, the control:
# effect of the disguises = disguised fine-tune - clean fine-tune). Test the new models with robustness.py
#   python src/finetune.py "results/checkpoints/shared_osact5_cnn_bilstm_full_seed*.pt" [--clean]
# Teacher-student: the same on disguised tweets, plus the teacher's answers (make them first with teacher.py)
#   python src/finetune.py "results/checkpoints/shared_osact5_cnn_bilstm_full_seed*.pt" \
#       --teacher results/teacher/shared_osact5_marbert_full_seed1.csv
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--clean", action="store_true", help="the control: fine-tune on clean tweets")
    parser.add_argument("--again", action="store_true", help="repeat runs that are already finished")
    parser.add_argument("--teacher", help="csv of teacher.py: also learn the teacher's answers (disguised tweets)")
    args = parser.parse_args()
    # the student sees disguised tweets and the teacher's answers for the clean ones; with --clean it would see
    # the same tweets as the teacher, which is not the experiment
    if args.teacher and args.clean:
        raise SystemExit("--teacher and --clean cannot be used together")

    paths = find_files(args.checkpoints)
    # nothing to fine-tune before the clean runs are finished
    if not paths:
        raise SystemExit(f"No checkpoints found for {args.checkpoints}: finish the clean runs first")
    for path in paths:
        finetune(path, not args.clean, args.again, args.teacher)


if __name__ == "__main__":
    main()
