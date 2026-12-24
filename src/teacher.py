import argparse
from pathlib import Path

import pandas as pd

import trainer
from DataHandling.DataLoaders import check_preprocessing, load_splits
from finetune import FINETUNE_DATA
from models.base import BaseModel

# Teacher-student, step 1: the teacher (MARBERT) answers every CLEAN OSACT 2020 training tweet.
# Its two scores per tweet are saved in results/teacher/<teacher>.csv, one row per tweet, in the order of
# data/processed/osact4_train.csv. finetune.py --teacher then trains a small model on the DISGUISED copy of each
# tweet and asks it to give the same answer as the teacher gave for the clean one.
#   python src/teacher.py results/checkpoints/shared_osact5_marbert_full_seed1.pt
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="the saved teacher model (MARBERT, trained on clean tweets)")
    args = parser.parse_args()

    model = BaseModel.load(args.checkpoint)
    check_preprocessing(model.cfg, args.checkpoint)
    train = load_splits(FINETUNE_DATA)["train"]
    tweets = train["tweet"].tolist()
    labels = train["label"].tolist()
    print(f"Teacher {Path(args.checkpoint).name} answers {len(tweets)} clean {FINETUNE_DATA} train tweets")

    scores = trainer.predict_logits(model.net, model.encode, tweets, model.cfg["batch_size"], model.device)

    out = Path("results/teacher") / f"{Path(args.checkpoint).stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"score_0": scores[:, 0].tolist(), "score_1": scores[:, 1].tolist()})
    table.to_csv(out, index=False)
    # how often the teacher's answer is the true label, as a quick check that the right model was used
    right = 0
    for answer, label in zip(scores.argmax(-1).tolist(), labels):
        if answer == label:
            right += 1
    print(f"  saved {out} (teacher right on {right / len(labels):.0%} of these tweets)")


if __name__ == "__main__":
    main()
