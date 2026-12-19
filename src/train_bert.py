"""Step 8: fine-tune MARBERT with the same splits, class weights and early stopping."""
import argparse

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bert.yaml")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    # TODO:
    # 1. load the same CSVs / subsets as train_rnn.py
    # 2. AutoTokenizer + AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=2)
    # 3. Trainer with a class-weighted loss, select best checkpoint by dev macro-F1
    # 4. evaluate on test and save results + checkpoint (run on Colab / Kaggle GPU)
    raise NotImplementedError


if __name__ == "__main__":
    main()
