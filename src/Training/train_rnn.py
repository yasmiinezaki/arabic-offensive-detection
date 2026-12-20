"""Step 7: train GRU / BiLSTM / CNN-BiLSTM with class weights and early stopping."""
import argparse
import random

import numpy as np
import torch
import yaml

from DataHandling.DataLoaders import get_embedding, get_loaders, load_splits
from DataHandling.embeddings import build_vocab


def set_seed(seed: int):
    random.seed(seed);
    np.random.seed(seed);
    torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rnn.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(42)
    splits = load_splits(cfg["dataset"])
    vocab = build_vocab(splits["train"]["tweet"])
    embedding, oov_rate = get_embedding(vocab, cfg["dataset"])
    print(f"vocab size: {len(vocab)}, OOV rate: {oov_rate:.2%}")
    loaders = get_loaders(splits, vocab, cfg["max_len"], cfg["batch_size"])

    # TODO:
    # 3. build model (models.build), class-weighted CrossEntropyLoss, Adam
    # 4. train, keep best epoch by dev macro-F1, stop after `early_stopping_patience`
    # 5. evaluate on test (evaluate.metrics), save to results/tables/ and checkpoint to
    #    results/checkpoints/<dataset>_<model>_<size>_seed<seed>.pt
    raise NotImplementedError


if __name__ == "__main__":
    main()
