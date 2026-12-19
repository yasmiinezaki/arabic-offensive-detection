"""Step 7: train GRU / BiLSTM / CNN-BiLSTM with class weights and early stopping."""
import argparse
import random

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rnn.yaml")
    ap.add_argument("--model", choices=["gru", "bilstm", "cnn_bilstm"], required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(args.seed)
    # TODO:
    # 1. load data/processed/<dataset>_{train,dev,test}.csv (+ subset IDs if train_size != full)
    # 2. build vocab + embedding matrix (embeddings.py), log OOV rate
    # 3. build model (models.build), class-weighted CrossEntropyLoss, Adam
    # 4. train, keep best epoch by dev macro-F1, stop after `early_stopping_patience`
    # 5. evaluate on test (evaluate.metrics), save to results/tables/ and checkpoint to
    #    results/checkpoints/<dataset>_<model>_<size>_seed<seed>.pt
    raise NotImplementedError


if __name__ == "__main__":
    main()
