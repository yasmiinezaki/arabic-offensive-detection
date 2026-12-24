import time

import torch

import trainer
from utils import get_device


# What every model has in common. run.py, finetune.py, robustness.py and benchmark.py only use these methods.
# A new model only writes build() and encode(); training, prediction, saving and loading are shared.
class BaseModel:

    # The network is made later by build(), when fit() is called
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.net = None
        self.device = get_device()
        self.info = {}  # anything worth saving with the run (e.g. OOV rate); build() may add to it

    # Build the vocabulary / tokenizer from the training tweets and return the network
    def build(self, train_texts: list) -> torch.nn.Module:
        raise NotImplementedError

    # Turn a list of tweets into a dict of tensors for self.net(**batch)
    def encode(self, texts: list) -> dict:
        raise NotImplementedError

    # Extra numbers saved in the run's json; a model can override it to add numbers per split
    def report(self, splits: dict) -> dict:
        return dict(self.info)

    # Build + train. The setup time (loading embeddings, vocabulary) is kept apart from the training time
    def fit(self, train_df, val_df):
        start = time.time()
        self.net = self.build(train_df["tweet"].tolist())
        #calculate setup time
        self.info["setup_seconds"] = round(time.time() - start, 1)

        start = time.time()
        log = trainer.train(self.net, self.encode,
                            train_df["tweet"].tolist(), train_df["label"].tolist(),
                            val_df["tweet"].tolist(), val_df["label"].tolist(),
                            self.cfg, self.device)
        #calculate training time
        self.info["train_seconds"] = round(time.time() - start, 1)
        return log

    # Predicted class (0 or 1) of every text
    def predict(self, texts: list, batch_size: int = None) -> list:
        # the batch size of the config when none is given
        if not batch_size:
            batch_size = self.cfg["batch_size"]
        return trainer.predict(self.net, self.encode, texts, batch_size, self.device)

    # Number of weights in the network
    def num_parameters(self) -> int:
        total = 0
        for p in self.net.parameters():
            total += p.numel()
        return total

    # Move the network to "cpu" or "cuda" and remember where it is
    def to(self, device):
        self.device = device
        self.net.to(device)

    # The whole object is saved (network, vocabulary / tokenizer and config), always from the CPU,
    # so the file also loads on a machine without a GPU
    def save(self, path):
        self.to("cpu")
        torch.save(self, path)

    # Load a saved model and move it to the GPU when there is one.
    # device="cpu" keeps it on the CPU (benchmark.py times the CPU)
    @staticmethod
    def load(path, device=None):
        model = torch.load(path, weights_only=False, map_location="cpu")
        if device is None:
            device = get_device()
        model.to(device)
        return model
