"""Common interface for all models. run.py and benchmark.py only use these methods."""
import torch

import trainer


class BaseModel:
    """Subclasses implement build() and encode(). Everything else is shared."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.net = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- implement these two in your model -------------------------------
    def build(self, train_texts: list) -> torch.nn.Module:
        """Create tokenizer/vocabulary from the training texts and return the network."""
        raise NotImplementedError

    def encode(self, texts: list) -> dict:
        """Turn a list of tweets into a dict of tensors for self.net(**batch)."""
        raise NotImplementedError

    # ---- shared, normally no need to change -------------------------------
    def fit(self, train_df, dev_df):
        self.net = self.build(train_df["tweet"].tolist())
        return trainer.train(self.net, self.encode,
                             train_df["tweet"].tolist(), train_df["label"].tolist(),
                             dev_df["tweet"].tolist(), dev_df["label"].tolist(),
                             self.cfg, self.device)

    def predict(self, texts: list) -> list:
        return trainer.predict(self.net, self.encode, texts, self.cfg["batch_size"], self.device)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def to_cpu(self):
        self.device = "cpu"
        self.net.to("cpu")

    def save(self, path):
        self.to_cpu()
        torch.save(self, path)

    @staticmethod
    def load(path):
        model = torch.load(path, weights_only=False, map_location="cpu")
        model.to_cpu()
        return model
