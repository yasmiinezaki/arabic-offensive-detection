import torch
from torch.utils.data import Dataset
from DataHandling.embeddings import encode

class TweetDataset(Dataset):
    def __init__(self, df, vocab, max_len=64):
        self.x = [encode(tweet, vocab, max_len) for tweet in df["tweet"]]
        self.y = df["label"].tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.tensor(self.x[i]), torch.tensor(self.y[i])