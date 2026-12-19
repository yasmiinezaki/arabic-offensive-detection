"""Step 7: recurrent models M1-M3."""
import torch
import torch.nn as nn


class RNNClassifier(nn.Module):
    """M1 GRU (bidirectional=False) and M2 BiLSTM (cell='lstm', bidirectional=True)."""

    def __init__(self, emb_matrix, hidden=128, layers=1, cell="gru",
                 bidirectional=False, dropout=0.3, freeze=False, n_classes=2):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_matrix), freeze=freeze,
                                                padding_idx=0)
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(self.emb.embedding_dim, hidden, num_layers=layers, batch_first=True,
                       bidirectional=bidirectional, dropout=dropout if layers > 1 else 0)
        out = hidden * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(out, n_classes)

    def forward(self, x):
        h, _ = self.rnn(self.emb(x))
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)   # mean over real tokens
        return self.fc(self.drop(pooled))


class CNNBiLSTM(nn.Module):
    """M3: convolution finds local word patterns, BiLSTM reads their order."""

    def __init__(self, emb_matrix, filters=128, kernel=3, hidden=128, dropout=0.3,
                 freeze=False, n_classes=2):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_matrix), freeze=freeze,
                                                padding_idx=0)
        self.conv = nn.Conv1d(self.emb.embedding_dim, filters, kernel, padding=kernel // 2)
        self.rnn = nn.LSTM(filters, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):
        c = torch.relu(self.conv(self.emb(x).transpose(1, 2))).transpose(1, 2)
        h, _ = self.rnn(c)
        return self.fc(self.drop(h.max(dim=1).values))


def build(name, emb_matrix, cfg):
    if name == "gru":
        return RNNClassifier(emb_matrix, cfg["hidden_size"], cfg["num_layers"], "gru", False,
                             cfg["dropout"], cfg["freeze_embeddings"])
    if name == "bilstm":
        return RNNClassifier(emb_matrix, cfg["hidden_size"], cfg["num_layers"], "lstm", True,
                             cfg["dropout"], cfg["freeze_embeddings"])
    if name == "cnn_bilstm":
        return CNNBiLSTM(emb_matrix, cfg["cnn_filters"], cfg["cnn_kernel_size"],
                         cfg["hidden_size"], cfg["dropout"], cfg["freeze_embeddings"])
    raise ValueError(name)
