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