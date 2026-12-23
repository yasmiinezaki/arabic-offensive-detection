"""CNN-BiLSTM with AraVec embeddings."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models import register
from models.aravec_base import AraVecModel

PAD = 0  # reserved word id for padding


class CNNBiLSTMNet(nn.Module):
    def __init__(self, embeddings, freeze, filters, kernel_size, hidden, dropout):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=freeze, padding_idx=PAD)
        self.conv = nn.Conv1d(embeddings.shape[1], filters, kernel_size, padding=kernel_size // 2)
        self.bilstm = nn.LSTM(filters, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):                                   # x: [batch, words]
        mask = x == PAD
        lengths = (~mask).sum(1).cpu() 
        e = self.embedding(x)                               # [batch, words, emb_dim]; <pad> rows are 0
        c = torch.relu(self.conv(e.transpose(1, 2)))        # Conv1d wants [batch, channels, words]
        # Packing makes the BiLSTM skip padding, so a tweet gets the same output whether it is
        # predicted alone (batch size 1, as in benchmark.py) or in a padded batch.
        packed = pack_padded_sequence(c.transpose(1, 2), lengths,
                                      batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.bilstm(packed)[0], batch_first=True, total_length=x.size(1))
        h = h.masked_fill(mask.unsqueeze(-1), -1e4)         # ignore padding in the max-pool
        return self.out(self.dropout(h.max(dim=1).values))  # [batch, 2]


@register("cnn_bilstm")
class CNNBiLSTM(AraVecModel):

    def make_net(self, embeddings):
        c = self.cfg
        return CNNBiLSTMNet(embeddings, c["freeze_embeddings"], c["cnn_filters"],
                            c["cnn_kernel_size"], c["hidden_size"], c["dropout"])
