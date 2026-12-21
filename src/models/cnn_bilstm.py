"""CNN-BiLSTM with AraVec embeddings."""
import torch
from torch import nn

from DataHandling.embeddings import build_vocab, embedding_matrix, encode
from models import register
from models.base import BaseModel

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
        e = self.embedding(x)                               # [batch, words, emb_dim]
        c = torch.relu(self.conv(e.transpose(1, 2)))        # Conv1d wants [batch, channels, words]
        h, _ = self.bilstm(c.transpose(1, 2))               # [batch, words, 2 * hidden]
        h = h.masked_fill((x == PAD).unsqueeze(-1), -1e4)   # ignore padding in the max-pool
        return self.out(self.dropout(h.max(dim=1).values))  # [batch, 2]


@register("cnn_bilstm")
class CNNBiLSTM(BaseModel):

    def build(self, train_texts):
        c = self.cfg
        self.vocab = build_vocab(train_texts, c["min_word_count"])
        matrix, oov_rate = embedding_matrix(self.vocab, c["embedding_path"], c["embedding_dim"], c["seed"])
        print(f"  AraVec OOV rate: {oov_rate:.1%}")
        return CNNBiLSTMNet(torch.tensor(matrix), c["freeze_embeddings"], c["cnn_filters"],
                            c["cnn_kernel_size"], c["hidden_size"], c["dropout"])

    def encode(self, texts):
        return {"x": torch.tensor(encode(texts, self.vocab, self.cfg["max_len"]))}
