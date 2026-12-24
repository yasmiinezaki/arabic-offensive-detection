import torch
from torch import nn

from models import register
from models.aravec_base import PAD, AraVecModel, rnn_max_pool


# M3: tweet -> word ids -> AraVec embeddings -> Conv1d (local word patterns) -> BiLSTM (word order)
#     -> max over words -> Linear -> 2 logits
class CNNBiLSTMNet(nn.Module):
    def __init__(self, embeddings, freeze, filters, kernel_size, hidden, dropout):
        super().__init__()
        # the AraVec vectors; freeze=True keeps them as they are during training
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=freeze, padding_idx=PAD)
        self.conv = nn.Conv1d(embeddings.shape[1], filters, kernel_size, padding=kernel_size // 2)
        self.bilstm = nn.LSTM(filters, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):                                   # x: [batch, words]
        e = self.embedding(x)                               # [batch, words, emb_dim]; <pad> rows are 0
        c = torch.relu(self.conv(e.transpose(1, 2)))        # Conv1d wants [batch, channels, words]
        pooled = rnn_max_pool(self.bilstm, c.transpose(1, 2), x == PAD)
        return self.out(self.dropout(pooled))               # [batch, 2]


@register("cnn_bilstm")
class CNNBiLSTM(AraVecModel):

    # The network with the sizes of the config
    def make_net(self, embeddings):
        c = self.cfg
        return CNNBiLSTMNet(embeddings, c["freeze_embeddings"], c["cnn_filters"],
                            c["cnn_kernel_size"], c["hidden_size"], c["dropout"])
