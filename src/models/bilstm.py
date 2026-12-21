"""M2: BiLSTM with AraVec embeddings.

tweet -> word ids -> AraVec embeddings -> BiLSTM (1-2 layers) -> max-pool over words -> Linear -> 2 logits

Same as CNN-BiLSTM (M3) without the Conv1d layer, so the M2 vs M3 gap shows what the CNN adds.
Vocabulary, AraVec, encoding and OOV numbers come from AraVecModel.
"""
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models import register
from models.aravec_base import AraVecModel

PAD = 0  # reserved word id for padding


class BiLSTMNet(nn.Module):
    def __init__(self, embeddings, freeze, hidden, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=freeze, padding_idx=PAD)
        self.bilstm = nn.LSTM(embeddings.shape[1], hidden, num_layers=num_layers, batch_first=True,
                              bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):                                   # x: [batch, words]
        mask = x == PAD
        e = self.embedding(x)                               # [batch, words, emb_dim]
        # Packing makes the BiLSTM skip padding, so a tweet gets the same output whether it is
        # predicted alone (batch size 1, as in benchmark.py) or in a padded batch.
        packed = pack_padded_sequence(e, (~mask).sum(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.bilstm(packed)[0], batch_first=True, total_length=x.size(1))
        h = h.masked_fill(mask.unsqueeze(-1), -1e4)         # [batch, words, 2*hidden]; skip padding
        return self.out(self.dropout(h.max(dim=1).values))  # max-pool over words -> [batch, 2]


@register("bilstm")
class BiLSTM(AraVecModel):

    def make_net(self, embeddings):
        c = self.cfg
        return BiLSTMNet(embeddings, c["freeze_embeddings"], c["hidden_size"],
                         c["num_layers"], c["dropout"])
