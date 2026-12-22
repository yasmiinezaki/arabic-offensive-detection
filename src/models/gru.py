"""M1: GRU with AraVec embeddings.

tweet -> word ids -> AraVec embeddings -> GRU (left to right) -> max-pool over words -> Linear -> 2 logits

The simplest recurrent model: one direction only, so it is the baseline for BiLSTM (M2) and CNN-BiLSTM (M3).
Vocabulary, AraVec, encoding and OOV numbers come from AraVecModel.
"""
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models import register
from models.aravec_base import AraVecModel

PAD = 0  # reserved word id for padding


class GRUNet(nn.Module):
    def __init__(self, embeddings, freeze, hidden, dropout):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=freeze, padding_idx=PAD)
        self.gru = nn.GRU(embeddings.shape[1], hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 2)

    def forward(self, x):                                   # x: [batch, words]
        mask = x == PAD
        # Packing makes the GRU skip padding, so a tweet gets the same output alone or in a padded batch.
        packed = pack_padded_sequence(self.embedding(x), (~mask).sum(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=x.size(1))
        h = h.masked_fill(mask.unsqueeze(-1), -1e4)         # [batch, words, hidden]; skip padding
        return self.out(self.dropout(h.max(dim=1).values))  # max-pool over words -> [batch, 2]


@register("gru")
class GRU(AraVecModel):

    def make_net(self, embeddings):
        c = self.cfg
        return GRUNet(embeddings, c["freeze_embeddings"], c["hidden_size"], c["dropout"])
