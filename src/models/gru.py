from torch import nn

from models import register
from models.aravec_base import PAD, AraVecModel, rnn_max_pool


# M1: tweet -> word ids -> AraVec embeddings -> GRU (left to right) -> max over words -> Linear -> 2 logits
# One direction only, the simplest of the recurrent models
class GRUNet(nn.Module):
    def __init__(self, embeddings, freeze, hidden, dropout):
        super().__init__()
        # the AraVec vectors; freeze=True keeps them as they are during training
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=freeze, padding_idx=PAD)
        self.gru = nn.GRU(embeddings.shape[1], hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 2)

    def forward(self, x):                                   # x: [batch, words]
        pooled = rnn_max_pool(self.gru, self.embedding(x), x == PAD)
        return self.out(self.dropout(pooled))               # [batch, 2]


@register("gru")
class GRU(AraVecModel):

    # The network with the sizes of the config
    def make_net(self, embeddings):
        c = self.cfg
        return GRUNet(embeddings, c["freeze_embeddings"], c["hidden_size"], c["dropout"])
