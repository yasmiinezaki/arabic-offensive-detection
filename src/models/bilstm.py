from torch import nn

from models import register
from models.aravec_base import PAD, AraVecModel, rnn_max_pool


# M2: tweet -> word ids -> AraVec embeddings -> BiLSTM (1-2 layers) -> max over words -> Linear -> 2 logits
# The same as CNN-BiLSTM without the Conv1d layer, so the gap between them shows what the CNN adds
class BiLSTMNet(nn.Module):
    def __init__(self, embeddings, freeze, hidden, num_layers, dropout):
        super().__init__()
        # the AraVec vectors; freeze=True keeps them as they are during training
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=freeze, padding_idx=PAD)
        # dropout between LSTM layers needs 2+ layers
        lstm_dropout = 0.0
        if num_layers > 1:
            lstm_dropout = dropout
        self.bilstm = nn.LSTM(embeddings.shape[1], hidden, num_layers=num_layers, batch_first=True,
                              bidirectional=True, dropout=lstm_dropout)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):                                   # x: [batch, words]
        pooled = rnn_max_pool(self.bilstm, self.embedding(x), x == PAD)
        return self.out(self.dropout(pooled))               # [batch, 2]


@register("bilstm")
class BiLSTM(AraVecModel):

    # The network with the sizes of the config
    def make_net(self, embeddings):
        c = self.cfg
        return BiLSTMNet(embeddings, c["freeze_embeddings"], c["hidden_size"], c["num_layers"], c["dropout"])
