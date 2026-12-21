"""TEMPLATE for a new model. Copy this file, then fill in the TODOs.

1. Copy to src/models/<your_model>.py and change the name in @register("...").
2. Import it at the bottom of src/models/__init__.py:  from models import <your_model>
3. Copy configs/template.yaml to configs/<your_model>.yaml and set `model: <your_model>`.
4. Run:  python src/run.py --config configs/<your_model>.yaml

You only write the network, build() and encode(). Training, early stopping,
testing, metrics, saving and timing are shared and the same for everyone.

For an AraVec word-level model (GRU, BiLSTM ...), copy models/cnn_bilstm.py instead:
it extends AraVecModel, which already does the vocabulary, AraVec and encoding.
"""
import torch
from torch import nn

from models import register
from models.base import BaseModel


class TemplateNet(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: define your layers here (embeddings, RNN, CNN, linear output layer ...)

    def forward(self, x):
        # TODO: argument names must match the keys returned by encode()
        # Must return logits with shape [batch_size, 2]  (0 = not offensive, 1 = offensive)
        raise NotImplementedError


@register("template")
class TemplateModel(BaseModel):
    # Settings from the config are available as self.cfg["..."]

    def build(self, train_texts: list) -> nn.Module:
        # TODO: build your vocabulary / tokenizer from train_texts and keep it on self,
        #       e.g. self.vocab = {...}
        # Return the network.
        return TemplateNet()

    def encode(self, texts: list) -> dict:
        # TODO: turn a list of tweets into a dict of tensors, e.g.
        #       return {"x": torch.tensor(padded_token_ids)}
        raise NotImplementedError
