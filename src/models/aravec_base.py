"""Shared base for the AraVec word-level models (GRU, BiLSTM, CNN-BiLSTM).

Handles the vocabulary, the AraVec embedding matrix, encoding and the OOV numbers,
so a model only has to define its network in make_net().

Config settings it reads:
  embedding_path, embedding_dim, freeze_embeddings, min_word_count, aravec_top_n, max_len, seed
"""
import torch

from DataHandling.embeddings import build_vocab, embedding_matrix, encode, load_aravec, unk_rate
from models.base import BaseModel


class AraVecModel(BaseModel):

    def make_net(self, embeddings: torch.Tensor) -> torch.nn.Module:
        """Return the network. embeddings: [vocab_size, embedding_dim] AraVec matrix."""
        raise NotImplementedError

    def build(self, train_texts):
        c = self.cfg
        aravec = load_aravec(c["embedding_path"])
        self.vocab = build_vocab(train_texts, c["min_word_count"], aravec, c.get("aravec_top_n", 0))
        matrix, oov_rate = embedding_matrix(self.vocab, aravec, c["embedding_dim"], c["seed"])
        del aravec  # free the large gensim model; only the matrix rows we need are kept
        self.info.update({"vocab_size": len(self.vocab), "vocab_oov_rate": oov_rate})
        print(f"  vocab {len(self.vocab)} words, {oov_rate:.1%} not in AraVec")
        return self.make_net(torch.tensor(matrix))

    def encode(self, texts):
        return {"x": torch.tensor(encode(texts, self.vocab, self.cfg["max_len"]))}

    def report(self, splits):
        """Adds, per split, the share of word tokens that became <unk>."""
        out = dict(self.info)
        out["unk_rate"] = {name: unk_rate(df["tweet"].tolist(), self.vocab) for name, df in splits.items()}
        return out
