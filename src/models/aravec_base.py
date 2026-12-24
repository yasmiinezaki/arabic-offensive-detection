import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from DataHandling.embeddings import build_vocab, embedding_matrix, encode, load_aravec, unk_rate
from models.base import BaseModel

PAD = 0  # word id of <pad>


# Run an RNN over the words of every tweet and take the max of each feature over the words.
# Packing makes the RNN skip the padding, so a tweet gets the same output when it is predicted alone
# (batch size 1, as in benchmark.py) or inside a padded batch. Padding is also left out of the max.
# inputs: [batch, words, features], mask: True where the word is <pad>
def rnn_max_pool(rnn, inputs, mask):
    # real number of words of every tweet (packing wants the lengths on the CPU)
    lengths = (~mask).sum(1).cpu()
    packed = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
    h, _ = pad_packed_sequence(rnn(packed)[0], batch_first=True, total_length=mask.size(1))
    # a very low value on the padding, so it is never the max
    h = h.masked_fill(mask.unsqueeze(-1), -1e4)
    return h.max(dim=1).values


# Shared part of the word-level AraVec models (GRU, BiLSTM, CNN-BiLSTM): vocabulary, AraVec matrix, encoding
# and the <unk> numbers. A model only writes make_net().
class AraVecModel(BaseModel):

    # Return the network. embeddings: [vocab_size, embedding_dim] AraVec matrix
    def make_net(self, embeddings: torch.Tensor) -> torch.nn.Module:
        raise NotImplementedError

    # Vocabulary from the training tweets, AraVec vectors for its words, then the network
    def build(self, train_texts):
        config = self.cfg
        aravec = load_aravec(config["embedding_path"])
        self.vocab = build_vocab(train_texts, config["min_word_count"], aravec, config.get("aravec_top_n", 0))
        matrix, oov_rate = embedding_matrix(self.vocab, aravec, config["embedding_dim"], config["seed"])
        del aravec  # free the large gensim model; only the matrix rows we need are kept
        self.info.update({"vocab_size": len(self.vocab), "vocab_oov_rate": oov_rate})
        print(f"  vocab {len(self.vocab)} words, {oov_rate:.1%} not in AraVec")
        return self.make_net(torch.tensor(matrix))

    # Word ids of every tweet, padded to the longest one of the list
    def encode(self, texts):
        return {"x": torch.tensor(encode(texts, self.vocab, self.cfg["max_len"]))}

    # Also saves, per split, the share of word tokens that became <unk>
    def report(self, splits):
        out = dict(self.info)
        out["unk_rate"] = {}
        # one number per split, e.g. {"train": 0.02, "test": 0.05}
        for name, df in splits.items():
            out["unk_rate"][name] = unk_rate(df["tweet"].tolist(), self.vocab)
        return out
