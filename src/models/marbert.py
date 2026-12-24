from transformers import AutoModelForSequenceClassification, AutoTokenizer

from models import register
from models.base import BaseModel


# M4: tweet -> MARBERT word pieces -> 12 Transformer layers (pretrained on 1B Arabic tweets) -> [CLS] -> Linear
# There is no fixed word list: a word it does not know (e.g. a disguised one) is cut into smaller known pieces
@register("marbert")
class Marbert(BaseModel):

    # Load the pretrained tokenizer and network (train_texts is not needed, the word pieces are fixed)
    def build(self, train_texts):
        # Get the pretrained model name
        name = self.cfg["pretrained"]
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.info["vocab_size"] = len(self.tokenizer)
        return AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)

    # Word-piece ids and attention mask of every tweet, padded to the longest one and cut at max_len
    def encode(self, texts):
        return dict(self.tokenizer(texts, padding=True, truncation=True,
                                   max_length=self.cfg["max_len"], return_tensors="pt"))

    # Also saves, per split, the average word pieces per tweet and the share of tweets cut at max_len
    # (max_len - 2 because [CLS] and [SEP] take two places)
    def report(self, splits):
        out = dict(self.info)
        out["pieces_per_tweet"] = {}
        out["truncated"] = {}
        for name, df in splits.items():
            # word pieces of every tweet
            lengths = []
            for t in df["tweet"].tolist():
                lengths.append(len(self.tokenizer.tokenize(t)))
            # tweets longer than max_len lose their end
            truncated = 0
            for n in lengths:
                if n > self.cfg["max_len"] - 2:
                    truncated += 1
            out["pieces_per_tweet"][name] = round(sum(lengths) / len(lengths), 2)
            out["truncated"][name] = round(truncated / len(lengths), 4)
        return out
