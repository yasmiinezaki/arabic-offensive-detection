"""M4: MARBERT, fine-tuned.

tweet -> MARBERT word pieces -> 12 Transformer layers (pretrained on 1B Arabic tweets) -> [CLS] -> Linear -> 2 logits

Unlike the AraVec models, MARBERT has no fixed word list: a word it does not know (for example a disguised one)
is cut into smaller pieces it does know. robustness.py reports the pieces per tweet.
Settings: configs/marbert.yaml (Training recipe in docs/project_plan.md).
"""
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from models import register
from models.base import BaseModel


@register("marbert")
class Marbert(BaseModel):

    def build(self, train_texts):
        name = self.cfg["pretrained"]
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.info["vocab_size"] = len(self.tokenizer)
        return AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)

    def encode(self, texts):
        return dict(self.tokenizer(texts, padding=True, truncation=True,
                                   max_length=self.cfg["max_len"], return_tensors="pt"))

    def report(self, splits):
        """Adds, per split, the average number of word pieces per tweet and the share cut at max_len."""
        out = dict(self.info)
        out["pieces_per_tweet"], out["truncated"] = {}, {}
        for name, df in splits.items():
            lengths = [len(self.tokenizer.tokenize(t)) for t in df["tweet"].tolist()]
            out["pieces_per_tweet"][name] = round(sum(lengths) / len(lengths), 2)
            out["truncated"][name] = round(sum(n > self.cfg["max_len"] - 2 for n in lengths) / len(lengths), 4)
        return out
