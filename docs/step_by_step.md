# Step by step: from raw tweets to the final tables

Follow the steps in order. The reasons behind them are in [project_plan.md](project_plan.md).

Every model goes through 3 flows. All of them start from the same clean training on OSACT 2022 (step 5):

| Flow | Training | Main test: OSACT 2020 test split |
|---|---|---|
| 1 | clean OSACT 2022 | clean tweets |
| 2 | the same model, no extra training | disguised tweets |
| 3 | the same model, fine-tuned on disguised OSACT 2020 train | the same disguised tweets |
| 3, control | the same model, fine-tuned on clean OSACT 2020 train | the same tweets |

OSACT 2022 and L-HSAB are tested too, with the same commands.

```mermaid
flowchart TD
    A["1. Set up"] --> B["2. Process the data<br/>data_prep.py"]
    B --> C["3. Get AraVec"]
    C --> D["4. Write GRU and MARBERT"]
    D --> E["5. Tune, then train on CLEAN tweets<br/>tune.py, then run.py: 4 models x 3 seeds"]
    E --> F["6. Flows 1 and 2: test on clean and DISGUISED tweets<br/>robustness.py, no training"]
    F --> I["7. Flow 3: fine-tune on disguised OSACT 2020<br/>and on clean OSACT 2020 (control)<br/>finetune.py, then robustness.py"]
    F --> G["8. MARBERT's lead per trick<br/>gap_analysis.py"]
    I --> J["9. Who recovers most<br/>recovery.py"]
    E --> H["10. Speed, memory, size<br/>benchmark.py"]
```

| Part | Status on 22 December |
|---|---|
| Data code | Done |
| Training recipe | Agreed ([project_plan.md](project_plan.md), Section 9). The files in `configs/` follow it |
| BiLSTM | Done: tuned, 3 final runs and step 6 (results in [report/findings.md](../report/findings.md)). Run step 6 again to add the OSACT 2020 test, then step 7 |
| GRU | Done: code in `src/models/gru.py`, tuned, 3 final runs and step 6. Run step 6 again to add the OSACT 2020 test, then step 7 |
| CNN-BiLSTM | Trained on clean tweets (step 5). Flows 2 and 3: `notebooks/cnn_bilstm_aravec_disguised.ipynb` |
| MARBERT | Config done, model code not written yet |
| Steps 6 and 7 | Scripts ready. Run them for a model as soon as its 3 clean runs are done |

**Whoever trains a model also runs steps 6 and 7 for it, on the same computer.** The saved models (`.pt` files) are too big for GitHub, so do not delete them.

## 1. Set up

- **On your computer** (fine for GRU, BiLSTM and CNN-BiLSTM; a full BiLSTM run took about 2 to 4 minutes on a CPU). In a terminal, from the repository folder:

```bash
python -m venv .venv
.venv\Scripts\activate            # Mac / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

- **On Kaggle** (needed for MARBERT, which wants a GPU):
  1. Settings: *Internet* **On**, *Accelerator* **GPU T4**, and a secret called `GITHUB_TOKEN` that can read the repo.
  2. Copy the cells of sections 1 and 2 of `notebooks/bilstm_aravec_real.ipynb` (get the code, install).
  3. In a notebook, put `!` in front of every command below.

Pull the latest code first. Run every command from the repository folder, not from `src/`.

## 2. Process the data (once per computer)

```bash
python src/DataHandling/data_prep.py
```

It does all of this for you:

| Step | What happens |
|---|---|
| Download | OSACT 2022 (`osact5`), OSACT 2020 (`osact4`) and L-HSAB (`lhsab`) from Hugging Face |
| Labels | Everything becomes 1 = offensive or 0 = not offensive |
| Clean | Diacritics, tatweel, letter forms, repeated letters, links, mentions, hashtags, emojis |
| Split | Official train: 80% train and 20% val. Official dev: our test set. L-HSAB: test only |
| Remove repeats | Test tweets that also appear in any train or val file are deleted |
| Save | `data/processed/<name>_{train,val,test}.csv` with `tweet` (clean), `label` and `raw` (original) |

**Check that your tweets are identical to the team's:**

```bash
python src/DataHandling/fingerprint.py
```

It compares every tweet, label and position in your files with the team's fingerprints (`data/fingerprints.json`). `tune.py` and `run.py` repeat this check and stop if anything differs. Never run it with `--create`: that replaces the team's fingerprints.

The sizes, for the report (also in `results/tables/data_stats.csv`):

| Dataset | Train | Val | Test |
|---|---|---|---|
| osact5 | 7,100 | 1,775 | 1,264 |
| osact4 | 5,452 | 1,363 | 994 |
| lhsab | - | - | 5,742 |

Do not disguise anything here. The `raw` column is used for that later, in steps 6 and 7.

## 3. Get AraVec (not needed for MARBERT)

Run section 4 of `notebooks/bilstm_aravec_real.ipynb`. It downloads about 1 GB into `embeddings/aravec/`.

**Check:** the file `embeddings/aravec/full_uni_cbow_300_twitter.mdl` exists.

## 4. Write the two missing models

The configs are ready. Each model still needs a file in `src/models/` and its name in the last line of `src/models/__init__.py`. The code below is a starting point that runs with our framework.

### GRU (M1)

`src/models/gru.py`:

```python
"""M1: GRU with AraVec embeddings.

tweet -> word ids -> AraVec embeddings -> GRU (left to right) -> max-pool over words -> Linear -> 2 logits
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
        packed = pack_padded_sequence(self.embedding(x), (~mask).sum(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=x.size(1))
        h = h.masked_fill(mask.unsqueeze(-1), -1e4)         # ignore padding in the max-pool
        return self.out(self.dropout(h.max(dim=1).values))  # [batch, 2]


@register("gru")
class GRU(AraVecModel):

    def make_net(self, embeddings):
        c = self.cfg
        return GRUNet(embeddings, c["freeze_embeddings"], c["hidden_size"], c["dropout"])
```

`configs/gru.yaml` is already in the repo.

### MARBERT (M4)

`src/models/marbert.py`:

```python
"""M4: MARBERT, fine-tuned."""
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from models import register
from models.base import BaseModel


@register("marbert")
class Marbert(BaseModel):

    def build(self, train_texts):
        name = self.cfg["pretrained"]
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        return AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)

    def encode(self, texts):
        return dict(self.tokenizer(texts, padding=True, truncation=True,
                                   max_length=self.cfg["max_len"], return_tensors="pt"))
```

`configs/marbert.yaml` is already in the repo.

### Register both

Last line of `src/models/__init__.py`:

```python
from models import bilstm, cnn_bilstm, gru, marbert  # noqa: E402,F401
```

Push these files before training, so everyone uses the same code.

## 5. Tune, then train on clean tweets

### 5a. Choose the settings (seed 1, val scores only)

Each line tries every setting in the `tune:` part of that config: 4 tries for a small model, 2 for MARBERT.

```bash
python src/tune.py --config configs/gru.yaml
python src/tune.py --config configs/bilstm.yaml
python src/tune.py --config configs/cnn_bilstm.yaml
python src/tune.py --config configs/marbert.yaml
```

1. The script ends with a list, best first. It never shows test scores.
2. Put the winning `learning_rate` (and `dropout` for the small models) in that model's config. If two settings tie, take the first one in the list.
3. Commit the configs and `results/tables/tuning.csv`. On Kaggle, download `tuning.csv` before the session ends.
4. **From now on, nobody changes a setting.**

### 5b. Final runs

Every run name starts with the recipe (`recipe: shared` in `configs/base.yaml`), e.g. `shared_osact5_gru_full_seed1`. The BiLSTM runs made before the recipe was agreed are named `prelim_...` (column `recipe` = `prelim` in `runs.csv`), so old and new scores never mix. Use only `shared` rows in the report's main tables.

First do one run and look at it:

```bash
python src/run.py --config configs/gru.yaml --seed 1
```

**Check:**
- The first lines say `train=7100, val=1775, test=1264, lhsab=5742`.
- The loss goes down from epoch to epoch.
- The test macro-F1 is believable. With the older settings, BiLSTM reached 0.78 to 0.80 on OSACT 2022 and 0.62 to 0.67 on L-HSAB. A score near 0.40 means the model predicts one class for everything.

Then run the rest. Each line is one run:

```bash
python src/run.py --config configs/gru.yaml --seed 2
python src/run.py --config configs/gru.yaml --seed 3

python src/run.py --config configs/bilstm.yaml --seed 1
python src/run.py --config configs/bilstm.yaml --seed 2
python src/run.py --config configs/bilstm.yaml --seed 3

python src/run.py --config configs/cnn_bilstm.yaml --seed 1
python src/run.py --config configs/cnn_bilstm.yaml --seed 2
python src/run.py --config configs/cnn_bilstm.yaml --seed 3

python src/run.py --config configs/marbert.yaml --seed 1
python src/run.py --config configs/marbert.yaml --seed 2
python src/run.py --config configs/marbert.yaml --seed 3
```

- Keep every `.pt` file. The disguised test in step 6 needs them.
- Run each line once. A second run adds duplicate rows to `runs.csv`.
- Do not use `--train_size` or `--dataset osact4`. They are not part of the new question.
- Do not choose settings by looking at the test scores. Settings are chosen in step 5a only.

**You get:** rows in `results/tables/runs.csv`, one JSON per run in `results/runs/`, and the saved model in `results/checkpoints/`.

**Commit** `results/tables/runs.csv` and `results/runs/*.json`. On Kaggle, first run `zip -r results.zip results` and download it before the session ends, because it holds the saved models.

## 6. Flows 1 and 2: test on clean and disguised tweets (no training)

See what the tricks look like:

```bash
python src/disguise.py
```

Then test your 3 saved clean models, for example:

```bash
python src/robustness.py "results/checkpoints/shared_osact5_gru_full_seed*.pt"
```

- Each model is tested on OSACT 2020 (main), OSACT 2022 and L-HSAB: clean (flow 1), then 6 tricks x 2 amounts, 20% and 50% of the words (flow 2).
- Do not change `--seed` or `--shares`. Everyone needs identical disguised tweets; the script checks them against `data/disguised_fingerprints.json` and stops if they differ.

**Check:**
- The OSACT 2022 `clean` score is the same as in `runs.csv` (tiny differences between GPU and CPU are fine).
- `tatweel` gives exactly the clean score, because our cleaning removes it.
- `words_changed` is lower for `digit` and `lookalike`, because not every word has a letter they can change. Mention this in the report.

## 7. Flow 3: fine-tune on OSACT 2020, then test again

Two fine-tunes for each of your 3 clean models, then the same test as step 6:

```bash
python src/finetune.py "results/checkpoints/shared_osact5_gru_full_seed*.pt"           # disguised OSACT 2020
python src/finetune.py "results/checkpoints/shared_osact5_gru_full_seed*.pt" --clean   # control: clean OSACT 2020
python src/robustness.py "results/checkpoints/finetuned*_osact5_gru_full_seed*.pt"
```

What `finetune.py` does:
- Starts from the clean model and trains on one disguised copy of every OSACT 2020 training tweet, offensive and normal alike. Each tweet gets one of 3 tricks (look-alike, dot, space) at 20% or 50% of its words. Digit and swap are never used here, so the test shows whether the model also handles tricks it never saw.
- Uses the model's own locked settings (same learning rate, dropout, epochs, patience). The best epoch is chosen on disguised copies of the OSACT 2020 val tweets. Test tweets are never used.
- `--clean` does the same on the clean OSACT 2020 tweets. It is needed because the fine-tune also teaches OSACT 2020 itself; the disguises' own effect = disguised fine-tune minus clean fine-tune.
- Saves `finetuned_osact5_<model>_full_seed<seed>.pt` and `finetunedclean_...`. The clean models are not changed. Running it again skips finished runs.

On Kaggle, the CNN-BiLSTM does steps 6 and 7 in `notebooks/cnn_bilstm_aravec_disguised.ipynb` (add the first notebook's output as an input). For the other models, copy its steps 4 to 9 and change `MODEL`.

**On Kaggle, download everything before the session ends:**

```bash
zip -r results.zip results
```

This includes the saved models, so the MARBERT zip will be large (9 models of about 650 MB). If it is too large, keep only seed 1 of the clean `.pt` files, which step 10 needs.

**Commit** `results/tables/runs.csv`, `results/tables/robustness.csv`, `results/runs/*.json` and `results/predictions/*.csv`. If GitHub Desktop shows a conflict in one of the tables, keep both sets of rows.

## 8. Measure MARBERT's lead (flows 1 and 2)

When the prediction files of all 4 models are in the repo, one person runs:

```bash
python src/gap_analysis.py
```

How to read `results/tables/gap.csv`:

| Column | Meaning |
|---|---|
| `gap` | MARBERT macro-F1 minus the small model's macro-F1. Below 0: the small model wins |
| `change` | Gap on disguised tweets minus gap on clean tweets. Below 0: the lead shrinks. Above 0: it grows |
| `change_low`, `change_high` | 95% range of the change |
| `clear` | True if that range does not include 0 |

Always read `big_f1` and `small_f1` next to the gap. A gap can shrink just because both models fail.

If some models are not ready yet, compare what you have: `python src/gap_analysis.py --small bilstm`.

The same comparison after fine-tuning: `python src/gap_analysis.py --recipe finetuned` (writes `gap_finetuned.csv`).

## 9. Who recovers most after fine-tuning (flow 3)

```bash
python src/recovery.py
```

It uses every model whose clean and fine-tuned predictions are there. How to read `results/tables/recovery.csv`:

| Column | Meaning |
|---|---|
| `lost` | What the disguise cost the clean model (flow 1 minus flow 2) |
| `gain` | Fine-tuned on disguised tweets minus the clean model, on the same tweets |
| `control` | Fine-tuned on clean OSACT 2020 minus the clean model |
| `effect`, `effect_low`, `effect_high` | `gain` minus `control`: what the disguises themselves added, with its 95% range |
| `trick_seen` | True for look-alike, dot and space (used in fine-tuning), False for digit and swap |
| `marbert_minus_this` | MARBERT's effect minus this model's. Above 0: MARBERT recovers more |
| `clear` | True if the 95% range of `effect` does not include 0 |

In the `clean` rows, an `effect` below 0 means fine-tuning on disguised tweets hurt normal spelling.

## 10. Speed, memory and size

One person collects the **seed 1** `.pt` file of every model (for example through Google Drive) in `results/checkpoints/`. Use the clean models (`shared_...`), not the fine-tuned ones: they are the same size and speed. Then, on one computer with other programs closed:

```bash
python src/benchmark.py "results/checkpoints/shared_osact5_*_full_seed1.pt"
```

Time all models in **one command**, because each run replaces `efficiency.csv`. Commit `efficiency.csv` and `machine.txt`.

## 11. What goes in the report

| Question | Where the answer is |
|---|---|
| RQ1: does the lead survive, and for which tricks? | `gap.csv`, `osact4` rows |
| RQ2: why? | `robustness.csv`: `unk_rate` (small models) and `pieces_per_tweet` (MARBERT) |
| RQ3: same pattern on other data? | `gap.csv`, `osact5` and `lhsab` rows |
| RQ4: who recovers most after fine-tuning, also on unseen tricks? | `recovery.csv`: `effect`, `trick_seen`, `marbert_minus_this` |
| RQ5: what does MARBERT cost? | `efficiency.csv` |
| Clean scores, mean and std over seeds | `runs.csv`, rows with `train_size` = full and `dataset` = osact5 |

## If time runs short

Cut in this order:
1. M5 (already optional).
2. MARBERT seeds 2 and 3 (clean and fine-tuned). Write this as a limitation.
3. L-HSAB and OSACT 2022 in the tests: add `--datasets osact4` to `robustness.py`, `gap_analysis.py` and `recovery.py`. RQ3 then becomes future work.
4. The control runs (`--clean`) for seeds 2 and 3. Never drop the control completely: without it, flow 3 cannot tell the disguises apart from simply seeing OSACT 2020.

Never cut GRU, MARBERT or one of the other two models: the course option needs 4.

## Common problems

| Problem | Fix |
|---|---|
| `FileNotFoundError: data/processed/...` | Do step 2, and run from the repository folder |
| `FileNotFoundError: ...full_uni_cbow_300_twitter.mdl` | Do step 3 |
| `Unknown model 'gru'` or `'marbert'` | Add it to the last line of `src/models/__init__.py` |
| `CUDA out of memory` | Set `batch_size: 16` in `configs/marbert.yaml`, for all 3 seeds |
| MARBERT error that asks for `torch` 2.6 or newer | `pip install -U torch`, then restart the notebook |
| `No checkpoints found` | Check the name in `results/checkpoints/`, and keep the quotes around the path |
| `No predictions for ...` | Run step 6 for that model first, or pull the teammate's files |
| `STOP: the disguised tweets ... differ` | Pull the latest code (`src/disguise.py`, `src/DataHandling/preprocess.py`, `data/disguised_fingerprints.json`) |
| `recovery.py` says a model is not ready | Run step 7 for it: both fine-tunes and `robustness.py` on the `finetuned*` models |
