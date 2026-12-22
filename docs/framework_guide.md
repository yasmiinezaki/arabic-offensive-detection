# Framework Guide

How the training and testing code is organised, and how to add a new model.

## 1. The idea

- The framework contains **no models**. The team writes each model in its own file.
- Every model is trained, tested, saved and timed **the same way**.
- A model only decides two things: **how to build its network** and **how to turn tweets into tensors**.
- Everything else lives in shared files that nobody needs to touch: data splits, training loop, early stopping, metrics, saving and timing.

## 2. The big picture

```mermaid
flowchart LR
    A["configs/base.yaml<br/>+ configs/&lt;model&gt;.yaml"] --> R["run.py"]
    D["data/processed/*.csv"] --> S["DataHandling/DataLoaders.py<br/>train / val / test"]
    S --> R
    R --> M["models/&lt;model&gt;.py<br/>build() + encode()"]
    M --> T["trainer.py<br/>shared training loop"]
    T --> R
    R --> E["metrics.py<br/>macro-F1, offensive F1"]
    E --> O1["results/tables/runs.csv"]
    R --> O2["results/checkpoints/*.pt"]
    O2 --> B["benchmark.py<br/>CPU speed, RAM, size"]
    B --> O3["results/tables/efficiency.csv"]
```

**Before the first run:** run `python src/DataHandling/data_prep.py` once (and again after any change to `preprocess.py`). It creates `data/processed/<name>_train.csv`, `_val.csv` and `_test.csv` for `osact5` and `osact4`, and `lhsab_test.csv` (test only). Columns: `tweet` (cleaned), `label` (1 = offensive, 0 = not offensive) and `raw` (the original text, used only by `benchmark.py`).

- **Test set:** the Hugging Face copies of OSACT 2020 / 2022 have no test labels, so the **official dev split is our test set**.
- **Val set:** 20% of the official train split (stratified), made once by `data_prep.py`.
- Test tweets that also appear in any dataset's train or val file are removed, so every test set is unseen for every model.
- The sizes and offensive share of every file go to `results/tables/data_stats.csv`.

What happens when you run `python src/run.py --config configs/my_model.yaml`:

1. **Config:** `run.py` reads `base.yaml`, then `my_model.yaml` on top (model settings win), then any command-line options (`--seed`, `--train_size`, `--dataset`).
2. **Data:** `load_splits()` in `DataHandling/DataLoaders.py` reads `data/processed/osact5_train.csv`, `_val.csv` and `_test.csv`.
   - The **val set** is used for early stopping. In full-data runs it is the whole val file.
   - If `train_size` is 500 or 1000, `limit_data()` samples that many tweets from train with the same class balance, and (with `val_size: auto`) a val sample of a quarter of that size, so a "500 tweets" run uses 500 + 125 labelled tweets. The samples change with the seed.
   - It also reads `<name>_test.csv` for every `extra_test` dataset (L-HSAB).
3. **Model:** the registry finds the class registered as `my_model` in `models/my_model.py`.
4. **Training:** `build()` makes the vocabulary and network (timed as `setup_seconds`), then `trainer.py` trains with class weights, picks the epoch with the best val macro-F1, and stops early when val stops improving (timed as `train_seconds`).
5. **Testing:** the model is tested on the test set and on every `extra_test` dataset (L-HSAB).
6. **Saving:** one row per test set is added to `results/tables/runs.csv`, full details (incl. split sizes, vocabulary size and OOV rates) go to `results/runs/<run>.json`, and the model goes to `results/checkpoints/<run>.pt`.

## 3. Where everything is

| File | What it does | Do you edit it? |
|---|---|---|
| `src/DataHandling/data_prep.py` | Downloads, cleans and splits the datasets into `data/processed/` | Only to add a dataset |
| `src/DataHandling/preprocess.py` | Arabic text normalisation | Team decision only |
| `src/run.py` | Train + test one model with one setting | No |
| `src/DataHandling/DataLoaders.py` | `load_splits()` for train / val / test, `limit_data()` for low-data runs | No |
| `src/DataHandling/embeddings.py` | `build_vocab()`, AraVec matrix, `encode()`, `unk_rate()` helpers | No |
| `src/trainer.py` | Shared training loop | No |
| `src/metrics.py` | Shared metrics | No |
| `src/benchmark.py` | CPU latency, RAM and file size | No |
| `src/models/base.py` | `BaseModel`, the interface all models follow | No |
| `src/models/aravec_base.py` | `AraVecModel`: vocabulary, AraVec, encoding and OOV numbers for the word-level models | No |
| `src/models/__init__.py` | Registry: list of all models | Add one import per new model |
| `src/models/template.py` | Empty starting point for a new model | Copy it |
| `src/models/<model>.py` | Your models, one file each | Yes |
| `configs/base.yaml` | Shared settings (batch size, epochs, patience, ...) | Team decision only |
| `configs/template.yaml` | Empty starting config | Copy it |
| `configs/<model>.yaml` | One model's settings | Yes |

## 4. The model interface

**AraVec models (GRU, BiLSTM, CNN-BiLSTM)** extend `AraVecModel` and write only the network:

```python
@register("my_rnn")
class MyRNN(AraVecModel):

    def make_net(self, embeddings):
        # embeddings: [vocab_size, 300] AraVec matrix, already matched to the vocabulary
        return MyRNNNet(embeddings, self.cfg["hidden_size"], ...)
```

`AraVecModel` reads `embedding_path`, `embedding_dim`, `freeze_embeddings`, `min_word_count` and `aravec_top_n` from the config (see `configs/cnn_bilstm.yaml`). The vocabulary holds training words seen `min_word_count` times, training words AraVec knows, and the `aravec_top_n` most frequent AraVec words. See `src/models/cnn_bilstm.py` for a full example; use `pack_padded_sequence` in recurrent layers so padding does not change the output.

**Any other model (e.g. MARBERT)** extends `BaseModel` and fills in two methods:

```python
@register("my_model")               # the name used in configs: model: my_model
class MyModel(BaseModel):

    def build(self, train_texts):
        # make the vocabulary / tokenizer from the training tweets
        # return a torch.nn.Module
        ...

    def encode(self, texts):
        # turn a list of tweets into a dict of tensors, e.g. {"x": tensor}
        # the dict keys must match the network's forward(...) arguments
        ...
```

Rules for the network:
- `forward(**batch)` returns **logits of shape [batch, 2]** (0 = not offensive, 1 = offensive).
- Hugging Face models are fine too: they return an object with `.logits`, which the trainer handles.

What your model can use from `BaseModel`:

| Name | What it is |
|---|---|
| `self.cfg` | All settings: `base.yaml` + your config + command-line options, e.g. `self.cfg["max_len"]` |
| `self.device` | `"cuda"` on a GPU (Colab / Kaggle), otherwise `"cpu"`. The trainer moves tensors for you |
| `self.net` | The network returned by `build()` |
| `self.info` | A dict saved in the run JSON under `model_info`; put things like vocabulary size here |
| `report(splits)` | Optional override: extra numbers per split for the run JSON (`AraVecModel` adds `<unk>` rates) |
| `fit`, `predict`, `save`, `load`, `num_parameters` | Shared. Do not override them |

Anything you store on `self` in `build()` (vocabulary, tokenizer, embeddings) is saved with the model, so `predict()` works after loading.

## 5. Adding a new model (4 steps)

1. Copy `src/models/template.py` to `src/models/my_model.py` and change `@register("my_model")` (for an AraVec model, copy `cnn_bilstm.py` instead and change the network).
2. Add it to the import line at the bottom of `src/models/__init__.py`:
   `from models import my_model`
3. Copy `configs/template.yaml` to `configs/my_model.yaml` and set:
   ```yaml
   model: my_model
   hidden_size: 128   # any settings your model reads from self.cfg["hidden_size"]
   ```
4. Run it: `python src/run.py --config configs/my_model.yaml`

## 6. Shared settings (`configs/base.yaml`)

| Setting | Default | Meaning |
|---|---|---|
| `dataset` | `osact5` | Training dataset |
| `extra_test` | `[lhsab]` | Unseen datasets that are also tested |
| `train_size` | `full` | `full`, `500`, `1000` or any number of tweets |
| `val_size` | `auto` | Val tweets for early stopping: `auto` (all for full data, `train_size / 4` for low-data), `full` or a number |
| `seed` | `1` | Random seed (use 1, 2, 3) |
| `batch_size` | `64` | Tweets per training step |
| `epochs` | `20` | Maximum epochs. Early stopping usually ends RNN runs much sooner |
| `learning_rate` | `0.001` | AdamW learning rate |
| `weight_decay` | `0.0` | AdamW weight decay |
| `warmup_ratio` | `0.0` | Learning-rate warm-up (e.g. `0.1` for BERT models). Warm-up and decay are spread over `epochs`, so with warm-up also set your own `epochs` (e.g. `5`) |
| `patience` | `3` | Epochs without val improvement before stopping; the weights of the best epoch are kept. The value comes from the training recipe in `project_plan.md` |
| `class_weights` | `true` | Give the rare offensive class more weight in the loss |
| `max_len` | `64` | Max tokens per tweet (use it in `encode()`) |

Override any of these in your own config, e.g. `learning_rate: 2.0e-5` for a Transformer.

## 7. Outputs of a run

The run name is `<recipe>_<dataset>_<model>_<train_size>_seed<seed>`, e.g. `shared_osact5_my_model_full_seed2`. `recipe` comes from `configs/base.yaml`: `shared` is the training recipe all 4 models follow (`project_plan.md`, *Training recipe*); `prelim` marks the early BiLSTM runs made before it was agreed.

| File | Contents |
|---|---|
| `results/tables/runs.csv` | One row per test set: run, recipe, dataset, model, train size, seed, test set, macro-F1, offensive F1, accuracy, parameters, training seconds |
| `results/runs/<run>.json` | Full config, split sizes, `model_info` (setup/training seconds, vocabulary size, OOV and `<unk>` rates), per-epoch loss and val macro-F1, confusion matrices |
| `results/checkpoints/<run>.pt` | Saved model, used by `benchmark.py` |
| `results/tables/efficiency.csv` | From `benchmark.py`: parameters, file size, RAM after loading, peak RAM, median and p95 CPU ms per raw tweet (cleaning included, batch size 1), GPU tweets/s at batch size 64 |
| `results/tables/machine.txt` | The machine the timing ran on |

## 8. Common commands

Run everything from the repository root.

```bash
# full data, seed 1
python src/run.py --config configs/my_model.yaml

# low-data run (val shrinks to 125 tweets automatically)
python src/run.py --config configs/my_model.yaml --train_size 500 --seed 2

# other training dataset
python src/run.py --config configs/my_model.yaml --dataset osact4

# timing: all saved full-data models, on ONE machine, one CPU thread
python src/benchmark.py results/checkpoints/shared_osact5_*_full_seed1.pt
```

## 9. Troubleshooting

| Error | Fix |
|---|---|
| `Unknown model '...'` | The name in the config must match `@register("...")`, and the file must be imported in `models/__init__.py` |
| `FileNotFoundError: data/processed/...` | Run `python src/DataHandling/data_prep.py` first, from the repository root |
| `NotImplementedError` | A TODO in your model file is not filled in yet |
| Shape error in the loss | `forward()` must return logits of shape `[batch_size, 2]` |
| `unexpected keyword argument` in `forward()` | The keys returned by `encode()` must match the argument names of `forward()` |

## 10. Team rules

- Do not change `base.yaml`, `DataHandling/`, `trainer.py` or `metrics.py` without telling the team, because every result depends on them.
- Use seeds 1, 2 and 3 for every setting.
- Commit `results/tables/runs.csv` after your runs (if GitHub Desktop shows a conflict in it, keep both sets of rows). Checkpoints stay local.
- Run `benchmark.py` for all models on the same machine, and commit `machine.txt` with the results.
