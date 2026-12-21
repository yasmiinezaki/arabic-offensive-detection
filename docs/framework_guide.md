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

**Before the first run:** run `python src/DataHandling/data_prep.py` once. It creates `data/processed/<name>_train.csv`, `_val.csv` and `_test.csv` with two columns, `tweet` and `label` (1 = offensive, 0 = not offensive), for `osact5` and `osact4`, and `lhsab_test.csv` (test only).

What happens when you run `python src/run.py --config configs/my_model.yaml`:

1. **Config:** `run.py` reads `base.yaml`, then `my_model.yaml` on top (model settings win), then any command-line options (`--seed`, `--train_size`, `--dataset`).
2. **Data:** `load_splits()` in `DataHandling/DataLoaders.py` reads `data/processed/osact5_train.csv`, `_val.csv` and `_test.csv`.
   - The **val set** (20% of the original training data, made once by `data_prep.py`) is used for early stopping. It never changes between runs.
   - If `train_size` is 500 or 1000, `run.py` samples that many tweets from train with the same class balance. The sample changes with the seed.
   - `run.py` also reads `<name>_test.csv` for every `extra_test` dataset (L-HSAB).
3. **Model:** the registry finds the class registered as `my_model` in `models/my_model.py`.
4. **Training:** `trainer.py` trains with class weights, picks the epoch with the best val macro-F1, and stops early when val stops improving.
5. **Testing:** the model is tested on the test set and on every `extra_test` dataset (L-HSAB).
6. **Saving:** one row per test set is added to `results/tables/runs.csv`, full details go to `results/runs/<run>.json`, and the model goes to `results/checkpoints/<run>.pt`.

## 3. Where everything is

| File | What it does | Do you edit it? |
|---|---|---|
| `src/DataHandling/data_prep.py` | Downloads, cleans and splits the datasets into `data/processed/` | Only to add a dataset |
| `src/DataHandling/preprocess.py` | Arabic text normalisation | Team decision only |
| `src/run.py` | Train + test one model with one setting | No |
| `src/DataHandling/DataLoaders.py` | `load_splits()` for train / val / test, plus `get_embedding()` and `get_loaders()` helpers | No |
| `src/DataHandling/embeddings.py` | `build_vocab()`, AraVec matrix, `encode()` helpers your model can use | No |
| `src/trainer.py` | Shared training loop | No |
| `src/metrics.py` | Shared metrics | No |
| `src/benchmark.py` | CPU latency, RAM and file size | No |
| `src/models/base.py` | `BaseModel`, the interface all models follow | No |
| `src/models/__init__.py` | Registry: list of all models | Add one import per new model |
| `src/models/template.py` | Empty starting point for a new model | Copy it |
| `src/models/<model>.py` | Your models, one file each | Yes |
| `configs/base.yaml` | Shared settings (batch size, epochs, patience, ...) | Team decision only |
| `configs/template.yaml` | Empty starting config | Copy it |
| `configs/<model>.yaml` | One model's settings | Yes |

## 4. The model interface

Every model is a class that extends `BaseModel` and fills in two methods:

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
| `fit`, `predict`, `save`, `load`, `num_parameters` | Shared. Do not override them |

Anything you store on `self` in `build()` (vocabulary, tokenizer, embeddings) is saved with the model, so `predict()` works after loading.

## 5. Adding a new model (4 steps)

1. Copy `src/models/template.py` to `src/models/my_model.py` and change `@register("my_model")`.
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
| `seed` | `1` | Random seed (use 1, 2, 3) |
| `batch_size` | `64` | Tweets per training step |
| `epochs` | `20` | Maximum epochs |
| `learning_rate` | `0.001` | AdamW learning rate |
| `weight_decay` | `0.0` | AdamW weight decay |
| `warmup_ratio` | `0.0` | Learning-rate warm-up (e.g. `0.1` for BERT models) |
| `patience` | `3` | Epochs without val improvement before stopping |
| `class_weights` | `true` | Give the rare offensive class more weight in the loss |
| `max_len` | `64` | Max tokens per tweet (use it in `encode()`) |

Override any of these in your own config, e.g. `learning_rate: 2.0e-5` for a Transformer.

## 7. Outputs of a run

The run name is `<dataset>_<model>_<train_size>_seed<seed>`, e.g. `osact5_my_model_500_seed2`.

| File | Contents |
|---|---|
| `results/tables/runs.csv` | One row per test set: run, dataset, model, train size, seed, test set, macro-F1, offensive F1, accuracy, parameters, training seconds |
| `results/runs/<run>.json` | Full config, per-epoch loss and val macro-F1, confusion matrices |
| `results/checkpoints/<run>.pt` | Saved model, used by `benchmark.py` |
| `results/tables/efficiency.csv` | From `benchmark.py`: parameters, file size, RAM, median and p95 ms per tweet |
| `results/tables/machine.txt` | The machine the timing ran on |

## 8. Common commands

Run everything from the repository root.

```bash
# full data, seed 1
python src/run.py --config configs/my_model.yaml

# low-data run
python src/run.py --config configs/my_model.yaml --train_size 500 --seed 2

# other training dataset
python src/run.py --config configs/my_model.yaml --dataset osact4

# timing: all saved full-data models, on ONE machine, one CPU thread
python src/benchmark.py results/checkpoints/osact5_*_full_seed1.pt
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
