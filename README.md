# Lightweight Arabic Offensive Tweet Detection

Comparing small sequence models (GRU, BiLSTM, CNN-BiLSTM with AraVec embeddings) with MARBERT for real-time Arabic offensive tweet detection. We report macro-F1 together with CPU latency, memory and model size, using full and low-data (500 / 1,000 tweets) training sets.

- Project plan: [docs/project_plan.md](docs/project_plan.md)
- Framework guide: [docs/framework_guide.md](docs/framework_guide.md)

## Repository structure

```
arabic-offensive-detection/
├── configs/
│   ├── base.yaml          # settings shared by all models
│   ├── template.yaml      # copy this for a new model
│   └── <model>.yaml       # one file per model (you create these)
├── data/
│   ├── raw/               # original files (not committed)
│   └── processed/         # <dataset>_{train,val,test}.csv with columns tweet,label,raw (not committed)
├── docs/                  # project plan, framework guide
├── embeddings/            # pretrained word vectors, e.g. AraVec (not committed)
├── notebooks/             # Colab / Kaggle notebooks
├── report/
├── results/
│   ├── tables/runs.csv    # one row per run, every model
│   ├── tables/efficiency.csv
│   ├── tables/data_stats.csv
│   ├── runs/              # full details of each run (JSON)
│   └── checkpoints/       # saved models (not committed)
└── src/
    ├── run.py             # train + test ONE model  <- the script you run
    ├── benchmark.py       # CPU speed / memory / size of saved models
    ├── DataHandling/
    │   ├── data_prep.py   # download + clean datasets -> data/processed/<name>_{train,val,test}.csv
    │   ├── preprocess.py  # Arabic text normalisation
    │   ├── DataLoaders.py # load train / val / test, low-data samples
    │   └── embeddings.py  # vocabulary + AraVec embedding matrix
    ├── trainer.py         # the shared training loop (early stopping, class weights)
    ├── metrics.py         # macro-F1, offensive F1, accuracy, confusion matrix
    └── models/
        ├── __init__.py    # model registry
        ├── base.py        # BaseModel: the interface every model follows
        ├── aravec_base.py # AraVecModel: shared vocabulary/AraVec code for GRU, BiLSTM, CNN-BiLSTM
        ├── template.py    # copy this to add a new model
        └── <model>.py     # your models (one file each)
```

How the framework works and how to add a model: [docs/framework_guide.md](docs/framework_guide.md)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

`src/DataHandling/data_prep.py` downloads the datasets from the Hugging Face Hub and writes each dataset to `data/processed/<name>_train.csv`, `_val.csv` and `_test.csv` with columns `tweet`, `label` and `raw`. The Hub copies of OSACT 2020 / 2022 have no test labels, so the official dev split is our test set and 20% of train is our val set. Test tweets that also appear in any train or val file are removed. Sizes go to `results/tables/data_stats.csv`.

| Name in code | Dataset | Role |
|---|---|---|
| `osact5` | OSACT 2022 | Main dataset |
| `osact4` | OSACT 2020 | Second dataset |
| `lhsab` | L-HSAB | Unseen-data test set (test only) |

Datasets, embeddings and checkpoints are not committed. AraVec (Twitter CBOW 300, unigrams) goes in `embeddings/aravec/`; the real-run notebook downloads it.

## Running

Run all commands from the repository root.

```bash
python src/DataHandling/data_prep.py                               # once
python src/run.py --config configs/my_model.yaml                   # full data, seed 1
python src/run.py --config configs/my_model.yaml --seed 2 --train_size 500
python src/benchmark.py results/checkpoints/osact5_*_full_seed1.pt # timing, same machine for all
```

## Team workflow

- Pull before you start working, commit small changes with clear messages, push when done.
- Do not commit data, embeddings or model checkpoints (see `.gitignore`).
- Record the machine used for timing (CPU model, RAM) in `results/tables/machine.txt`.
