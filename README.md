# Arabic Offensive Tweet Detection under Disguised Spelling

Does MARBERT's accuracy lead over small sequence models (GRU, BiLSTM, CNN-BiLSTM with AraVec embeddings) survive when Arabic words are disguised by spelling tricks? We train on clean OSACT 2022 tweets and test every model on clean and disguised OSACT 2020 tweets; then we fine-tune each model on disguised OSACT 2020 training tweets (with a clean fine-tune as control) and test again. We report macro-F1 together with CPU latency, memory and model size.

- Project plan: [docs/project_plan.md](docs/project_plan.md)
- **Step-by-step instructions (data, training, testing): [docs/step_by_step.md](docs/step_by_step.md)**
- Framework guide: [docs/framework_guide.md](docs/framework_guide.md)

## Repository structure

```
arabic-offensive-detection/
├── configs/
│   ├── base.yaml          # settings shared by all models
│   └── <model>.yaml       # one file per model (you create these)
├── data/
│   ├── raw/               # original files (not committed)
│   └── processed/         # <dataset>_{train,val,test}.csv with columns tweet,label,raw (not committed)
├── docs/                  # project plan, step-by-step instructions, framework guide
├── embeddings/            # pretrained word vectors, e.g. AraVec (not committed)
├── notebooks/             # Kaggle notebooks (e.g. marbert_real.ipynb: all 3 flows for MARBERT)
├── report/
├── results/
│   ├── tables/runs.csv    # one row per run, every model
│   ├── tables/efficiency.csv
│   ├── tables/data_stats.csv
│   ├── tables/robustness.csv   # scores on disguised tweets
│   ├── tables/gap.csv          # MARBERT lead per trick
│   ├── tables/recovery.csv     # gain after fine-tuning on disguised tweets
│   ├── predictions/       # prediction for every test tweet (CSV)
│   ├── runs/              # full details of each run (JSON)
│   └── checkpoints/       # saved models (not committed)
└── src/
    ├── run.py             # train + test ONE model  <- the script you run
    ├── disguise.py        # the spelling tricks
    ├── robustness.py      # test saved models on clean and disguised tweets (no training)
    ├── recognizer.py      # word recogniser that repairs disguised words before the classifier
    ├── finetune.py        # flow 3: fine-tune saved models on disguised (or clean) OSACT 2020
    ├── recovery.py        # flow 3: what fine-tuning won back, per model and trick
    ├── gap_analysis.py    # MARBERT lead per trick, with 95% ranges
    ├── benchmark.py       # CPU speed / memory / size of saved models
    ├── explain.py         # word importance (word removal): is a disguised offensive word still seen?
    ├── plots.py           # all comparison figures -> results/figures/
    ├── offensive_catch.py # are disguised offensive words still used to flag the tweet? -> results/tables/offensive_catch.csv
    ├── pipeline_plots.py  # per-step figures (data, cleaning, disguise) -> results/figures/pipeline/
    ├── DataHandling/
    │   ├── data_prep.py   # download + clean datasets -> data/processed/<name>_{train,val,test}.csv
    │   ├── preprocess.py  # Arabic text normalisation
    │   ├── DataLoaders.py # load train / val / test
    │   └── embeddings.py  # vocabulary + AraVec embedding matrix
    ├── trainer.py         # the shared training loop (early stopping, class weights)
    ├── utils.py           # config, seed, run names, saving runs
    ├── notebook_helpers.py # the steps the notebooks share (data, AraVec, tuning, results, zip)
    ├── metrics.py         # macro-F1, offensive F1, accuracy, confusion matrix
    └── models/
        ├── __init__.py    # model registry
        ├── base.py        # BaseModel: the interface every model follows
        ├── aravec_base.py # AraVecModel: shared vocabulary/AraVec code for GRU, BiLSTM, CNN-BiLSTM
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
python src/run.py --config configs/my_model.yaml --seed 2           # other seeds
python src/robustness.py "results/checkpoints/shared_osact5_*_full_seed*.pt"  # flows 1-2: clean + disguised tests
python src/recognizer.py --config configs/recognizer.yaml          # train the word recogniser
python src/robustness.py "results/checkpoints/shared_osact5_*_full_seed*.pt" --recognizer results/checkpoints/recognizer_osact5_seed1.pt  # same tests, words repaired first (also --backoff dictionary, --keep-real)
python src/finetune.py "results/checkpoints/shared_osact5_*_full_seed*.pt"   # flow 3: fine-tune on disguised OSACT 2020
python src/finetune.py "results/checkpoints/shared_osact5_*_full_seed*.pt" --clean  # flow 3 control
python src/robustness.py "results/checkpoints/finetuned*_osact5_*_full_seed*.pt"    # flow 3 test
python src/gap_analysis.py                                         # MARBERT lead per trick
python src/recovery.py                                             # who recovers most after fine-tuning
python src/benchmark.py results/checkpoints/shared_osact5_*_full_seed1.pt # timing, same machine for all
python src/explain.py "results/checkpoints/shared_osact5_*_full_seed1.pt"  # word importance (any model)
python src/plots.py                                                # all figures, from the pushed tables only
python src/pipeline_plots.py                                       # per-step figures (needs the processed data + one shared checkpoint)
```

## Team workflow

- Pull before you start working, commit small changes with clear messages, push when done.
- Do not commit data, embeddings or model checkpoints (see `.gitignore`).
- Record the machine used for timing (CPU model, RAM) in `results/tables/machine.txt`.
