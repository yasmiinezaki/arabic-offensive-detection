# Lightweight Arabic Offensive Tweet Detection

Comparing small sequence models (GRU, BiLSTM, CNN-BiLSTM with AraVec embeddings) with MARBERT for real-time Arabic offensive tweet detection. We report macro-F1 together with CPU latency, memory and model size, using full and low-data (500 / 1,000 tweets) training sets.

- Project plan: [docs/project_plan.md](docs/project_plan.md)
- Step-by-step work plan: [docs/work_plan.md](docs/work_plan.md)

## Repository structure

```
arabic-offensive-detection/
├── configs/            # experiment settings (YAML)
├── data/
│   ├── raw/            # original dataset files (not committed)
│   ├── processed/      # train/dev/test CSVs: id,text,label (not committed)
│   └── subsets/        # tweet IDs of the 500 / 1,000 low-data subsets
├── docs/               # project plan and work plan
├── embeddings/         # AraVec model files (not committed)
├── notebooks/          # Colab / Kaggle notebooks
├── report/             # final report and slides
├── results/
│   ├── checkpoints/    # saved models (not committed)
│   ├── figures/        # plots for the report
│   └── tables/         # results and efficiency CSVs
└── src/
    ├── data_prep.py    # Step 2-3: convert datasets, remove duplicates, statistics
    ├── preprocess.py   # Step 4: Arabic text normalisation
    ├── subsets.py      # Step 5: stratified low-data subsets
    ├── embeddings.py   # Step 6: vocabulary + AraVec embedding matrix
    ├── models.py       # Step 7: GRU, BiLSTM, CNN-BiLSTM
    ├── train_rnn.py    # Step 7: train recurrent models
    ├── train_bert.py   # Step 8: fine-tune MARBERT
    ├── evaluate.py     # metrics (macro-F1, per-class F1, confusion matrix)
    └── benchmark.py    # Step 10: latency, memory, size
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

| Dataset | Role | Put files in |
|---|---|---|
| OSACT 2022 (OSACT5) | Main dataset | `data/raw/osact2022/` |
| OSACT 2020 (OSACT4) | Second dataset | `data/raw/osact2020/` |
| L-HSAB | Unseen-data test set | `data/raw/lhsab/` |

Datasets and embeddings are not committed because of size and licence terms. Each team member downloads them locally.

## Running (once implemented)

```bash
python src/data_prep.py
python src/subsets.py --dataset osact2022 --sizes 500 1000 --seeds 1 2 3
python src/train_rnn.py --config configs/rnn.yaml --model bilstm --seed 1
python src/train_bert.py --config configs/bert.yaml --seed 1
python src/benchmark.py --models gru bilstm cnn_bilstm marbert
```

## Team workflow

- Pull before you start working, commit small changes with clear messages, push when done.
- Do not commit data, embeddings or model checkpoints (see `.gitignore`).
- Record the machine used for timing (CPU model, RAM) in `results/tables/machine.txt`.
