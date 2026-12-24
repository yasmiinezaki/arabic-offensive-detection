import pandas as pd

PROCESSED_PATH = "data/processed"


# read one processed csv; empty tweets come back as "" instead of NaN
def _read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["tweet"] = df["tweet"].fillna("").astype(str)
    return df

# loads train/val/test splits for a dataset (ex: OSACT2022)
# we have an optional list of extra test datasets to include (ex: test of OSACT2020)
def load_splits(dataset_name: str, extra_test=()) -> dict:
    splits = {}
    for split in ("train", "val", "test"):
        splits[split] = _read(f"{PROCESSED_PATH}/{dataset_name}_{split}.csv")

    for name in extra_test or []:
        splits[name] = _read(f"{PROCESSED_PATH}/{name}_test.csv")
        
    return splits
