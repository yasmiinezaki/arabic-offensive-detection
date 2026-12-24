import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so src/ is on the path when run as a script
from DataHandling.preprocess import normalise
from datasets import load_dataset

from DataHandling.DataLoaders import PREPROCESSING, PROCESSED_PATH

OUT = Path(PROCESSED_PATH)
STATS = Path(f"results/tables/data_stats_{PREPROCESSING}.csv" if PREPROCESSING else "results/tables/data_stats.csv")
LABEL_COLUMN = "label"
TWEET_COLUMN = "tweet"
RAW_COLUMN = "raw"
COLUMNS = [TWEET_COLUMN, LABEL_COLUMN, RAW_COLUMN]
VAL_SIZE = 0.2
SEED = 1


# Every loader returns {"train": df, "test": df} (or only "test") with columns = tweet, label [0, 1]
def load_osact5() -> dict:
    # load osact5 dataset
    ds = load_dataset("arbml/osact5_hatespeech")
    out = {}
    # our dataset is divided into train and validation
    # we will take the train and split it to train and validation 
    # and the validation will be our test set
    for web_name, new_name in (("train", "train"), ("validation", "test")):
        df = ds[web_name].to_pandas()
        feature = ds[web_name].features["off"]
        # some splits store a class id (0,1), others the text itself (OFF, NOT_OFF)
        if hasattr(feature, "int2str"):  
            df["off"] = df["off"].map(feature.int2str)  # class id -> "OFF" / "NOT_OFF"
        # Map every label to its corresponding columns
        df[LABEL_COLUMN] = df["off"].map({"NOT_OFF": 0, "OFF": 1})
        #assert that no values other that off and not_off exist
        out[new_name] = df[[TWEET_COLUMN, LABEL_COLUMN]]
    return out


def load_osact4() -> dict:
    ds = load_dataset("arbml/OSACT4_hatespeech")
    out = {}
    # our dataset is divided into train and validation
    # we will take the train and split it to train and validation 
    # and the validation will be our test set
    for web_name, new_name in (("train", "train"), ("validation", "test")):  # official dev = our test
        df = ds[web_name].to_pandas()
        # this dataset label is already stored as 0,1
        df[LABEL_COLUMN] = df["offensive"]
        out[new_name] = df[[TWEET_COLUMN, LABEL_COLUMN]]
    return out


# Unseen-data test set, so only a test split.
def load_lhsab() -> dict:
    ds = load_dataset("arbml/L_HSAB")
    # the lhsab contains only a train split that we will use it at test set 
    df = ds["train"].to_pandas()
    # The web copy is UTF-8 text that was wrongly decoded as latin-1; undo that.
    df[TWEET_COLUMN] = df["Tweet"].map(lambda t: t.encode("latin-1").decode("utf-8"))
    # 1 = abusive, 2 = hate, 3 = normal (0 is an unused null class)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].map({1: 1, 2: 1, 3: 0})
    df = df.dropna(subset=[LABEL_COLUMN])  # drop the unused 0 class (map turns it into NaN)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    return {"test": df[[TWEET_COLUMN, LABEL_COLUMN]]}


# our callbacks
LOADERS = {"osact5": load_osact5, "osact4": load_osact4, "lhsab": load_lhsab}

# iterate on tweets and normalize it (remove any unwanted chars)
def clean(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()  # don't change the caller's table

    # save the original
    result[RAW_COLUMN] = table[TWEET_COLUMN].astype(str)       
    # clean each tweet
    result[TWEET_COLUMN] = table[TWEET_COLUMN].map(normalise)

    # remove empty tweets
    not_empty_tweets = result[TWEET_COLUMN] != ""
    result = result[not_empty_tweets]                                   

    # remove repeats
    result = result.drop_duplicates(subset=TWEET_COLUMN)        
    # renumber rows 
    return result.reset_index(drop=True)                        

# Split train 80/20 into train/val, keeping the same offensive ratio in both.
def split_train(splits: dict) -> dict:
    # for test only datasets ex: (lhsab)
    if "train" not in splits:
        return splits
    train, val = train_test_split(splits["train"], test_size=VAL_SIZE,
                                  stratify=splits["train"][LABEL_COLUMN], random_state=SEED)
    # **splits keeps the 'test' split as it is
    return {**splits, "train": train, "val": val}


# Make sure to remove any duplicate tweets from all sets
def drop_seen_test_tweets() -> None:
    seen_tweets = set()
    # Collect all seen tweets from train/val
    for path in list(OUT.glob("*_train.csv")) + list(OUT.glob("*_val.csv")):
        seen_tweets.update(set(pd.read_csv(path)[TWEET_COLUMN].astype(str)))
    # Remove the existing seen tweets from test
    for path in sorted(OUT.glob("*_test.csv")):
        test = pd.read_csv(path)
        in_seen = test[TWEET_COLUMN].astype(str).isin(seen_tweets)
        print(f"{path.stem}: dropped {in_seen.sum()} tweets also in a train/val set")
        # rewrite the test file without seen tweets in train/val
        test[~in_seen].to_csv(path, index=False)

# we need to print common statistics 
# dataset : dataset name
# split : train/val/test
# size : number of tweets
# offensive : number of offensive tweets
# not_offensive : number of non-offensive tweets
# offensive_% : percent offensive
# avg_words : average words per tweet
def stats(name: str, split: str, df: pd.DataFrame) -> dict:
    n_total = len(df)
    n_offensive = int((df[LABEL_COLUMN] == 1).sum())
    return {
        "dataset": name, "split": split, "size": n_total,
        "offensive": n_offensive,
        "not_offensive": n_total - n_offensive,
        "offensive_%": round(100 * (n_offensive / n_total), 2),
        "avg_words": round(df[TWEET_COLUMN].astype(str).str.split().str.len().mean(), 2),
    }

# Rewrite the stats table from every processed file.
def save_stats() -> None:
    rows = []
    #iterate on all the file we have and append their stats to the STATS file 
    for path in sorted(OUT.glob("*_*.csv")):
        name, split = path.stem.rsplit("_", 1)
        rows.append(stats(name, split, pd.read_csv(path)))
    STATS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(STATS, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


# test Data processing
def main():
    ap = argparse.ArgumentParser()
    # give the model the datasets names
    ap.add_argument("--datasets", nargs="+", default=list(LOADERS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        # clean every split of the dataset
        splits = {}
        for key, data in LOADERS[name]().items():
            splits[key] = clean(data)
        for key, data in split_train(splits).items():  # key is train / val / test
            data[COLUMNS].to_csv(OUT / f"{name}_{key}.csv", index=False)
    drop_seen_test_tweets()
    save_stats()


if __name__ == "__main__":
    main()
