"""Prove that everyone trains and tests on exactly the same tweets.

A fingerprint is a code computed from a whole file: every tweet, every label and their order.
If one letter differs, the fingerprint differs. The team's fingerprints are in data/fingerprints.json;
run.py and tune.py stop if a computer's files do not match them.
The disguised tweets are checked in the same way (data/disguised_fingerprints.json) by finetune.py and robustness.py.

  python src/DataHandling/fingerprint.py            compare this computer's files with the team's
  python src/DataHandling/fingerprint.py --create   replace the team's fingerprints (team decision only)
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so src/ is on the path when run as a script
from DataHandling.DataLoaders import PREPROCESSING, PROCESSED_PATH

PROCESSED = Path(PROCESSED_PATH)
REFERENCE = Path(f"data/fingerprints_{PREPROCESSING}.json" if PREPROCESSING else "data/fingerprints.json")
DISGUISED = Path(f"data/disguised_fingerprints_{PREPROCESSING}.json" if PREPROCESSING
                 else "data/disguised_fingerprints.json")


def fingerprint(path) -> dict:
    df = pd.read_csv(path, keep_default_na=False)
    rows = [[str(tweet), int(label), str(raw).replace("\r\n", "\n")]  # Windows and Linux line ends count as equal
            for tweet, label, raw in zip(df["tweet"], df["label"], df["raw"])]
    text = json.dumps(rows, ensure_ascii=True)
    return {"tweets": len(df), "offensive": int(df["label"].sum()),
            "sha256": hashlib.sha256(text.encode()).hexdigest()}


def check_data(dataset: str, extra_test=()) -> dict:
    """Stop unless the files used in a run are identical to the team's. Returns their fingerprints."""
    if not REFERENCE.exists():
        raise SystemExit(f"{REFERENCE} is missing: pull the latest code")
    team = json.loads(REFERENCE.read_text(encoding="utf-8"))
    names = [f"{dataset}_{split}" for split in ("train", "val", "test")]
    names += [f"{name}_test" for name in extra_test or []]
    mine = {name: fingerprint(PROCESSED / f"{name}.csv") for name in names}
    wrong = [name for name in names if mine[name] != team.get(name)]
    if wrong:
        raise SystemExit("STOP: these files differ from the team's data: " + ", ".join(wrong) + "\n"
                         f"Delete {PROCESSED}/*.csv, pull the latest code and run data_prep.py again. "
                         "If it still differs, tell the team before training.")
    print("  data check: identical to the team's tweets (" + ", ".join(names) + ")")
    return {name: f["sha256"] for name, f in mine.items()}


def check_disguised(name: str, tweets: list) -> str:
    """Stop unless these disguised tweets are identical to the team's. Returns their fingerprint."""
    if not DISGUISED.exists():
        raise SystemExit(f"{DISGUISED} is missing: pull the latest code")
    code = hashlib.sha256(json.dumps(tweets, ensure_ascii=True).encode()).hexdigest()
    if code != json.loads(DISGUISED.read_text(encoding="utf-8")).get(name):
        raise SystemExit(f"STOP: the disguised tweets {name} differ from the team's. Pull the latest code; "
                         "if it still differs, tell the team before going on.")
    print(f"  disguise check: identical to the team's tweets ({name})")
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true")
    args = ap.parse_args()
    if args.create:
        found = {p.stem: fingerprint(p) for p in sorted(PROCESSED.glob("*.csv"))}
        REFERENCE.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(found)} fingerprints in {REFERENCE}")
    else:
        check_data("osact5", ["lhsab"])


if __name__ == "__main__":
    main()
