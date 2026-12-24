"""Figures that follow the tweets through the pipeline, step by step (no training, no GPU).

    python src/pipeline_plots.py [--output results/figures/pipeline]

  step1_data.png               datasets: sizes, offensive share, tweet length before and after cleaning
  step2_normalisation.png      what each cleaning step changes, and how cleaning shrinks the vocabulary
  step3_example_<n>.png        one tweet through every step: raw -> cleaned -> disguised -> cleaned -> what each
                               model sees (<unk> for the small models, word pieces for MARBERT)
  step4_disguised_words.png    what happens to a disguised word after cleaning: undone, unknown, another known word,
                               or split into pieces; and how many word pieces MARBERT needs for it

Needs data/processed/*.csv (data_prep.py); with PREPROCESSING=newprep it reads data/processed_newprep, the newprep
checkpoints and data_stats_newprep.csv, and writes to results/figures/new_norm/pipeline. For the model views it also uses, if present:
  a saved AraVec model (results/checkpoints/shared_osact5_*_full_seed1.pt) for the small models' vocabulary,
  and the MARBERT tokenizer (downloaded from the Hugging Face Hub the first time).
"""
import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from DataHandling.preprocess import (_DIACRITICS, _INVISIBLE, _KEEP, _LATIN_DIGITS, _MENTION, _REPEAT, _SYMBOL,
                                     _TATWEEL, _URL, digits_to_letters, normalise)
from DataHandling.DataLoaders import PREPROCESSING, PROCESSED_PATH, recipe_name
from disguise import TRICKS, disguise
from explain import marked_disguise
from plots import COLORS, GRID, MUTED, TEXT, TEXT_2, TRICK_NAMES, arabic, grid_x, grid_y, note, style

PROCESSED = Path(PROCESSED_PATH)
STATS = Path(f"results/tables/data_stats_{PREPROCESSING}.csv" if PREPROCESSING else "results/tables/data_stats.csv")
TEST_NAMES = {"osact5": "OSACT 2022", "osact4": "OSACT 2020", "lhsab": "L-HSAB"}
TRICKS_SHOWN = ["lookalike", "swap", "space", "symbol", "digit", "tatweel"]



def change(before: str, after: str) -> str:
    """"before -> after" for Arabic in a label. matplotlib (3.11+) lays Arabic out right to left, which would flip
    the arrow and the order of the two words; each word is wrapped in a direction isolate (U+2066 ... U+2069)."""
    return f"\u2066{before}\u2069 -> \u2066{after}\u2069"


# normalise() as separate steps, in the same order (checked against normalise() in check_steps)
STEPS = [
    ("Line breaks (<LF>) to spaces", lambda t: t.replace("<LF>", " ")),
    ("Links -> URL", lambda t: _URL.sub(" URL ", t)),
    ("Mentions -> @USER", lambda t: _MENTION.sub(" @USER ", t)),
    ("Diacritics and tatweel removed", lambda t: _DIACRITICS.sub("", t).replace(_TATWEEL, "")),
    ("Invisible characters removed", lambda t: _INVISIBLE.sub("", t)),
    (f"Alef forms unified ({change('إأآ', 'ا')})", lambda t: re.sub("[إأآ]", "ا", t)),
    (f"Final letters unified ({change('ى', 'ي')}, {change('ة', 'ه')})", lambda t: t.replace("ى", "ي").replace("ة", "ه")),
    (f"Digits inside words -> letters ({change('وا7د', 'واحد')})", digits_to_letters),
    ("Letters repeated 3+ times -> 2", lambda t: _REPEAT.sub(r"\1\1", t)),
    ("Latin words and digits removed", lambda t: _LATIN_DIGITS.sub(lambda m: m.group() if m.group() in _KEEP else " ", t)),
    ("Hashtags split (# and _ removed)", lambda t: t.replace("_", " ").replace("#", " ")),
    ("Punctuation and emojis split off", lambda t: _SYMBOL.sub(r" \1 ", t)),
    ("Extra spaces removed", lambda t: re.sub(r"\s+", " ", t).strip()),
]


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def check_steps(texts) -> None:
    for text in texts:
        out = text
        for _, step in STEPS:
            out = step(out)
        if out != normalise(text):
            raise SystemExit("pipeline_plots.STEPS no longer match normalise(): update them")


def load(name: str):
    path = PROCESSED / f"{name}.csv"
    return pd.read_csv(path, keep_default_na=False) if path.exists() else None


def small_vocab():
    """The vocabulary of a saved AraVec model (the same for GRU, BiLSTM and CNN-BiLSTM), or None."""
    for path in sorted(glob.glob(f"results/checkpoints/{recipe_name('shared')}_osact5_*_full_seed1.pt")):
        from models.base import BaseModel

        model = BaseModel.load(path)
        if hasattr(model, "vocab"):
            return model.vocab, Path(path).stem
    return None, None


def marbert_tokenizer():
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("UBC-NLP/MARBERT")
    except Exception as error:  # no internet or no transformers: the MARBERT parts are skipped
        print(f"  MARBERT tokenizer not available ({type(error).__name__}): MARBERT views skipped")
        return None


# --- step 1: data ----------------------------------------------------------------------------

def plot_data(plt, out: Path) -> str:
    stats = pd.read_csv(STATS) if STATS.exists() else None
    if stats is None:
        return ""
    names = [n for n in ["osact5", "osact4", "lhsab"] if n in set(stats["dataset"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.2, 1, 1.3]})
    splits = ["train", "val", "test"]
    shades = {"train": 1.0, "val": 0.6, "test": 0.3}
    color = COLORS["gru"]
    for k, split in enumerate(splits):
        rows = stats[stats["split"] == split].set_index("dataset")
        x = np.arange(len(names)) + (k - 1) * 0.27
        sizes = [rows["size"].get(n, 0) for n in names]
        axes[0].bar(x, sizes, 0.25, color=color, alpha=shades[split], label=split, linewidth=0)
        for xi, s in zip(x, sizes):
            if s:
                axes[0].text(xi, s + 80, f"{s:,}", ha="center", fontsize=6.5, rotation=90, va="bottom")
        axes[1].bar(x, [rows["offensive_%"].get(n, np.nan) for n in names], 0.25, color=COLORS["bilstm"],
                    alpha=shades[split], linewidth=0, label=split)
    for ax, title, label in ((axes[0], "Tweets per split", "Tweets"), (axes[1], "Offensive share", "% offensive")):
        ax.set_xticks(range(len(names)), [TEST_NAMES[n] for n in names])
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(label)
        grid_y(ax)
    axes[0].set_ylim(0, stats["size"].max() * 1.25)
    axes[0].legend(fontsize=7.5)
    axes[1].legend(fontsize=7.5, loc="upper center")
    # tweet length, raw vs cleaned
    ax = axes[2]
    data, labels = [], []
    for n in names:
        df = pd.concat([d for d in (load(f"{n}_{s}") for s in splits) if d is not None])
        data += [df["raw"].str.split().str.len(), df["tweet"].str.split().str.len()]
        labels += [f"{TEST_NAMES[n]}\nraw", f"{TEST_NAMES[n]}\ncleaned"]
    parts = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True, widths=0.6,
                       medianprops=dict(color=TEXT))
    for i, box in enumerate(parts["boxes"]):
        box.set(facecolor=MUTED if i % 2 == 0 else "#cce3fd", edgecolor=TEXT_2)
    ax.axhline(64, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(data) + 0.4, 64, "max_len 64", fontsize=7, color=TEXT_2, va="center")
    ax.set_title("Words per tweet, before and after cleaning", loc="left", fontweight="bold")
    ax.tick_params(axis="x", labelsize=7)
    grid_y(ax)
    note(fig, "data_prep.py: official train split -> 80% train / 20% val (stratified); our test = official "
              "dev split; L-HSAB is test only (abusive + hate = offensive). Duplicates and test tweets seen in any train "
              "or val split are removed. Cleaning splits emojis and punctuation into their own tokens, so cleaned tweets "
              "have more tokens. Boxes: middle 50%, line: median.", y=0.0)
    fig.tight_layout()
    fig.savefig(out / "step1_data.png")
    plt.close(fig)
    return "step1_data.png"


# --- step 2: normalisation -------------------------------------------------------------------

def plot_normalisation(plt, out: Path, vocab) -> str:
    names = [n for n in ["osact5", "osact4", "lhsab"] if load(f"{n}_test") is not None]
    if not names:
        return ""
    texts = {n: pd.concat([d for d in (load(f"{n}_{s}") for s in ("train", "val", "test")) if d is not None])["raw"]
             .astype(str).tolist() for n in names}
    check_steps(texts[names[0]][:2000])
    changed = {}
    for n in names:
        counts = np.zeros(len(STEPS))
        for text in texts[n]:
            current = text
            for i, (_, step) in enumerate(STEPS):
                new = step(current)
                if squash(new) != squash(current):
                    counts[i] += 1
                current = new
        changed[n] = counts / len(texts[n]) * 100
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    steps = [s for s, _ in STEPS if s != "Extra spaces removed"]
    height = 0.8 / len(names)
    for k, n in enumerate(names):
        y = np.arange(len(steps)) + (k - (len(names) - 1) / 2) * height
        left.barh(y, changed[n][:len(steps)], height, color=COLORS["gru"], alpha=[1.0, 0.6, 0.3][k], linewidth=0,
                  label=TEST_NAMES[n])
    left.set_yticks(range(len(steps)), steps, fontsize=8)
    left.invert_yaxis()
    left.set_xlabel("% of tweets changed by this step")
    left.set_title("What each cleaning step changes (in order)", loc="left", fontweight="bold")
    left.legend(fontsize=7.5, loc="center right")
    grid_x(left)

    # vocabulary: distinct words and <unk> share, raw vs cleaned (training tweets of OSACT 2022)
    train = load("osact5_train")
    raw_tokens = [w for t in train["raw"].astype(str) for w in t.split()]
    clean_tokens = [w for t in train["tweet"].astype(str) for w in t.split()]
    bars = [("Distinct words\n(thousands)", len(set(raw_tokens)) / 1000, len(set(clean_tokens)) / 1000)]
    test = load("osact5_test")
    if vocab is not None:
        def unk(tokens):
            return 100 * np.mean([w not in vocab for w in tokens])
        bars.append(("Test words unknown\nto the small models (%)",
                     unk([w for t in test["raw"].astype(str) for w in t.split()]),
                     unk([w for t in test["tweet"].astype(str) for w in t.split()])))
    x = np.arange(len(bars))
    right.bar(x - 0.18, [b[1] for b in bars], 0.34, color=MUTED, edgecolor=TEXT_2, linewidth=0.8, label="raw")
    right.bar(x + 0.18, [b[2] for b in bars], 0.34, color=COLORS["gru"], label="cleaned")
    for xi, b in zip(x, bars):
        right.text(xi - 0.18, b[1] * 1.02, f"{b[1]:.1f}", ha="center", fontsize=7.5)
        right.text(xi + 0.18, b[2] * 1.02, f"{b[2]:.1f}", ha="center", fontsize=7.5)
    right.set_xticks(x, [b[0] for b in bars], fontsize=8)
    right.set_title("Effect on the vocabulary (OSACT 2022)", loc="left", fontweight="bold")
    right.legend(fontsize=7.5)
    grid_y(right)
    note(fig, "preprocess.normalise, the same for every model. Left: share of all tweets (train + val + test) "
              "whose text a step changes, ignoring spacing (digits inside words are almost never in real tweets: this step "
              "is for disguised ones). Right: distinct words in the OSACT 2022 training tweets "
              + ("and share of test words missing from the small models' vocabulary (built from cleaned training "
                 "tweets, so raw words are compared with a cleaned vocabulary)." if vocab is not None else "."), y=0.0)
    fig.tight_layout()
    fig.savefig(out / "step2_normalisation.png")
    plt.close(fig)
    return "step2_normalisation.png"


# --- step 3: one tweet through the pipeline --------------------------------------------------

def draw_tokens(ax, renderer, axis_width, y, tokens, styles, x0=0.99, size=9):
    """Tokens right to left; styles: list of (facecolor, edgecolor) or None."""
    x = x0
    for token, st in zip(tokens, styles):
        face, edge = st if st else ("none", "none")
        text = ax.text(x, y, arabic(token), ha="right", va="center", fontsize=size,
                       bbox=dict(boxstyle="round,pad=0.22", facecolor=face, edgecolor=edge, linewidth=1.2))
        x -= text.get_window_extent(renderer=renderer).width / axis_width + 0.006
        if x < 0.27:
            ax.text(x, y, "…", ha="right", va="center", fontsize=size, color=TEXT_2)
            break


def example_tweets(count=2):
    test = load("osact5_test")
    rows = test[test["label"] == 1]
    picked = []
    marks = {t: marked_disguise(rows["raw"].astype(str).tolist(), t, 0.5) for t in ("lookalike", "symbol", "digit")}
    for i, raw in enumerate(rows["raw"].astype(str)):
        words = raw.split()
        if 6 <= len(words) <= 11 and all(any(p[2] == "changed" for p in marks[t][i]) for t in marks) \
                and "URL" not in raw and not raw.startswith("RT"):
            picked.append(i)
        if len(picked) == count:
            break
    return rows["raw"].astype(str).tolist(), picked


def plot_example(plt, out: Path, vocab, tokenizer, raws, index, number) -> str:
    tricks = ["lookalike", "symbol", "space", "digit"]
    raw = raws[index]
    rows = [("1  Raw tweet", raw.split(), None), ("2  Cleaned (normalise)", normalise(raw).split(), "clean")]
    clean_words = set(normalise(raw).split())
    for trick in tricks:
        pieces = marked_disguise(raws, trick, 0.5)[index]
        disguised_raw = "".join(p[1] for p in pieces)
        changed_words = {p[1] for p in pieces if p[2] == "changed"}
        rows.append((f"3  {TRICK_NAMES[trick]}: disguised raw", disguised_raw.split(), ("changed", changed_words)))
        cleaned = normalise(disguised_raw)
        rows.append(("4  ... after cleaning", cleaned.split(), ("new", clean_words)))
        if vocab is not None:
            rows.append(("5  Small models see", cleaned.split(), "vocab"))
        if tokenizer is not None:
            rows.append(("6  MARBERT sees (word pieces)", tokenizer.tokenize(cleaned), "pieces"))
    fig, ax = plt.subplots(figsize=(13, 0.36 * len(rows) + 0.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(len(rows) + len(tricks) * 0.4, -0.5)
    ax.axis("off")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axis_width = ax.get_window_extent(renderer=renderer).width
    y = 0.0
    for label, tokens, kind in rows:
        if label.startswith("3"):
            y += 0.4
        ax.text(0.0, y, label, va="center", fontsize=8, color=TEXT if label[0] in "12" else TEXT_2,
                fontweight="bold" if label[0] in "123" else None)
        styles = []
        for token in tokens:
            st = None
            if isinstance(kind, tuple) and kind[0] == "changed" and token in kind[1]:
                st = ("#fde2e2", "#ec4647")
            elif isinstance(kind, tuple) and kind[0] == "new" and token not in kind[1]:
                st = ("#fde2e2", "none")
            elif kind == "vocab":
                st = ("#ec4647", "none") if token not in vocab else (MUTED, "none")
            elif kind == "pieces":
                st = ("#fff1cc", "none")
            styles.append(st)
        if kind == "vocab":
            tokens = [t if t in vocab else "<unk>" for t in tokens]
        draw_tokens(ax, renderer, axis_width, y, tokens, styles)
        if kind == "pieces":
            ax.text(0.255, y, f"{len(tokens)} pieces", va="center", ha="right", fontsize=7, color=TEXT_2)
        y += 1
    note(fig, "One OSACT 2022 offensive test tweet, 50% of words disguised (the team's test copies, seed 1). Red "
              "outline: word changed by the trick; pink: token that differs from the cleaned clean tweet; red box: "
              "<unk> for GRU, BiLSTM and CNN-BiLSTM (same vocabulary); yellow: MARBERT word pieces. Read right to "
              "left.", y=0.02)
    name = f"step3_example_{number}.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


# --- step 4: what happens to a disguised word ---------------------------------------------------

OUTCOMES = [("undone", "undone by cleaning", "#00b894"),
            ("known_other", "becomes another known word", "#f2a600"),
            ("unk", "becomes unknown (<unk>)", "#ec4647"),
            ("split_known", "split, all pieces known", "#84b9f3"),
            ("split_unk", "split, some piece unknown", "#1757ac"),
            ("was_unknown", "word was already unknown", "#cccccc")]


def plot_disguised_words(plt, out: Path, vocab, tokenizer, dataset="osact5") -> str:
    test = load(f"{dataset}_test")
    if test is None or vocab is None:
        return ""
    raws = test["raw"].astype(str).tolist()
    shares, pieces = {}, {}
    for trick in TRICKS_SHOWN:
        counts = dict.fromkeys([o[0] for o in OUTCOMES], 0)
        before, after = [], []
        for tweet in marked_disguise(raws, trick, 0.5):
            for clean_word, new_word, kind in tweet:
                if kind != "changed":
                    continue
                old, new = normalise(clean_word).split(), normalise(new_word).split()
                if old == new:
                    counts["undone"] += 1
                elif not all(w in vocab for w in old):
                    counts["was_unknown"] += 1
                elif len(new) == 1:
                    counts["known_other" if new[0] in vocab else "unk"] += 1
                else:
                    counts["split_known" if all(w in vocab for w in new) else "split_unk"] += 1
                if tokenizer is not None:
                    before.append(len(tokenizer.tokenize(" ".join(old))))
                    after.append(len(tokenizer.tokenize(" ".join(new))))
        total = max(1, sum(counts.values()))
        shares[trick] = {k: 100 * v / total for k, v in counts.items()}
        if before:
            pieces[trick] = (np.mean(before), np.mean(after))
    panels = 2 if pieces else 1
    fig, axes = plt.subplots(1, panels, figsize=(7.5 + 4.5 * (panels - 1), 3.8), squeeze=False,
                             gridspec_kw={"width_ratios": [1.6, 1][:panels]})
    ax = axes[0][0]
    left = np.zeros(len(TRICKS_SHOWN))
    for key, label, color in OUTCOMES:
        values = np.array([shares[t][key] for t in TRICKS_SHOWN])
        ax.barh(range(len(TRICKS_SHOWN)), values, left=left, color=color, label=label, linewidth=0)
        for y, (v, l) in enumerate(zip(values, left)):
            if v >= 7:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=7,
                        color="white" if color in ("#ec4647", "#1757ac") else TEXT)
        left += values
    ax.set_yticks(range(len(TRICKS_SHOWN)), [TRICK_NAMES[t] for t in TRICKS_SHOWN])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of disguised words")
    ax.set_title("Small models: what a disguised word turns into", loc="left", fontweight="bold")
    ax.legend(fontsize=7, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    if pieces:
        ax = axes[0][1]
        for y, trick in enumerate(TRICKS_SHOWN):
            b, a = pieces[trick]
            ax.plot([b, a], [y, y], color=GRID, linewidth=2.5, zorder=1)
            ax.scatter([b], [y], s=40, facecolor="white", edgecolor=COLORS["marbert"], linewidth=1.8, zorder=3)
            ax.scatter([a], [y], s=40, color=COLORS["marbert"], zorder=3)
            ax.text(max(a, b) + 0.08, y, f"{b:.1f} → {a:.1f}", va="center", fontsize=7.5)
        ax.set_yticks(range(len(TRICKS_SHOWN)), [])
        ax.invert_yaxis()
        ax.set_xlabel("Word pieces per disguised word")
        ax.set_title("MARBERT: pieces for the same words", loc="left", fontweight="bold")
        grid_x(ax)
    note(fig, f"{TEST_NAMES[dataset]} test, 50% of words disguised (all tweets). Each disguised word is cleaned "
              "(normalise) and looked up in the small models' vocabulary. 'Another known word': the disguise produced "
              "a different real word (e.g. a look-alike letter), so the model reads a wrong word instead of <unk>. "
              "Right: ○ clean word, ● disguised word.", y=-0.12)
    fig.tight_layout()
    fig.savefig(out / "step4_disguised_words.png")
    plt.close(fig)
    return "step4_disguised_words.png"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=Path("results/figures/pipeline"))
    ap.add_argument("--examples", type=int, default=2)
    args = ap.parse_args(argv)
    if PREPROCESSING and args.output == Path("results/figures/pipeline"):
        args.output = Path("results/figures/new_norm/pipeline")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    args.output.mkdir(parents=True, exist_ok=True)
    vocab, source = small_vocab()
    print(f"-> {args.output}  (small-model vocabulary: {source or 'none found, <unk> views skipped'})")
    tokenizer = marbert_tokenizer()
    made = [plot_data(plt, args.output), plot_normalisation(plt, args.output, vocab)]
    raws, picked = example_tweets(args.examples)
    made += [plot_example(plt, args.output, vocab, tokenizer, raws, i, n + 1) for n, i in enumerate(picked)]
    made.append(plot_disguised_words(plt, args.output, vocab, tokenizer))
    for name in made:
        if name:
            print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
