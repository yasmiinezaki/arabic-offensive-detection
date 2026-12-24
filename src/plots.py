"""Comparison figures for every result that is pushed to results/ (no models or GPU needed).

    python src/plots.py [--output results/figures] [--recipe shared]
    python src/plots.py --cleaning new_norm          the same figures for the new cleaning, in results/figures/new_norm

With --cleaning new_norm the tables are read from <name>_new_norm.csv, and the prediction and run files of the
new cleaning are found under either naming the team uses: newprep-<run>... (local runs with PREPROCESSING=newprep)
or <run>..._new_norm (Kaggle runs).

Reads only the tables and prediction files, so a teammate's results appear as soon as they are pulled.
A figure whose data is missing is skipped with a message. Colour always follows the model.

  clean_scores.png          macro-F1 on clean tweets per model and test set, one dot per seed (flow 1)
  disguised_scores.png      macro-F1 per trick against the share of words disguised, per test set (flow 2)
  gap.png                   MARBERT's lead over each small model: clean vs 50% disguised, with 95% ranges (RQ1)
  tokens.png                why: <unk> share for the small models, word pieces per tweet for MARBERT (RQ2)
  catch_rates.png           offensive tweets caught and normal tweets wrongly flagged, per trick
  recovery.png              flow 3: effect of fine-tuning on disguised tweets beyond the clean control (RQ4)
  flow3_scores.png          flow 3: clean model vs control vs disguised fine-tune, per trick
  approaches.png            clean training vs training from scratch on clean + disguised tweets (approach 2)
  training_curves.png       val macro-F1 per epoch (clean runs)
  cost.png                  parameters (and CPU latency, once benchmark.py has run) against clean macro-F1 (RQ5)
  word_importance.png       does the model still rely on an offensive word after it is disguised? (explain.py)
  word_importance_examples_<trick>.png   word-by-word importance on example tweets, clean vs disguised
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path("results/tables")
PREDICTIONS = Path("results/predictions")
RUNS = Path("results/runs")

MODEL_ORDER = ["gru", "bilstm", "cnn_bilstm", "marbert"]  # fixed: colour follows the model
MODEL_NAMES = {"gru": "GRU", "bilstm": "BiLSTM", "cnn_bilstm": "CNN-BiLSTM", "marbert": "MARBERT"}
SMALL = ["gru", "bilstm", "cnn_bilstm"]
TEST_ORDER = ["osact5", "osact4", "lhsab"]
TEST_NAMES = {"osact5": "OSACT 2022 (training dataset)", "osact4": "OSACT 2020", "lhsab": "L-HSAB (unseen)",
              "test": "OSACT 2022 (training dataset)"}
TRICK_ORDER = ["lookalike", "swap", "space", "symbol", "digit", "tatweel"]
TRICK_NAMES = {"clean": "None (clean)", "lookalike": "Look-alike letter", "swap": "Swapped letters",
               "space": "Space inside word", "symbol": "Dot inside word", "digit": "Digit for letter",
               "tatweel": "Tatweel (sanity check)"}
SEEN = {"lookalike", "symbol", "space"}  # used in fine-tuning (disguise.TRAIN_TRICKS)

# Validated categorical palette (same as the computer vision project), fixed slot order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLORS = {m: SERIES[i] for i, m in enumerate(MODEL_ORDER)}
TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#efefef"
POSITIVE, NEGATIVE = "#ec4647", "#257de0"  # word importance: toward offensive / toward not offensive


# --- helpers ---------------------------------------------------------------------------

def style(plt) -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
        # Arabic letters: all of the first three; emojis: the emoji fonts (matplotlib falls back glyph by glyph)
        "font.family": ["DejaVu Sans", "Tahoma", "Arial", "Segoe UI Emoji", "Noto Emoji", "sans-serif"],
    })


CLEANING = ""  # "" = the original cleaning; "new_norm" = the new cleaning (set by --cleaning)


def read(name: str):
    if CLEANING:
        name = name.replace(".csv", f"_{CLEANING}.csv")
    path = TABLES / name
    return pd.read_csv(path) if path.exists() else None


def found(folder: Path, stem: str, ext: str) -> list:
    """Files <stem><ext> in folder, for the chosen cleaning (stem may hold a * pattern)."""
    if not CLEANING:  # the original cleaning: leave out the new-cleaning files that share the name
        return sorted(f for f in folder.glob(stem + ext)
                      if not f.name.startswith("newprep-") and not f.stem.endswith("_new_norm"))
    return sorted(set(folder.glob(f"newprep-{stem}{ext}")) | set(folder.glob(f"{stem}_{CLEANING}{ext}")))


def models_in(values) -> list:
    return [m for m in MODEL_ORDER if m in set(values)]


def tests_in(values) -> list:
    return [t for t in TEST_ORDER if t in set(values)]


def tricks_in(values, sanity=False) -> list:
    return [t for t in TRICK_ORDER if t in set(values) and (sanity or t != "tatweel")]


def grid_y(ax) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def grid_x(ax) -> None:
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def note(fig, text: str, y: float = -0.04) -> None:
    """Footnote under the figure, wrapped to its width (an unwrapped long line would widen the saved image)."""
    import textwrap

    width = max(60, int(fig.get_figwidth() * 17))  # about 17 characters per inch at font size 7.5
    fig.text(0.01, y, textwrap.fill(text, width), fontsize=7.5, color=TEXT_2, va="top")


def model_legend(plt, fig, models, **kwargs) -> None:
    handles = [plt.Line2D([], [], color=COLORS[m], marker="o", linewidth=2.5, markersize=6) for m in models]
    fig.legend(handles, [MODEL_NAMES[m] for m in models], ncols=len(models), loc="upper center",
               bbox_to_anchor=(0.5, 1.04), fontsize=8.5, **kwargs)


def arabic(text: str) -> str:
    """Arabic for matplotlib. From 3.11 matplotlib joins the letters and writes right to left itself; older versions
    need arabic-reshaper and python-bidi (pip install arabic-reshaper python-bidi), or the letters come out reversed."""
    import matplotlib

    if tuple(int(v) for v in matplotlib.__version__.split(".")[:2]) >= (3, 11):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
    except ImportError:
        return text
    return get_display(arabic_reshaper.reshape(text))


def robustness(recipe: str):
    table = read("robustness.csv")
    return None if table is None else table[table["recipe"] == recipe]


# --- flows 1 and 2 -----------------------------------------------------------------------

def plot_clean_scores(plt, out: Path, recipe: str) -> str:
    table = robustness(recipe)
    if table is None or table.empty:
        return ""
    clean = table[table["trick"] == "clean"]
    tests, models = tests_in(clean["test_set"]), models_in(clean["model"])
    fig, ax = plt.subplots(figsize=(2.6 * len(tests) + 1.2, 3.8))
    width = 0.8 / len(models)
    for m, model in enumerate(models):
        for c, test in enumerate(tests):
            values = clean[(clean["model"] == model) & (clean["test_set"] == test)]["macro_f1"].to_numpy()
            if len(values) == 0:
                continue
            x = c + (m - (len(models) - 1) / 2) * width
            ax.bar(x, values.mean(), width, color=COLORS[model], edgecolor="white", linewidth=1.5,
                   label=MODEL_NAMES[model] if c == 0 else None)
            ax.scatter(np.full(len(values), x), values, s=9, color=TEXT, zorder=3, linewidth=0)
            ax.text(x, values.max() + 0.012, f"{values.mean():.3f}", ha="center", fontsize=7, color=TEXT)
    ax.set_xticks(range(len(tests)), [TEST_NAMES[t] for t in tests])
    ax.set_ylim(0.5, 0.95)
    ax.set_ylabel("Macro-F1 (clean tweets)")
    ax.set_title("Flow 1: clean tweets", loc="left", fontweight="bold")
    ax.legend(ncols=len(models), fontsize=8, loc="upper right")
    grid_y(ax)
    note(fig, f"All models trained on clean OSACT 2022 ({recipe} recipe). Bar = mean of the training seeds, "
              "dot = one seed. Test sets: official dev splits.")
    fig.tight_layout()
    fig.savefig(out / "clean_scores.png")
    plt.close(fig)
    return "clean_scores.png"


def plot_disguised_scores(plt, out: Path, recipe: str) -> str:
    table = robustness(recipe)
    if table is None or table.empty:
        return ""
    tests, models = tests_in(table["test_set"]), models_in(table["model"])
    tricks = tricks_in(table["trick"])
    fig, axes = plt.subplots(len(tests), len(tricks), figsize=(2.3 * len(tricks), 2.2 * len(tests) + 0.4),
                             sharey="row", squeeze=False)
    for r, test in enumerate(tests):
        part = table[table["test_set"] == test]
        for c, trick in enumerate(tricks):
            ax = axes[r][c]
            for model in models:
                rows = part[(part["model"] == model) & part["trick"].isin(["clean", trick])]
                if rows.empty:
                    continue
                stats = rows.groupby("share")["macro_f1"].agg(["mean", "std"]).reset_index()
                ax.plot(stats["share"] * 100, stats["mean"], color=COLORS[model], marker="o", markersize=3.5,
                        linewidth=1.8)
                ax.fill_between(stats["share"] * 100, stats["mean"] - stats["std"].fillna(0),
                                stats["mean"] + stats["std"].fillna(0), color=COLORS[model], alpha=0.12, linewidth=0)
            ax.set_xticks([0, 20, 50])
            grid_y(ax)
            if r == 0:
                ax.set_title(TRICK_NAMES[trick], fontsize=9, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{TEST_NAMES[test]}\nmacro-F1", fontsize=8.5)
            if r == len(tests) - 1:
                ax.set_xlabel("% of words disguised")
    model_legend(plt, fig, models)
    note(fig, "Flow 2: the clean models on disguised copies of the same test tweets (no retraining). "
              "Line = mean of the seeds, band = ±1 std over seeds. Every model gets identical disguised tweets.", y=0.0)
    fig.tight_layout()
    fig.savefig(out / "disguised_scores.png")
    plt.close(fig)
    return "disguised_scores.png"


def plot_gap(plt, out: Path, name: str = "gap.csv", file: str = "gap.png", title: str = "") -> str:
    table = read(name)
    if table is None or table.empty:
        return ""
    tests = tests_in(table["test_set"])
    smalls = [m for m in SMALL if m in set(table["small_model"])]
    tricks = tricks_in(table["trick"])
    fig, axes = plt.subplots(1, len(tests), figsize=(4.2 * len(tests), 3.9), sharey=True, squeeze=False)
    offsets = np.linspace(-0.25, 0.25, len(smalls))
    for c, test in enumerate(tests):
        ax = axes[0][c]
        part = table[table["test_set"] == test]
        for k, small in enumerate(smalls):
            rows = part[part["small_model"] == small]
            clean = rows[rows["trick"] == "clean"]["gap"]
            clean = float(clean.iloc[0]) if len(clean) else None
            for y, trick in enumerate(tricks):
                row = rows[(rows["trick"] == trick) & (rows["share"] == 0.5)]
                if row.empty:
                    continue
                row = row.iloc[0]
                at = y + offsets[k]
                if clean is not None:
                    ax.plot([clean * 100, row["gap"] * 100], [at, at], color=GRID, linewidth=2, zorder=1)
                    ax.scatter([clean * 100], [at], s=26, facecolor="white", edgecolor=COLORS[small],
                               linewidth=1.5, zorder=3)
                ax.plot([row["gap_low"] * 100, row["gap_high"] * 100], [at, at], color=COLORS[small],
                        linewidth=1.2, zorder=2)
                ax.scatter([row["gap"] * 100], [at], s=30, color=COLORS[small], zorder=4,
                           edgecolor=TEXT if row["clear"] else "white", linewidth=1.2 if row["clear"] else 0.5)
        ax.axvline(0, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_yticks(range(len(tricks)), [TRICK_NAMES[t] for t in tricks])
        ax.invert_yaxis()
        ax.set_xlabel("MARBERT minus small model (macro-F1 points)")
        ax.set_title(TEST_NAMES[test], loc="left", fontweight="bold")
        grid_x(ax)
    model_legend(plt, fig, smalls)
    note(fig, (title + " " if title else "") + "○ = gap on clean tweets, ● = gap with 50% of words disguised, "
              "line = 95% range (paired bootstrap over test tweets). Black outline: the gap changed clearly "
              "(range of the change excludes 0). Left of the dashed line: the small model would be ahead.", y=0.0)
    fig.tight_layout()
    fig.savefig(out / file)
    plt.close(fig)
    return file


def plot_tokens(plt, out: Path, recipe: str) -> str:
    table = robustness(recipe)
    if table is None or table.empty:
        return ""
    part = table[table["share"].isin([0.0, 0.5])]
    tests = tests_in(part["test_set"])
    tricks = ["clean"] + tricks_in(part["trick"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    width = 0.8 / len(tests)
    shades = {t: a for t, a in zip(tests, [1.0, 0.6, 0.3])}
    small = part[part["model"].isin(SMALL)].groupby(["test_set", "trick"])["unk_rate"].mean()
    big = part[part["model"] == "marbert"].groupby(["test_set", "trick"])["pieces_per_tweet"].mean()
    for ax, values, label, color in ((left, small, "Unknown words (<unk>), small models", COLORS["bilstm"]),
                                     (right, big, "Word pieces per tweet, MARBERT", COLORS["marbert"])):
        for k, test in enumerate(tests):
            heights = [values.get((test, t), np.nan) for t in tricks]
            ax.bar(np.arange(len(tricks)) + (k - (len(tests) - 1) / 2) * width, heights, width, color=color,
                   alpha=shades[test], label=TEST_NAMES[test], linewidth=0)
        ax.set_xticks(range(len(tricks)), [TRICK_NAMES[t].replace(" (clean)", "") for t in tricks], rotation=20,
                      ha="right")
        ax.set_title(label, loc="left", fontweight="bold")
        grid_y(ax)
    left.set_ylabel("Share of words")
    right.set_ylabel("Pieces per tweet")
    left.legend(fontsize=7.5)
    note(fig, "RQ2: what each trick does to the input, 50% of words disguised. The three small models build the same "
              "vocabulary from the training tweets, so their <unk> shares are the same.", y=0.0)
    fig.tight_layout()
    fig.savefig(out / "tokens.png")
    plt.close(fig)
    return "tokens.png"


def catch_rates(recipe: str, test: str, model: str, column: str):
    files = found(PREDICTIONS, f"{recipe}_osact5_{model}_full_seed*__{test}", ".csv")
    if not files:
        return None
    tables = [pd.read_csv(f) for f in files]
    if column not in tables[0]:
        return None
    caught = np.mean([t.loc[t["label"] == 1, column].mean() for t in tables])
    flagged = np.mean([t.loc[t["label"] == 0, column].mean() for t in tables])
    return caught, flagged


def plot_catch_rates(plt, out: Path, recipe: str, test: str = "osact5") -> str:
    models = [m for m in MODEL_ORDER if catch_rates(recipe, test, m, "clean_0.0")]
    if not models:
        return ""
    tricks = ["clean"] + [t for t in TRICK_ORDER if t != "tatweel"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    width = 0.8 / len(models)
    for m, model in enumerate(models):
        values = [catch_rates(recipe, test, model, "clean_0.0" if t == "clean" else f"{t}_0.5") for t in tricks]
        x = np.arange(len(tricks)) + (m - (len(models) - 1) / 2) * width
        for ax, k in ((axes[0], 0), (axes[1], 1)):
            ax.bar(x, [v[k] * 100 if v else np.nan for v in values], width, color=COLORS[model],
                   label=MODEL_NAMES[model], edgecolor="white", linewidth=1)
    for ax, title in ((axes[0], "Offensive tweets caught (recall, %)"),
                      (axes[1], "Normal tweets wrongly flagged (%)")):
        ax.set_xticks(range(len(tricks)), [TRICK_NAMES[t].replace(" (clean)", "") for t in tricks], rotation=20,
                      ha="right")
        ax.set_title(title, loc="left", fontweight="bold")
        grid_y(ax)
    axes[0].legend(fontsize=7.5, ncols=2)
    note(fig, f"{TEST_NAMES[test]}, clean models ({recipe} recipe), 50% of words disguised, mean of the seeds. "
              "A trick that raises both bars makes the model flag unknown-looking tweets, not recognise the word.",
         y=0.0)
    fig.tight_layout()
    fig.savefig(out / f"catch_rates_{test}.png")
    plt.close(fig)
    return f"catch_rates_{test}.png"


# --- flow 3 and approach 2 ---------------------------------------------------------------

def plot_recovery(plt, out: Path, test: str = "osact4") -> str:
    table = read("recovery.csv")
    if table is None or "effect" not in table:
        return ""
    part = table[(table["test_set"] == test) & (table["share"] == 0.5)]
    models = models_in(part["model"])
    tricks = [t for t in ["symbol", "space", "lookalike", "digit", "swap"] if t in set(part["trick"])]
    if part.empty or not models:
        return ""
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    width = 0.8 / len(models)
    for m, model in enumerate(models):
        for y, trick in enumerate(tricks):
            row = part[(part["model"] == model) & (part["trick"] == trick)]
            if row.empty:
                continue
            row = row.iloc[0]
            x = y + (m - (len(models) - 1) / 2) * width
            ax.bar(x, row["effect"] * 100, width, color=COLORS[model], edgecolor="white", linewidth=1,
                   label=MODEL_NAMES[model] if y == 0 else None, alpha=1.0 if row["clear"] else 0.45)
            ax.errorbar(x, row["effect"] * 100, yerr=[[(row["effect"] - row["effect_low"]) * 100],
                                                      [(row["effect_high"] - row["effect"]) * 100]],
                        color=TEXT, linewidth=0.9, capsize=2)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    seen = sum(t in SEEN for t in tricks)
    ax.axvline(seen - 0.5, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(seen / 2 - 0.5, ax.get_ylim()[1], "used in fine-tuning", ha="center", va="bottom", fontsize=8, color=TEXT_2)
    ax.text(seen + (len(tricks) - seen) / 2 - 0.5, ax.get_ylim()[1], "never seen", ha="center", va="bottom",
            fontsize=8, color=TEXT_2)
    ax.set_xticks(range(len(tricks)), [TRICK_NAMES[t] for t in tricks])
    ax.set_ylabel("Effect (macro-F1 points)")
    ax.set_title(f"Flow 3: what fine-tuning on disguised tweets adds beyond the clean control — {TEST_NAMES[test]}",
                 loc="left", fontweight="bold", pad=16)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    grid_y(ax)
    note(fig, "Effect = (fine-tuned on disguised OSACT 2020) minus (fine-tuned on clean OSACT 2020), on the same test "
              "tweets with 50% of words disguised; bars = mean of seeds, whiskers = 95% range. Faded bar: range "
              "includes 0.", y=0.0)
    fig.tight_layout()
    fig.savefig(out / f"recovery_{test}.png")
    plt.close(fig)
    return f"recovery_{test}.png"


def plot_flow3_scores(plt, out: Path, test: str = "osact4") -> str:
    table = read("recovery.csv")
    if table is None or "f1_control" not in table:
        return ""
    part = table[(table["test_set"] == test) & table["share"].isin([0.0, 0.5])]
    models = models_in(part["model"])
    tricks = ["clean"] + [t for t in ["symbol", "space", "lookalike", "digit", "swap"] if t in set(part["trick"])]
    if not models:
        return ""
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.5), sharey=True, squeeze=False)
    versions = (("f1_clean_model", "clean model (flow 2)", 0.3), ("f1_control", "fine-tuned on clean (control)", 0.6),
                ("f1_finetuned", "fine-tuned on disguised (flow 3)", 1.0))
    for ax, model in zip(axes[0], models):
        rows = part[part["model"] == model].set_index("trick")
        for k, (column, label, alpha) in enumerate(versions):
            ax.bar(np.arange(len(tricks)) + (k - 1) * 0.27, [rows[column].get(t, np.nan) for t in tricks], 0.25,
                   color=COLORS[model], alpha=alpha, linewidth=0, label=label)
        ax.set_xticks(range(len(tricks)), [TRICK_NAMES[t].split(" (")[0] for t in tricks], rotation=35, ha="right",
                      fontsize=7.5)
        ax.set_title(MODEL_NAMES[model], loc="left", fontweight="bold")
        ax.set_ylim(0.5, 0.95)
        grid_y(ax)
    axes[0][0].set_ylabel("Macro-F1")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#555555", alpha=a, linewidth=0) for *_, a in versions]
    fig.legend(handles, [v[1] for v in versions], ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=8)
    note(fig, f"{TEST_NAMES[test]} test, 50% of words disguised, mean of the seeds.", y=0.0)
    fig.tight_layout()
    fig.savefig(out / f"flow3_scores_{test}.png")
    plt.close(fig)
    return f"flow3_scores_{test}.png"


def plot_approaches(plt, out: Path, test: str = "osact5") -> str:
    table = read("robustness.csv")
    if table is None:
        return ""
    models = models_in(table[table["recipe"] == "disguised"]["model"])
    if not models:
        return ""
    tricks = ["clean"] + [t for t in ["symbol", "space", "lookalike", "digit", "swap"]]
    part = table[(table["test_set"] == test) & table["share"].isin([0.0, 0.5])]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.4), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        for y, trick in enumerate(tricks):
            values = {}
            for recipe in ("shared", "disguised"):
                rows = part[(part["model"] == model) & (part["recipe"] == recipe) & (part["trick"] == trick)]
                values[recipe] = rows["macro_f1"].mean() if len(rows) else np.nan
            ax.plot([values["shared"], values["disguised"]], [y, y], color=GRID, linewidth=2.5, zorder=1)
            ax.scatter([values["shared"]], [y], s=40, facecolor="white", edgecolor=COLORS[model], linewidth=1.8,
                       zorder=3)
            ax.scatter([values["disguised"]], [y], s=40, color=COLORS[model], zorder=3)
            diff = (values["disguised"] - values["shared"]) * 100
            ax.text(max(values.values()) + 0.004, y, f"{diff:+.1f}", va="center", fontsize=7.5, color=TEXT)
        ax.set_yticks(range(len(tricks)), [TRICK_NAMES[t] + (" (seen)" if t in SEEN else "") for t in tricks])
        ax.invert_yaxis()
        ax.set_xlabel("Macro-F1")
        ax.set_title(MODEL_NAMES[model], loc="left", fontweight="bold")
        grid_x(ax)
    note(fig, f"{TEST_NAMES[test]} test, 50% of words disguised, mean of the seeds. ○ = trained on clean tweets "
              "(flow 2), ● = new model trained on every tweet clean + one disguised copy (approach 2). "
              "Number = difference in points.", y=0.0)
    fig.tight_layout()
    fig.savefig(out / f"approaches_{test}.png")
    plt.close(fig)
    return f"approaches_{test}.png"


# --- training, cost, explanations -----------------------------------------------------------

def plot_training_curves(plt, out: Path, recipe: str) -> str:
    files = found(RUNS, f"{recipe}_osact5_*_full_seed?", ".json")
    if not files:
        return ""
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    models = models_in([r["config"]["model"] for r in runs])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for run in runs:
        model = run["config"]["model"]
        epochs = pd.DataFrame(run["epochs"])
        axes[0].plot(epochs["epoch"], epochs["dev_macro_f1"], color=COLORS[model], linewidth=1.4, alpha=0.8,
                     marker="o", markersize=2.5)
        axes[1].plot(epochs["epoch"], epochs["train_loss"], color=COLORS[model], linewidth=1.4, alpha=0.8)
    axes[0].set_ylabel("Val macro-F1")
    axes[1].set_ylabel("Training loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        grid_y(ax)
    model_legend(plt, fig, models)
    note(fig, "Clean OSACT 2022 runs, one line per seed. Early stopping on val macro-F1 (patience 3); the best epoch "
              "is kept.", y=0.0)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png")
    plt.close(fig)
    return "training_curves.png"


def plot_cost(plt, out: Path, recipe: str) -> str:
    runs = read("runs.csv")
    if runs is None:
        return ""
    clean = runs[(runs["recipe"] == recipe) & (runs["test_set"] == "test") & (runs["train_size"].astype(str) == "full")]
    if clean.empty:
        return ""
    stats = clean.groupby("model").agg(f1=("macro_f1", "mean"), sd=("macro_f1", "std"), params=("parameters", "first"))
    efficiency = read("efficiency.csv")
    panels = 2 if efficiency is not None and "median_ms" in efficiency else 1
    fig, axes = plt.subplots(1, panels, figsize=(5 * panels, 3.6), squeeze=False)
    ax = axes[0][0]
    for model, row in stats.iterrows():
        ax.errorbar(row["params"] / 1e6, row["f1"], yerr=row["sd"], fmt="o", color=COLORS.get(model, TEXT),
                    markersize=8, capsize=3)
        ax.annotate(MODEL_NAMES.get(model, model), (row["params"] / 1e6, row["f1"]), textcoords="offset points",
                    xytext=(8, -3), fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel("Macro-F1, clean OSACT 2022")
    grid_y(ax)
    if panels == 2:
        ax = axes[0][1]
        for _, row in efficiency.iterrows():
            model = row.get("model")
            f1 = stats["f1"].get(model)
            if f1 is None:
                continue
            ax.scatter(row["median_ms"], f1, s=60, color=COLORS.get(model, TEXT))
            ax.annotate(MODEL_NAMES.get(model, model), (row["median_ms"], f1), textcoords="offset points",
                        xytext=(8, -3), fontsize=8.5)
        ax.set_xscale("log")
        ax.set_xlabel("CPU latency per tweet, median (ms, log scale)")
        grid_y(ax)
    note(fig, "Small models: about 98% of the parameters are the AraVec embedding table. Whiskers: ±1 std over seeds."
              + ("" if panels == 2 else " CPU latency appears here once src/benchmark.py has written efficiency.csv."),
         y=0.0)
    fig.tight_layout()
    fig.savefig(out / "cost.png")
    plt.close(fig)
    return "cost.png"


def plot_word_importance(plt, out: Path, recipe: str) -> str:
    table = read("word_importance.csv")
    if table is None or table.empty:
        return ""
    made = []
    for test in tests_in(table["test_set"]):
        part = table[table["test_set"] == test]
        recipes = [r for r in ["shared", "disguised", "finetunedclean", "finetuned"] if r in set(part["recipe"])]
        models = models_in(part["model"])
        tricks = [t for t in ["lookalike", "swap", "space", "symbol", "digit"] if t in set(part["trick"])]
        fig, axes = plt.subplots(1, len(recipes), figsize=(4.4 * len(recipes), 0.55 * len(tricks) * len(models) + 1.2),
                                 sharex=True, squeeze=False)
        for ax, rec in zip(axes[0], recipes):
            rows = part[part["recipe"] == rec]
            y = 0
            ticks, labels = [], []
            for trick in tricks:
                for model in models:
                    row = rows[(rows["model"] == model) & (rows["trick"] == trick)]
                    if row.empty:
                        continue
                    row = row.mean(numeric_only=True)
                    ax.plot([row["key_clean"], row["key_disguised"]], [y, y], color=GRID, linewidth=2.5, zorder=1)
                    ax.scatter([row["key_clean"]], [y], s=32, facecolor="white", edgecolor=COLORS[model],
                               linewidth=1.6, zorder=3)
                    ax.scatter([row["key_disguised"]], [y], s=32, color=COLORS[model], zorder=3)
                    ax.text(max(row["key_clean"], row["key_disguised"]) + 0.01, y,
                            f"kept {row['key_kept']:.0%}", va="center", fontsize=7, color=TEXT_2)
                    ticks.append(y)
                    labels.append(f"{TRICK_NAMES[trick]} · {MODEL_NAMES[model]}")
                    y += 1
                y += 0.6
            ax.set_yticks(ticks, labels, fontsize=7.5)
            ax.invert_yaxis()
            ax.set_xlabel("Importance of the key word (drop in P(offensive) when removed)")
            ax.set_title({"shared": "Clean training", "disguised": "Approach 2: clean + disguised training",
                          "finetunedclean": "Fine-tuned on clean (control)",
                          "finetuned": "Fine-tuned on disguised (flow 3)"}.get(rec, rec),
                         loc="left", fontweight="bold")
            grid_x(ax)
        note(fig, f"{TEST_NAMES[test]}, offensive test tweets whose most important word (on the clean tweet) was "
                  "changed by the trick, 50% of words. ○ = that word's importance in the clean tweet, ● = in the "
                  "disguised tweet. 'kept' = share of tweets where the disguised word keeps at least half its "
                  "importance: the model still recognises it.", y=0.0)
        fig.tight_layout()
        name = f"word_importance_{test}.png"
        fig.savefig(out / name)
        plt.close(fig)
        made.append(name)
    return ", ".join(made)


def plot_word_examples(plt, out: Path, recipe: str, test: str = "osact5", tweets: int = 3) -> str:
    table = read("word_importance_examples.csv")
    if table is None or table.empty:
        return ""
    table = table[(table["recipe"] == recipe) & (table["test_set"] == test)]
    made = []
    for trick in [t for t in ["lookalike", "symbol", "space"] if t in set(table["trick"])]:
        part = table[table["trick"] == trick]
        models = models_in(part["model"])
        ids = sorted(part["tweet"].unique())[:tweets]
        rows_needed = len(ids) * len(models) * 2
        fig, ax = plt.subplots(figsize=(11, 0.42 * rows_needed + 1.0))
        ax.set_xlim(0, 1)
        ax.set_ylim(rows_needed + len(ids) * 0.6, 0)
        ax.axis("off")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axis_width = ax.get_window_extent(renderer=renderer).width
        y = 0.0
        for t in ids:
            for model in models:
                row = part[(part["tweet"] == t) & (part["model"] == model)]
                if row.empty:
                    continue
                row = row.iloc[0]
                changed = json.loads(row["changed"])
                for version, words_key, imp_key, p_key in ((0, "words_clean", "importance_clean", "p_clean"),
                                                           (1, "words_disguised", "importance_disguised", "p_disguised")):
                    words, values = json.loads(row[words_key]), json.loads(row[imp_key])
                    label = f"{MODEL_NAMES[model]}, {'clean' if version == 0 else 'disguised'}  P={row[p_key]:.2f}"
                    ax.text(0.0, y + 0.5, label, va="center", fontsize=7.5,
                            color=COLORS[model] if version == 0 else TEXT, fontweight="bold" if version == 0 else None)
                    x = 0.99  # Arabic: first word on the right
                    for word, value, was_changed in zip(words, values, changed):
                        strength = min(1.0, abs(value) / 0.5)
                        color = POSITIVE if value > 0 else NEGATIVE
                        text = ax.text(x, y + 0.5, arabic(word), ha="right", va="center", fontsize=9,
                                       bbox=dict(boxstyle="round,pad=0.25", linewidth=1.4 if was_changed else 0,
                                                 edgecolor=TEXT if was_changed else "none",
                                                 facecolor=_blend(color, strength)))
                        x -= text.get_window_extent(renderer=renderer).width / axis_width + 0.008
                    y += 1
            y += 0.6
        note(fig, f"{TRICK_NAMES[trick]}, 50% of words, {TEST_NAMES[test]}, {recipe} models (seed 1). Red = the word "
                  "pushes toward offensive, blue = away; stronger colour = larger drop in P(offensive) when the word "
                  "is removed. Outlined = word changed by the trick. Read right to left.", y=0.02)
        name = f"word_importance_examples_{trick}.png"
        fig.savefig(out / name)
        plt.close(fig)
        made.append(name)
    return ", ".join(made)


def _blend(color: str, strength: float) -> tuple:
    """Mix a colour with white: strength 0 = white, 1 = the colour."""
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - strength * (1 - rgb))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=Path("results/figures"))
    ap.add_argument("--recipe", default="shared", help="clean-training recipe to plot (shared)")
    ap.add_argument("--cleaning", default="", choices=["", "new_norm"], help="new_norm = the new cleaning's results")
    args = ap.parse_args(argv)
    global CLEANING
    CLEANING = args.cleaning
    if CLEANING and args.output == Path("results/figures"):
        args.output = Path("results/figures") / CLEANING
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("clean_scores", lambda: plot_clean_scores(plt, args.output, args.recipe)),
        ("disguised_scores", lambda: plot_disguised_scores(plt, args.output, args.recipe)),
        ("gap", lambda: plot_gap(plt, args.output)),
        ("gap_finetuned", lambda: plot_gap(plt, args.output, "gap_finetuned.csv", "gap_finetuned.png",
                                           "After fine-tuning on disguised OSACT 2020.")),
        ("tokens", lambda: plot_tokens(plt, args.output, args.recipe)),
        ("catch_rates osact5", lambda: plot_catch_rates(plt, args.output, args.recipe, "osact5")),
        ("catch_rates osact4", lambda: plot_catch_rates(plt, args.output, args.recipe, "osact4")),
        ("recovery", lambda: plot_recovery(plt, args.output)),
        ("flow3_scores", lambda: plot_flow3_scores(plt, args.output)),
        ("approaches", lambda: plot_approaches(plt, args.output)),
        ("training_curves", lambda: plot_training_curves(plt, args.output, args.recipe)),
        ("cost", lambda: plot_cost(plt, args.output, args.recipe)),
        ("word_importance", lambda: plot_word_importance(plt, args.output, args.recipe)),
        ("word_importance_examples", lambda: plot_word_examples(plt, args.output, args.recipe)),
    ]
    print(f"-> {args.output}")
    for name, job in jobs:
        made = job()
        print(f"  {made}" if made else f"  {name}: no data yet (skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
