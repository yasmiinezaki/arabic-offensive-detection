# Findings so far (for the report)

Working notes for writing the report. Every number has its source file, so it can be checked or updated.
Last updated: 2026-12-22.

## How runs are named

Every run name starts with the **training recipe** it followed: `<recipe>_<dataset>_<model>_<train_size>_seed<seed>`.

| Recipe | Meaning | Use in the report |
|---|---|---|
| `shared` | The recipe all 4 models follow (`docs/project_plan.md`, *Training recipe*; mainly from Almolhis & Alhazmi 2026). Set by `recipe: shared` in `configs/base.yaml` | **Main results** |
| `prelim` | The 18 BiLSTM runs made before the recipe was agreed: learning rate 0.001, dropout 0.3, up to 50 epochs, patience 5 | Only as preliminary / supporting evidence, labelled as such |

`results/tables/runs.csv` and `results/tables/tuning.csv` have a `recipe` column. Filter on `recipe == "shared"` for the main tables.

Dataset names in the code follow the workshop, not the year: `osact5` = **OSACT 2022**, `osact4` = **OSACT 2020**.

## 1. Data

Source: `results/tables/data_stats.csv`, made by `src/DataHandling/data_prep.py`.

| Dataset | Split | Tweets | Offensive % |
|---|---|---|---|
| OSACT 2022 (`osact5`) | train / val / test | 7,100 / 1,775 / 1,264 | 35.7 / 35.7 / 31.9 |
| OSACT 2020 (`osact4`) | train / val / test | 5,452 / 1,363 / 994 | 20.1 / 20.1 / 17.9 |
| L-HSAB (`lhsab`) | test only | 5,742 | 37.8 |

Points to state in the report:
- The Hugging Face copies of OSACT 2020 / 2022 have **no test labels**. Our **test set is the official dev split**; our val set is a stratified 20% of the official train split. So our scores are **not directly comparable** with shared-task results, which used the official test split.
- **OSACT 2020 official test labels do exist:** the dataset authors' download (Mubarak et al. 2021), `https://alt.qcri.org/resources/OSACT2020-sharedTask-CodaLab-Train-Dev-Test.zip`, contains train (7,000), dev (1,000) and test (2,000 tweets, 402 offensive) with gold labels. Not used yet; using it would make OSACT 2020 results directly comparable with the shared task (winner 0.905 macro-F1; Abu Farha & Magdy 0.877).
- Exact duplicates are removed, and any test tweet that also appears in any train or val split (of any dataset) is removed: 5 from OSACT 2022 test, 4 from OSACT 2020 test, 0 from L-HSAB.
- L-HSAB labels: *abusive* and *hate* merged into *offensive*. It is mostly Levantine; OSACT is mostly Gulf and Egyptian, so testing on L-HSAB changes dataset **and** dialect at once.

## 2. Word vectors (AraVec)

Source: run logs and `model_info` in `results/runs/*.json`.

- AraVec Twitter CBOW 300, unigrams: 1.26M words. It covers **91% of the word tokens** in the OSACT 2022 training tweets.
- AraVec contains emojis and punctuation, which supports keeping them as separate tokens in our cleaning.
- Vocabulary = training words seen 2+ times, training words AraVec knows, and the 50,000 most frequent AraVec words: about 60k words, almost all with an AraVec vector. This makes the embedding table the largest part of the model (about 18M of 18.6M parameters).
- Share of words that become `<unk>`: about 10% on OSACT 2022 test, about 18% on L-HSAB.
- Small mismatch: AraVec writes links as `رابطويب`, our cleaning writes `URL`, so our `URL` token starts from a random vector. Not fixed.

## 3. Shared recipe: BiLSTM tuning (final settings)

Source: `results/tables/tuning.csv` (recipe `shared`), log `results/logs/shared_tune_bilstm.log`. OSACT 2022, seed 1, judged **only on val macro-F1** (test scores are never computed by `src/tune.py`).

| Learning rate | Dropout | Val macro-F1 | Best epoch | Training time (CPU) |
|---|---|---|---|---|
| **0.003** | **0.5** | **0.815** | 1 | 66 s |
| 0.003 | 0.25 | 0.807 | 1 | 69 s |
| 0.001 | 0.25 | 0.795 | 3 | 93 s |
| 0.001 | 0.5 | 0.792 | 3 | 96 s |

- **Chosen setting: learning rate 0.003, dropout 0.5.** The same setting Almolhis & Alhazmi 2026 selected for their BiLSTM on the hate-speech task (L-HSAB), a consistency point worth mentioning.
- The faster learning rate peaks at epoch 1 and then overfits; early stopping keeps the best epoch.
- The top two settings differ by 0.8 points on a single seed; the team rule is to take the top one.
- Status: final 3-seed runs (`shared_osact5_bilstm_full_seed{1,2,3}`) not run yet.

## 4. Preliminary BiLSTM results (recipe `prelim`)

Source: `results/tables/runs.csv` rows with `recipe == "prelim"`, files `results/runs/prelim_*.json`, logs `results/logs/prelim_*.log`. Trained on CPU. **Not the final recipe:** use these only as preliminary evidence, labelled as such.

Macro-F1, mean ± std over seeds 1-3:

| Training tweets | OSACT 2022 test | OSACT 2020 test | L-HSAB (trained on 2022) | L-HSAB (trained on 2020) |
|---|---|---|---|---|
| Full | 0.787 ± 0.007 | 0.860 ± 0.002 | 0.640 ± 0.025 | 0.665 ± 0.006 |
| 1,000 | 0.729 ± 0.022 | 0.835 ± 0.009 | 0.586 ± 0.003 | 0.637 ± 0.029 |
| 500 | 0.708 ± 0.017 | 0.801 ± 0.017 | 0.522 ± 0.060 | 0.559 ± 0.063 |

Observations:
- **Small models do well on clean data:** 0.79 (OSACT 2022) and 0.86 (OSACT 2020), with small seed variation on full data.
- **Few labels cost little:** 500 tweets instead of about 7,000 lose only 6-8 points; 500 → 1,000 gains 2-3 points.
- **OSACT 2020 is easier** than OSACT 2022 by about 7 points, despite fewer offensive tweets (20% vs 35%).
- **L-HSAB errors are mostly false alarms:** normal Levantine tweets labelled offensive. The full OSACT 2020 model flags about 1,500 of 3,570 normal tweets but misses only about 370 of 2,172 offensive ones. At 500 training tweets, one seed flagged 2,537 of 3,570 normal tweets.
- **A 125-tweet val set is noisy:** one 500-tweet run scored 0.878 on val but 0.80 on test.
- Best epochs: full-data runs peaked at epoch 2-3 on OSACT 2022 and 6-10 on OSACT 2020; some low-data runs as late as epoch 17-18.
- Training time: about 2.5-4 min per full-data run on CPU, plus about 33 s to load AraVec. No BiLSTM speed benchmark yet: the only `src/benchmark.py` run so far was a code test on small CNN-BiLSTM checkpoints (about 1 ms per tweet on CPU), not for reporting. The final timing must be run for all models on one machine.

## 5. Preview: BiLSTM on disguised tweets (recipe `prelim`)

Source: a test run of `src/robustness.py` on the 3 `prelim_osact5_bilstm_full_seed*` checkpoints, OSACT 2022 test only, outside the repo (not saved). **Re-run on the `shared` checkpoints for the report.**

Macro-F1, mean of 3 seeds (clean: 0.787):

| Trick | 20% of words | 50% of words | `<unk>` rate at 50% | Tweets still changed after cleaning (50%) |
|---|---|---|---|---|
| Swapped letters | 0.763 | 0.708 | 0.30 | 89% |
| Look-alike letter | 0.770 | 0.719 | 0.28 | 90% |
| Space inside word | 0.761 | 0.732 | 0.11 | 92% |
| Dot inside word | 0.768 | 0.734 | 0.09 | 92% |
| Digit for letter | 0.769 | 0.748 | 0.11 | 77% |
| Tatweel (sanity check) | 0.787 | 0.787 | 0.10 | 0% |

Observations:
- The BiLSTM loses up to about 8 points at 50% of words. Swaps and look-alike letters hurt most, and they are the tricks that turn words into `<unk>`.
- Splitting tricks (space, dot) hurt without raising `<unk>`: the pieces are often short known words.
- The tatweel sanity check behaves as designed: cleaning undoes it, so the score does not move.
- This already fits hypothesis H4 ("depends on the trick"); the MARBERT comparison decides the main question.
- Digit trick: in the middle of a word our cleaning **splits the word** (`واحد` → `وا د`); at the start the letter is lost. The effect comes from our cleaning, which deletes digits, not from the model.

## 6. Recipe choice: literature notes

- **Main recipe: Almolhis & Alhazmi 2026** (Electronics 15(23) 5550): the only paper we found that compares a BiLSTM with MARBERT under one protocol, with full settings: 3 seeds, batch size 64, class-weighted loss, max length 64, learning rate {0.001, 0.003} × dropout {0.25, 0.5} chosen on val, up to 20 epochs with patience 3; MARBERT: AdamW, learning rate 2e-5, batch size 32, 3 epochs, 10% warm-up, weight decay 0.01. Their task data is L-HSAB (3 classes); they use random, not AraVec, embeddings. Their results: MARBERT 0.798, BiLSTM 0.618 ± 0.024, best small model (SVM on character n-grams) 0.700. Code and splits on Zenodo.
- **Abu Farha & Magdy 2020** (SMASH, OSACT 2020): BiLSTM 0.896 and CNN-BiLSTM 0.901 on the official **dev** split; their best system 0.877 on the official test split (5th of 14). Settings: Adam, learning rate 0.0001, 128 LSTM cells, dropout 0.2 + recurrent dropout 0.2, CNN 300 filters of size 3. Mazajak word vectors.
- **Mubarak et al. 2021** (the OSACT 2020 data authors): AraBERT 83.2 F1, Mazajak + SVM 79.7, AraVec + SVM 76.4, with 5-fold cross-validation (not comparable with a fixed split). Mazajak vectors beat AraVec in their comparison.
- **Husain & Uzuner 2022** (ACM TALLIP, paywalled; abstract only): preprocessing helps traditional classifiers but not BERT-based ones. It studies cleaning steps, not spelling disguises, so it does not affect our novelty claim. Useful to cite for "cleaning affects model families differently".

## 7. Limitations to state

- Test set = official dev split (OSACT 2022, OSACT 2020), so no direct comparison with shared-task scores.
- L-HSAB changes dataset and dialect together.
- Disguises are artificial, rule-based, not written by real users.
- The digit trick's effect is partly caused by our cleaning step.
- Tuning used one seed; the top two BiLSTM settings were within 0.8 points.
- The bootstrap ranges cover the choice of test tweets, not training seeds; report the std over seeds as well.
- Training times were measured on CPU for the BiLSTM; state the hardware for each model.

## 8. Open items

- [ ] BiLSTM final runs with the shared recipe (learning rate 0.003, dropout 0.5), seeds 1-3.
- [ ] GRU and MARBERT model files (`src/models/gru.py`, `src/models/marbert.py`), then tuning and final runs.
- [ ] CNN-BiLSTM tuning and final runs.
- [ ] `src/robustness.py` and `src/gap_analysis.py` on all `shared` checkpoints.
- [ ] Timing benchmark for all models on one machine.
- [ ] Decide whether to use the OSACT 2020 official test labels.
