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

## 3. Shared recipe: tuning (final settings)

Source: `results/tables/tuning.csv` (recipe `shared`), logs `results/logs/shared_tune_<model>.log`. OSACT 2022, seed 1, judged **only on val macro-F1** (test scores are never computed by `src/tune.py`).

### BiLSTM (M2)

| Learning rate | Dropout | Val macro-F1 | Best epoch | Training time (CPU) |
|---|---|---|---|---|
| **0.003** | **0.5** | **0.815** | 1 | 66 s |
| 0.003 | 0.25 | 0.807 | 1 | 69 s |
| 0.001 | 0.25 | 0.795 | 3 | 93 s |
| 0.001 | 0.5 | 0.792 | 3 | 96 s |

- **Chosen setting: learning rate 0.003, dropout 0.5.** The same setting Almolhis & Alhazmi 2026 selected for their BiLSTM on the hate-speech task (L-HSAB), a consistency point worth mentioning.
- The faster learning rate peaks at epoch 1 and then overfits; early stopping keeps the best epoch.
- The top two settings differ by 0.8 points on a single seed; the team rule is to take the top one.
### GRU (M1)

| Learning rate | Dropout | Val macro-F1 | Best epoch | Training time (CPU) |
|---|---|---|---|---|
| **0.003** | **0.25** | **0.8029** | 1 | 43 s |
| 0.003 | 0.5 | 0.8023 | 1 | 38 s |
| 0.001 | 0.25 | 0.7939 | 4 | 79 s |
| 0.001 | 0.5 | 0.7931 | 2 | 55 s |

- **Chosen setting: learning rate 0.003, dropout 0.25.** The two dropout values at 0.003 are practically tied (0.06 points apart); the rule (take the top one) decides.
- As with the BiLSTM, the faster learning rate wins and peaks at epoch 1.

Data check (both models): the files used match the team's fingerprints (`data/fingerprints.json`), the same check every model's runs pass.

## 4. Final results (recipe `shared`)

### BiLSTM (M2)

Source: `results/tables/runs.csv` rows with `recipe == "shared"`, files `results/runs/shared_osact5_bilstm_full_seed{1,2,3}.json`, logs `results/logs/shared_osact5_bilstm_full_seed*.log`. Trained on full OSACT 2022 (7,100 tweets) on CPU, learning rate 0.003, dropout 0.5, all other settings from the shared recipe.

| Test set | Macro-F1 | Offensive-F1 | Accuracy |
|---|---|---|---|
| OSACT 2022 test | **0.795 ± 0.010** | 0.726 ± 0.013 | 0.819 ± 0.010 |
| L-HSAB (unseen dataset and dialect) | **0.664 ± 0.049** | 0.654 ± 0.028 | 0.665 ± 0.049 |

Per seed (macro-F1, OSACT 2022 / L-HSAB): seed 1 0.785 / 0.608, seed 2 0.796 / 0.696, seed 3 0.805 / 0.688.

Observations:
- **Seed 1 reproduces tuning exactly:** best val macro-F1 0.8149, the same as its tuning try, so runs are deterministic.
- **Best epoch 1-2, runs stop after 4-5 epochs**, about 64-74 s of training each on CPU (plus about 33 s to load AraVec).
- **The shared recipe is slightly better than the preliminary one** on OSACT 2022 (0.795 vs 0.787) and L-HSAB (0.664 vs 0.640), with about a third of the training time.
- **Going from OSACT 2022 to L-HSAB costs about 13 points**, and the result depends strongly on the seed (0.61-0.70).
- **L-HSAB errors are mostly false alarms again:** the models flag 1,348-1,943 of 3,570 normal tweets as offensive, but miss only 307-432 of 2,172 offensive ones. Seed 1, the weakest, has the most false alarms (1,943).

### GRU (M1)

Source: `results/runs/shared_osact5_gru_full_seed{1,2,3}.json`, logs `results/logs/shared_osact5_gru_full_seed*.log`. Learning rate 0.003, dropout 0.25. Model code: `src/models/gru.py` (one direction, 128 units, max-pooling; 18.3M parameters, almost all in the AraVec embedding table).

| Test set | Macro-F1 | Offensive-F1 | Accuracy |
|---|---|---|---|
| OSACT 2022 test | **0.786 ± 0.005** | 0.716 ± 0.002 | 0.810 ± 0.009 |
| L-HSAB (unseen dataset and dialect) | **0.683 ± 0.044** | 0.662 ± 0.030 | 0.686 ± 0.046 |

Per seed (macro-F1, OSACT 2022 / L-HSAB): seed 1 0.781 / 0.633, seed 2 0.789 / 0.712, seed 3 0.790 / 0.706.

Observations:
- **Seed 1 reproduces tuning exactly** (val 0.8029).
- **Best epoch 1 in every run; runs stop after 4 epochs**, about 40 s of training each on CPU, the fastest of our models so far.
- **L-HSAB false alarms again:** 1,229-1,721 of 3,570 normal tweets flagged, 389-438 of 2,172 offensive tweets missed.

### GRU vs BiLSTM

| Test set | GRU (M1) | BiLSTM (M2) |
|---|---|---|
| OSACT 2022 test | 0.786 ± 0.005 | 0.795 ± 0.010 |
| L-HSAB | 0.683 ± 0.044 | 0.664 ± 0.049 |

- On OSACT 2022 the BiLSTM is about 1 point better; on L-HSAB the GRU is about 2 points better. Both differences are within about one standard deviation over seeds, so **the two models are practically tied**; `src/gap_analysis.py` can test this formally.
- Reading the tweet in both directions (BiLSTM) does not clearly help on short tweets with max-pooling over words.

## 5. Preliminary BiLSTM results (recipe `prelim`)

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

## 6. BiLSTM on disguised tweets (recipe `shared`)

Source: `results/tables/robustness.csv` rows with `run` starting `shared_osact5_bilstm`, per-tweet predictions in `results/predictions/shared_osact5_bilstm_full_seed*__*.csv`, log `results/logs/shared_robustness_bilstm.log`. Made by `src/robustness.py` with disguise seed 1, the same disguised tweets every model gets.

Macro-F1, mean of the 3 final models:

| Trick | OSACT 2022, 20% | OSACT 2022, 50% | L-HSAB, 20% | L-HSAB, 50% | `<unk>` rate at 50% (OSACT 2022 / L-HSAB) |
|---|---|---|---|---|---|
| None (clean) | 0.795 | – | 0.664 | – | 0.10 / 0.18 |
| Swapped letters | 0.775 | **0.720** | 0.630 | **0.554** | 0.30 / 0.42 |
| Look-alike letter | 0.781 | 0.731 | 0.630 | 0.564 | 0.28 / 0.41 |
| Space inside word | 0.773 | 0.741 | 0.638 | 0.608 | 0.11 / 0.16 |
| Dot inside word | 0.772 | 0.745 | 0.652 | 0.629 | 0.09 / 0.12 |
| Digit for letter | 0.780 | 0.756 | 0.653 | 0.633 | 0.11 / 0.17 |
| Tatweel (sanity check) | 0.795 | 0.795 | 0.664 | 0.664 | 0.10 / 0.18 |

Observations:
- **Disguises cost the BiLSTM up to 7.5 points on OSACT 2022 and 11 points on L-HSAB** at 50% of words. Seed-to-seed variation on OSACT 2022 is small (std ≤ 0.008, one 0.023), so the drops are larger than the noise.
- **Swapped and look-alike letters hurt most**, and they are the tricks that turn known words into `<unk>` (the `<unk>` rate roughly triples on OSACT 2022).
- **Splitting tricks (space, dot) hurt without raising `<unk>`**: the pieces are often short known words, so the meaning is lost without the word becoming unknown.
- **Digit for letter hurts least**, partly because only about 24% of words contain a letter it can replace (vs about 50% for the other tricks at share 0.5). In the middle of a word our cleaning deletes the digit and **splits the word** (`واحد` → `وا د`); at the start the letter is lost. So part of this effect comes from our cleaning, not the model.
- **The tatweel sanity check works as designed:** cleaning removes it, so scores do not move.
- This fits hypothesis H4 ("depends on the trick"). The MARBERT comparison (`src/gap_analysis.py`) decides the main question.

### GRU vs BiLSTM on disguised tweets

Source: same table, rows with `run` starting `shared_osact5_gru`, log `results/logs/shared_robustness_gru.log`. Macro-F1 with 50% of words changed, mean of 3 models (drop from clean in brackets):

| Trick | GRU, OSACT 2022 | BiLSTM, OSACT 2022 | GRU, L-HSAB | BiLSTM, L-HSAB |
|---|---|---|---|---|
| None (clean) | 0.786 | 0.795 | 0.683 | 0.664 |
| Swapped letters | 0.714 (−7.2) | 0.720 (−7.5) | 0.569 (−11.4) | 0.554 (−11.0) |
| Look-alike letter | 0.720 (−6.6) | 0.731 (−6.4) | 0.582 (−10.1) | 0.564 (−10.0) |
| Space inside word | 0.736 (−5.0) | 0.741 (−5.4) | 0.627 (−5.6) | 0.608 (−5.6) |
| Dot inside word | 0.731 (−5.5) | 0.745 (−5.0) | 0.660 (−2.3) | 0.629 (−3.5) |
| Digit for letter | 0.744 (−4.2) | 0.756 (−3.9) | 0.653 (−3.0) | 0.633 (−3.1) |
| Tatweel (sanity check) | 0.786 (0) | 0.795 (0) | 0.683 (0) | 0.664 (0) |

- **The two models lose almost exactly the same amount for every trick** (within about 1 point), and in the same order: swapped and look-alike letters worst, digit and dot mildest.
- The `<unk>` rates are the same for both (same vocabulary): about 0.30 / 0.42 for swaps at 50% (OSACT 2022 / L-HSAB).
- So the drop seems to come from the **shared word-level vocabulary**, not from the network type. This supports comparing MARBERT (word pieces) with the word-level models as one group.

## 7. Fine-tuning on disguised OSACT 2020 (flow 3): GRU and BiLSTM

Source: `results/tables/recovery.csv` (made by `src/recovery.py`), fine-tuned runs `results/runs/finetuned*_osact5_<model>_full_seed*.json`, predictions `results/predictions/finetuned*_...csv`, logs `results/logs/finetuned*_<model>.log`, `results/logs/recovery_gru_bilstm.log`.

Set-up (`src/finetune.py`): each of the 3 clean models per type continues training on OSACT 2020 train (5,452 tweets) with its own locked settings, best epoch on OSACT 2020 val.
- **Disguised fine-tune:** every tweet gets one of 3 tricks (look-alike, dot, space) at 20% or 50%.
- **Control:** the same on the clean tweets.
- **Effect of the disguises** = disguised fine-tune − control, same test tweets; 95% range from a paired bootstrap over test tweets.
- Digit and swap are never used in fine-tuning ("unseen" tricks).

### Before fine-tuning: the clean models on OSACT 2020 (flows 1-2)

| | GRU | BiLSTM |
|---|---|---|
| Clean OSACT 2020 test | 0.658 | 0.723 |
| Swapped letters, 50% | 0.568 (−9.0) | 0.626 (−9.7) |
| Look-alike letter, 50% | 0.574 (−8.4) | 0.630 (−9.3) |
| Dot inside word, 50% | 0.684 (**+2.6**) | 0.689 (−3.4) |

- OSACT 2020 is a new dataset for these models (trained on OSACT 2022), and they over-flag it: GRU seed 1 marks 49% of test tweets offensive (true share 18%).
- So some disguises *raise* the score (GRU, dot trick): hiding offensive words reduces over-flagging. **On OSACT 2020, flow 2 mixes the disguise effect with the dataset change**; OSACT 2022 (Section 6) is the cleaner test for RQ1-RQ2.

### After fine-tuning, OSACT 2020 test (macro-F1, mean of 3 seeds)

| Trick (50%) | Seen in fine-tuning? | GRU: disguised FT | GRU: control | GRU: effect | BiLSTM: disguised FT | BiLSTM: control | BiLSTM: effect |
|---|---|---|---|---|---|---|---|
| None (clean) | – | 0.856 | 0.860 | −0.3 | 0.871 | 0.864 | +0.8 |
| Dot inside word | yes | 0.821 | 0.775 | **+4.6** ✓ | 0.823 | 0.775 | **+4.8** ✓ |
| Space inside word | yes | 0.804 | 0.773 | **+3.2** ✓ | 0.797 | 0.759 | **+3.9** ✓ |
| Look-alike letter | yes | 0.815 | 0.815 | 0.0 | 0.825 | 0.812 | +1.4 |
| Digit for letter | no | 0.830 | 0.818 | +1.3 | 0.840 | 0.829 | +1.1 |
| Swapped letters | no | 0.808 | 0.817 | −0.9 | 0.822 | 0.816 | +0.6 |

Effects in points; ✓ = 95% range excludes 0. At 20% of words, effects are within ±2 points; only BiLSTM digit 20% (+1.9) is marked clear.

Observations:
1. **Almost all of the fine-tuning gain comes from seeing OSACT 2020, not from the disguises.** Both fine-tunes raise OSACT 2020 scores by 14-24 points (clean: GRU 0.658 → 0.86, BiLSTM 0.723 → 0.86-0.87), and the control gains nearly as much as the disguised fine-tune. Without the control we would have wrongly credited the disguises.
2. **The disguises themselves help only for the splitting tricks (dot, space) at 50%: +3 to +5 points**, the same for GRU and BiLSTM.
3. **Look-alike letters do not recover, although they were in fine-tuning.** A look-alike letter turns the word into an unknown word (`<unk>` rate about 0.28-0.41 at 50%), and the small models keep their vocabulary, so there is nothing to learn from. The split tricks leave pieces that are known words, which the model can learn to read. This matches the plan's guess (Section 10 of the plan) and is the key point for the MARBERT comparison: MARBERT's word pieces could also recover on look-alike letters.
4. **No transfer to unseen tricks:** digit and swap effects are about 0 (−0.9 to +1.3 at 50%). The models learn the specific splitting tricks, not disguised words in general.
5. **Normal spelling is not hurt on OSACT 2020:** clean-tweet effect −0.3 (GRU) and +0.8 (BiLSTM), both not clear.
6. **Disguises still cost after fine-tuning:** e.g. GRU 0.856 clean vs 0.808 swapped (−4.8), so fine-tuning narrows but does not close the gap.

### Side effects on the other test sets

- **OSACT 2022 (the original training data):** both fine-tunes cost 2.5-3.7 points on clean tweets (GRU 0.786 → 0.762, BiLSTM 0.795 → 0.758), the same for the control, so it comes from moving to OSACT 2020, not from the disguises. The effects on disguised OSACT 2022 tweets repeat the OSACT 2020 pattern (dot and space at 50%: +2 to +4).
- **L-HSAB:** the **disguised fine-tune is clearly worse than the control** on clean L-HSAB tweets (GRU −4.2, BiLSTM −2.6 points, 95% ranges exclude 0). Fine-tuning on disguised text hurts generalisation to a new dataset and dialect, while the clean fine-tune helps it (+5.6 to +6.0 over the clean model).

## 7b. Training a new model on clean + disguised tweets (approach 2, not in the plan yet)

Source: runs `results/runs/disguised_osact5_<model>_full_seed{1,2,3}.json` (made by `python src/run.py --config configs/<model>.yaml --seed <n> --train_disguised`), logs `results/logs/disguised_*.log`, predictions `results/predictions/disguised_*.csv`, rows with `recipe == "disguised"` in `runs.csv` and `robustness.csv`.

Set-up: a new model trained from scratch on OSACT 2022 train, every tweet **twice**: clean and as one disguised copy (look-alike, dot or space at 20% or 50%, the same as the fine-tuning copies; digit and swap stay unseen). The val set is doubled the same way. Same locked settings as the clean runs; 3 seeds. Main test: OSACT 2022 (same dataset as training, so no dataset change mixed in).

### OSACT 2022 test, macro-F1 (mean of 3 seeds): approach 1 (clean training) vs approach 2

| Tweets | GRU: clean training | GRU: clean + disguised training | BiLSTM: clean training | BiLSTM: clean + disguised training |
|---|---|---|---|---|
| Clean | 0.786 | 0.789 | 0.795 | 0.802 |
| Dot inside word, 50% (seen) | 0.731 | **0.755** (+2.4) | 0.745 | **0.761** (+1.6) |
| Space inside word, 50% (seen) | 0.736 | **0.751** (+1.5) | 0.741 | **0.757** (+1.6) |
| Look-alike letter, 50% (seen) | 0.720 | 0.727 (+0.7) | 0.731 | 0.742 (+1.1) |
| Digit for letter, 50% (unseen) | 0.744 | 0.755 (+1.1) | 0.755 | 0.766 (+1.1) |
| Swapped letters, 50% (unseen) | 0.714 | 0.706 (−0.8) | 0.720 | 0.731 (+1.1) |

Seed-to-seed std is 0.01-0.03, so differences of about 1 point are within noise.

Observations:
- **Training with disguises from the start costs nothing on clean tweets** (+0.3 / +0.7) and helps a little on disguised ones: up to +2.4 points, mostly for the splitting tricks (dot, space), as in flow 3.
- **The vocabulary learns some disguised forms:** 66.9k words instead of 60.6k, and the look-alike `<unk>` rate at 50% drops from 0.28 to 0.22. But most look-alike words are still rare in training, so they stay `<unk>`, and the look-alike gain is small (+0.7 / +1.1). Swapped letters (unseen) keep their `<unk>` rate (0.30 → 0.29) and do not improve.
- **The models still lose 3.5-8 points on disguised tweets** at 50%: training with disguises narrows the gap, but word-level models cannot close it.
- **Offensive tweets caught** (OSACT 2022, dot trick at 50%): GRU 57% → 70%, BiLSTM 63% → 67%, with false alarms 12-14% → 15-18%.
- **Other test sets:** on L-HSAB, approach 2 equals or beats clean training (GRU 0.683 → 0.693, BiLSTM 0.664 → 0.692 on clean tweets; BiLSTM look-alike 50% 0.564 → 0.613). Unlike the disguised fine-tune (Section 7), it does not hurt the unseen dataset. On OSACT 2020 it changes little (the models are not trained on it).
- **Cost:** twice the training tweets; about 90 s (GRU) and 245 s (BiLSTM) per run on CPU.

### All three approaches side by side

| Approach | Trained on | Best test to read it on | What it gave the small models |
|---|---|---|---|
| 1. Clean training, test on disguised tweets (flow 2) | Clean OSACT 2022 | OSACT 2022 | Lose up to 7.5 points (swap, look-alike worst) |
| 2. New model on clean + disguised OSACT 2022 | Clean + disguised OSACT 2022 | OSACT 2022 | +1 to +2.4 over approach 1 on disguised tweets, no loss on clean or L-HSAB |
| 3. Clean model fine-tuned on disguised OSACT 2020 (flow 3) | Clean OSACT 2022, then disguised OSACT 2020 | OSACT 2020, minus the clean control | +3 to +5 over the control for dot and space only; look-alike, digit, swap about 0; hurts L-HSAB |

- **In every approach, only the splitting tricks (dot, space) improve clearly.** Letter changes (look-alike, swap) barely improve, because the changed word is unknown to a word-level model; unseen tricks do not improve.
- Approaches 2 and 3 are read on different test sets, so their sizes are not directly comparable; the pattern across tricks is the same.

## 8. Recipe choice: literature notes

- **Main recipe: Almolhis & Alhazmi 2026** (Electronics 15(23) 5550): the only paper we found that compares a BiLSTM with MARBERT under one protocol, with full settings: 3 seeds, batch size 64, class-weighted loss, max length 64, learning rate {0.001, 0.003} × dropout {0.25, 0.5} chosen on val, up to 20 epochs with patience 3; MARBERT: AdamW, learning rate 2e-5, batch size 32, 3 epochs, 10% warm-up, weight decay 0.01. Their task data is L-HSAB (3 classes); they use random, not AraVec, embeddings. Their results: MARBERT 0.798, BiLSTM 0.618 ± 0.024, best small model (SVM on character n-grams) 0.700. Code and splits on Zenodo.
- **Abu Farha & Magdy 2020** (SMASH, OSACT 2020): BiLSTM 0.896 and CNN-BiLSTM 0.901 on the official **dev** split; their best system 0.877 on the official test split (5th of 14). Settings: Adam, learning rate 0.0001, 128 LSTM cells, dropout 0.2 + recurrent dropout 0.2, CNN 300 filters of size 3. Mazajak word vectors.
- **Mubarak et al. 2021** (the OSACT 2020 data authors): AraBERT 83.2 F1, Mazajak + SVM 79.7, AraVec + SVM 76.4, with 5-fold cross-validation (not comparable with a fixed split). Mazajak vectors beat AraVec in their comparison.
- **Husain & Uzuner 2022** (ACM TALLIP 21(4), article 73): 7 preprocessing versions × 10 classifiers on OSACT 2020 (train + dev pooled, random 80/20 split) and L-HSAB (3 classes, trained on L-HSAB). Macro-F1 ranges over the 7 versions:
  - OSACT 2020 (their Table 4): LSTM with AraVec 0.80-0.84, RNN with AraVec 0.80-0.83, AraBERT 0.88-0.90.
  - L-HSAB (Table 6): LSTM with AraVec 0.54-0.61, RNN with AraVec 0.56-0.59, AraBERT 0.68-0.74.
  - Finding: BERT models gain least from preprocessing; the AraVec models move only 3-4 points across all 7 versions.
  - Our comparison: our BiLSTM on OSACT 2020 (0.860, preliminary recipe, official dev split as test) is at or slightly above their best AraVec LSTM (0.84), with a different test split. Their L-HSAB numbers are a harder 3-class task and cannot be ranked against ours.
  - For the report: our disguises cost the AraVec models up to 7.5-11 points, more than any of their preprocessing choices; disguised spelling matters more than the choice of cleaning steps. It studies cleaning steps, not disguises, so it does not affect our novelty claim.

## 9. Limitations to state

- Test set = official dev split (OSACT 2022, OSACT 2020), so no direct comparison with shared-task scores.
- L-HSAB changes dataset and dialect together.
- Disguises are artificial, rule-based, not written by real users.
- The digit trick's effect is partly caused by our cleaning step.
- Tuning used one seed; the top two BiLSTM settings were within 0.8 points.
- The bootstrap ranges cover the choice of test tweets, not training seeds; report the std over seeds as well.
- Training times were measured on CPU for the BiLSTM; state the hardware for each model.

## 10. Open items

- [x] BiLSTM final runs with the shared recipe (learning rate 0.003, dropout 0.5), seeds 1-3, and its disguised-tweet test.
- [x] GRU: model file, tuning, final runs and disguised-tweet test.
- [ ] MARBERT model file (`src/models/marbert.py`), then tuning and final runs (needs a GPU).
- [ ] CNN-BiLSTM tuning and final runs.
- [x] GRU and BiLSTM: flows 2 and 3 (OSACT 2020 test added, disguised and clean fine-tunes, `recovery.py`).
- [ ] CNN-BiLSTM and MARBERT: flows 2 and 3, then `src/gap_analysis.py` and `src/recovery.py` for all 4 models.
- [ ] Team decision: OSACT 2022 (not OSACT 2020) as the main test for flows 1-2 (see Section 7).
- [ ] Team decision: keep approach 2 (Section 7b, `run.py --train_disguised`) as a 4th flow? Then CNN-BiLSTM and MARBERT need it too, and the plan needs a line on it.
- [ ] Timing benchmark for all models on one machine.
- [ ] Decide whether to use the OSACT 2020 official test labels.
