# Work Plan: Lightweight Arabic Offensive Tweet Detection

Step-by-step tasks for the project described in [project_plan.md](project_plan.md). Dataset, model (M1-M5) and metric definitions are in sections 6-8 of the project plan.

## Step 1: Environment setup
- [ ] Create a shared GitHub repository with folders `data/`, `src/`, `results/`, `report/`.
- [ ] Set up Python with PyTorch, Hugging Face `transformers`, `datasets`, `gensim`, `scikit-learn`, `pandas`, `matplotlib`.
- [ ] Set up a GPU environment (Google Colab or Kaggle) for MARBERT.
- [ ] Fix random seeds (e.g. 1, 2, 3) and record library versions.
- **Output:** working environment and repository.

## Step 2: Data collection
- [ ] Download OSACT 2022, OSACT 2020 and L-HSAB.
- [ ] Convert each to one format: `id, text, label` (label 1 = offensive, 0 = not offensive).
- [ ] Keep the official train/dev/test splits.
- **Output:** three clean CSV files per dataset (train, dev, test).

## Step 3: Data checks
- [ ] Remove duplicate tweets inside each dataset.
- [ ] Find tweets that appear in both OSACT 2020 and OSACT 2022; remove them from any test set used in cross-dataset tests.
- [ ] Record dataset statistics: size, class balance, average tweet length, emoji frequency.
- **Output:** data statistics table (report Table 1).

## Step 4: Preprocessing
- [ ] Replace user mentions with `@USER` and URLs with `URL`.
- [ ] Normalise letters: أ إ آ → ا, ى → ي, ة → ه; remove diacritics and tatweel (ـ).
- [ ] Reduce letters repeated 3+ times to 2.
- [ ] Keep emojis as tokens.
- [ ] Apply the same preprocessing to all models (MARBERT uses its own tokenizer after this step).
- **Output:** preprocessing script and preprocessed data.

## Step 5: Low-data subsets
- [ ] From the OSACT 2022 training set, sample 500 and 1,000 tweets with the same class balance as the full set.
- [ ] Create one subset per seed; save the tweet IDs so all models use the same subsets.
- **Output:** subset ID files.

## Step 6: Embeddings
- [ ] Download the AraVec Twitter word2vec model.
- [ ] Build the vocabulary from the training data; map words to AraVec vectors; initialise unknown words randomly.
- [ ] Record the out-of-vocabulary rate.
- **Output:** embedding matrix and OOV rate.

## Step 7: Recurrent models (M1-M3)
- [ ] Implement GRU, BiLSTM and CNN-BiLSTM classifiers in PyTorch.
- [ ] Use class-weighted cross-entropy to handle class imbalance.
- [ ] Tune learning rate, dropout and hidden size on the dev set; select the best epoch by dev macro-F1 (early stopping).
- **Output:** training script and saved model checkpoints.

## Step 8: Transformer model (M4)
- [ ] Fine-tune MARBERT with a classification head (3-5 epochs, learning rate around 2e-5, max length 128).
- [ ] Use the same class weights, splits and early stopping rule as Step 7.
- **Output:** fine-tuning script and saved checkpoint.

## Step 9: Experiments
- [ ] **E1, full data:** train M1-M4 on the full OSACT 2022 training set.
- [ ] **E2, low data:** train M1-M4 on the 500 and 1,000 tweet subsets.
- [ ] **E3, second dataset:** repeat E1 on OSACT 2020.
- [ ] **E4, unseen data:** test the E1 models on L-HSAB without retraining.
- [ ] Run every setting with 3 seeds.
- **Output:** results files for all experiments.

## Step 10: Efficiency measurement
- [ ] Measure all models on the same machine and record its CPU, GPU and RAM.
- [ ] Run 50 warm-up predictions, then time 1,000 test tweets one at a time on CPU.
- [ ] Measure GPU throughput at batch size 64.
- [ ] Record peak memory, parameter count, file size and training time.
- **Output:** efficiency table (report Table 3).

## Step 11: Optional model (M5)
- [ ] If time allows, add a small or distilled BERT or a small Mamba model and repeat Steps 9-10 for it.
- **Output:** extra rows in the results and efficiency tables.

## Step 12: Analysis
- [ ] Results table: macro-F1 per model, dataset and training size (mean ± std).
- [ ] Figure 1: macro-F1 vs CPU latency per tweet, one point per model.
- [ ] Figure 2: macro-F1 vs training size (500 / 1,000 / full) for each model.
- [ ] Error analysis: review about 50 misclassified tweets per model (spelling tricks, sarcasm, missing context).
- **Output:** final tables, figures and error analysis notes.

## Step 13: Report and presentation
- [ ] Write the report: introduction, related work, datasets, models, experiments, results, discussion, conclusion.
- [ ] Prepare presentation slides with the two main figures.
- [ ] Clean the repository and add a README explaining how to reproduce the results.
- **Output:** final report, slides and repository.
