# Project Plan: Arabic Offensive Tweet Detection under Disguised Spelling

## 1. Overview

- **Title:** Does MARBERT keep its lead when offensive Arabic tweets are disguised? A comparison with small sequence models
- **Main question:** Does MARBERT's accuracy advantage over small recurrent models survive when Arabic words are disguised by spelling tricks, and for which tricks does it shrink or reverse?
- **Course option:** D3, a new comparison of at least 4 literature models on the same datasets, with at least 3 sequence models
- **Aim:** train three small recurrent models and MARBERT on clean tweets, test all of them on clean and disguised copies of the same tweets, then fine-tune them on disguised tweets and see which model recovers most; compare accuracy, speed and memory
- **Three flows** (every model, 3 seeds each). Training is always on OSACT 2022 first; the main test set is OSACT 2020, which no model saw in clean training:

  | Flow | Training | Test (OSACT 2020 test split) |
  |---|---|---|
  | 1 | clean OSACT 2022 | clean tweets |
  | 2 | clean OSACT 2022, no extra training | disguised tweets |
  | 3 | clean OSACT 2022, then fine-tuned on **disguised** OSACT 2020 train | the same disguised tweets as flow 2 |
  | 3, control | clean OSACT 2022, then fine-tuned on **clean** OSACT 2020 train | the same tweets |

  The control is needed because fine-tuning also teaches OSACT 2020 itself (its topics, 20% offensive instead of 35%). The effect of the disguises = flow 3 minus the control.

## 2. Motivation

- Social media platforms must detect aggression and foul language as posts arrive.
- The most accurate Arabic models (AraBERT, MARBERT) have about 135-160M parameters and are slow on CPU.
- Real-time Arabic detection is described as "still in its infancy", and published studies report no latency figures ([Allwaibed et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12571721/)).
- People change the spelling of words to get past automatic filters. In political Arabic Facebook posts, letter replacement made up 41% of these tricks and splitting words 30% [17].
- Models are normally compared on clean test tweets only, so their scores may not show how they behave on disguised text.

## 3. Literature review

### Key findings

- **BERT beats RNNs on accuracy.** Fine-tuned Arabic BERTs score about 7-19 macro-F1 points higher than RNNs with word vectors on hard tasks, but only about 2 points on large, simple binary tasks [1], [2].
- **Shared-task winners are all Transformers.** On OSACT 2022 the best offensive-detection score was 0.852 macro-F1 [3].
- **Small models are much faster.** Distilled or small models run about 7x faster on CPU and lose only 1-2 F1 points on their own test data [5], [6].
- **LLMs are not the answer for real-time use.** Prompted GPT models score below fine-tuned Arabic BERTs and are far slower and more costly [7], [8], [9].
- **Spelling changes can reverse the ranking in English.** BERT led a word-level BiLSTM by 11 accuracy points on clean text, but was 13 points behind after one-letter attacks [18].
- **In Arabic the evidence is mixed.** MARBERT fell from 99 to 86 on sentiment tweets with look-alike letters, while AraBERT fell from 94 to 0 [19]. In a separate study, a word-level Arabic BiLSTM fell from 80 to about 54.5 after changing one letter [20].
- **Cost is rarely measured.** A 2025 review found no Arabic study that reports latency or model size [10].

### Key papers

| # | Paper | What they did | Main result |
|---|---|---|---|
| 1 | Daouadi et al., 2024 | Compared CNN, LSTM, BiLSTM (AraVec) with AraBERT on 11.6K Arabic hate tweets | BiLSTM 51.5 vs AraBERT 70.8 macro-F1 |
| 2 | Hatem et al., 2025 | Compared fastText with MARBERTv2 on 49.6K Arabic toxic tweets | 90.3 vs 92.4 F1 |
| 3 | Mubarak et al., 2022 (OSACT5) | Arabic offensive and hate speech shared task, 12,698 tweets | Best offensive macro-F1 0.852 |
| 4 | Almolhis & Alhazmi, 2026 | CPU speed and energy benchmark of SVM, fastText, CNN, BiLSTM and MARBERT, incl. L-HSAB | MARBERT 0.798 vs best small model 0.700; MARBERT uses ~3,000x more energy (estimated) |
| 5 | Tillmann et al., 2024 (preprint) | Distilled a 4-layer model for hate and profanity detection | 9.4 ms vs 63.7 ms per post on CPU |
| 6 | Chvasta et al., 2022 | Distilled BERT (110M) into a CNN (8M) for toxicity | Same accuracy on test data, much worse on harder tests |
| 7 | Abdelali et al., 2024 (LAraBench) | GPT-4 vs fine-tuned models on Arabic offensive and hate tasks | Offensive 0.874 vs 0.905; hate 0.644 vs 0.823 |
| 8 | Khondaker et al., 2023 (GPTAraEval) | ChatGPT vs MARBERTv2 on Arabic tasks | Offensive 60-74 vs 97.4 macro-F1 |
| 9 | Tereshchenko & Hämäläinen, 2025 (preprint) | Speed and cost of DistilBERT vs GPT models for toxic chat | 100 ms vs ~800 ms per message; $5 vs ~$1,500 per 1M messages |
| 10 | Allwaibed et al., 2025 | Review of 35 Arabic cyberbullying studies | No study reports latency or model size |
| 17 | Hosny & Nasef, 2025 | How users disguise Arabic words on Facebook | Replacement 41%, splitting 30%, addition 12% |
| 18 | Pruthi et al., 2019 | BERT vs word BiLSTM under spelling attacks, English | BERT 90.3 to 45.8, BiLSTM 79.2 to 58.6 (accuracy) |
| 19 | Alajmi et al., 2026 (preprint) | Attacks on Arabic Transformers, sentiment tweets | Look-alike letters: MARBERT 99 to 86 (accuracy) |
| 20 | Alshemali & Kalita, 2021 | One-letter changes on Arabic word-level models | BiLSTM 80 to about 54.5 (accuracy) |
| 21 | Alshahrani & Aksoy, 2025 | Attacks on MARBERTv2 + BiGRU, OSACT 2020 | Offensive macro-F1 93 to 87 |

### Research gap

- To our knowledge, no published study applies the same spelling disguises to both word-embedding recurrent models and MARBERT on the same Arabic offensive tweets and reports the gap for each disguise type.
- The closest Arabic work [21] attacks a Transformer with recurrent layers on top, not a separate small recurrent model.
- Training on disguised text is not new by itself: [21] fine-tuned MARBERTv2 + BiGRU on attacked tweets (offensive macro-F1 87 to 88). To our knowledge, no study compares how much MARBERT and small recurrent models each recover after fine-tuning on disguised tweets, per trick, including tricks not seen in fine-tuning.
- No study we found measures CPU speed, memory and model size next to accuracy on disguised Arabic text. The closest cost benchmark [4] uses clean text and only estimates energy.

Numbers in brackets refer to the reference list in Section 12.

## 4. Research questions

**Gap** = macro-F1 of MARBERT minus macro-F1 of the small model.

- **RQ1 (main):** Does MARBERT's lead over the small recurrent models survive disguised spelling, and for which tricks does it shrink or reverse?
- **RQ2:** Why? How does each trick change what the models see: more unknown words (`<unk>`) for the recurrent models, more word pieces for MARBERT?
- **RQ3:** Does the same pattern appear on OSACT 2022 (the training dataset) and on L-HSAB, a dataset none of the models was trained on?
  - L-HSAB is mostly Levantine, while OSACT is mostly Gulf and Egyptian, so this is a change of dataset *and* dialect together. We report it as one combined shift.
- **RQ4:** After fine-tuning on disguised tweets (flow 3), which model recovers most, beyond what fine-tuning on clean tweets of the same dataset gives (the control)? Does the recovery carry over to tricks not used in fine-tuning (digit, swap)?
- **RQ5:** What does MARBERT's accuracy cost in CPU time, memory and size, and is it worth it on disguised text?

## 5. Scope

- Task: binary classification, **offensive** vs **not offensive**.
- Dialect is not used as a feature, a data split or a reported result.
- Hate-speech and fine-grained labels are not part of the main task.
- Models are first trained on clean OSACT 2022 tweets. Flow 3 fine-tunes them on disguised OSACT 2020 tweets (and the control on clean ones); there is no other training on disguised text.
- Training with only 500 or 1,000 tweets is no longer a research question. The BiLSTM runs already finished for it used older training settings. They stay in the repo as extra results and are not compared with the new runs.

## 6. Datasets

| Dataset | Size | Labels | Role |
|---|---|---|---|
| [OSACT 2022 (OSACT5)](https://aclanthology.org/2022.osact-1.20) | 12,698 tweets, official 70/10/20 split | offensive ~35%, hate speech ~11% | Clean training of all models; second test set |
| [OSACT 2020 (OSACT4)](https://lrec2020.lrec-conf.org/media/proceedings/Workshops/Books/OSACT2020book.pdf) | 10,000 tweets, official 70/10/20 split | offensive ~20%, hate speech ~5% | Main test set; its train and val splits are used for fine-tuning in flow 3 |
| [L-HSAB](https://aclanthology.org/W19-3512/) | 5,846 tweets | normal 3,650 / abusive 1,728 / hate 468 | Unseen-data test set |

- All three datasets are released with tweet text. We use the copies on the Hugging Face Hub (`arbml/osact5_hatespeech`, `arbml/OSACT4_hatespeech`, `arbml/L_HSAB`).
- For L-HSAB, *abusive* and *hate* are merged into *offensive*.
- **Our splits.** The Hub copies of OSACT 2020 and 2022 contain only the official train and dev splits; the test labels are not included. So:
  - our **test set** is the official **dev** split (10% of each dataset);
  - our **val set** (for early stopping) is a stratified 20% of the official train split;
  - our **train set** is the other 80% of the official train split.
  - This gives about 56% train, 14% val and 10% test of the full dataset.
- Because our test set is the official dev split, our scores are **not directly comparable** with the shared-task scores, which were measured on the official test split. We quote those only as rough reference points.
- Exact duplicates within a split are removed, and any test tweet that also appears in a train or val split of *any* of the datasets is removed, so every test set is unseen for every model.

## 7. Models

| # | Model | Family | Role |
|---|---|---|---|
| M1 | GRU + AraVec embeddings | Sequence (RNN) | Smallest recurrent model |
| M2 | BiLSTM + AraVec embeddings | Sequence (RNN) | Standard recurrent model |
| M3 | CNN-BiLSTM + AraVec embeddings | Sequence (CNN + RNN) | Mazajak-style hybrid [15]; CNN finds local word patterns, BiLSTM reads word order |
| M4 | MARBERTv2, fine-tuned | Transformer | Accuracy upper bound; pretrained on 1B Arabic tweets [14] |
| M5 (optional) | Small or distilled Arabic BERT, or small Mamba | Transformer / state-space | Middle point between M1-M3 and M4 in size, speed and accuracy. Only if M1-M4 are finished |

- AraVec [16]: pretrained Arabic word2vec embeddings trained on tweets (we use Twitter, CBOW, 300 dimensions, unigrams).
- M1-M3 share the same tokenizer, preprocessing, embeddings and data splits.
- M1-M3 use 1 layer and 128 hidden units (training settings: Section 9, *Training recipe*).
- M1-M3 read whole words, so a disguised word can become unknown. M4 cuts unknown words into smaller known pieces.

## 8. Evaluation metrics

- **Accuracy metrics:** macro-F1 (primary), F1 of the offensive class, accuracy, confusion matrix.
- **Robustness metrics:**
  - drop in macro-F1 from clean to disguised tweets, per model and trick
  - gap (MARBERT minus small model) and its change from clean to disguised tweets, with a 95% range from a paired bootstrap over the test tweets
  - share of tweets that still differ after text cleaning, `<unk>` rate (M1-M3) and word pieces per tweet (M4)
- **Fine-tuning metrics (flow 3):**
  - gain = macro-F1 after fine-tuning on disguised tweets minus before, per model and trick
  - control gain = the same for the fine-tune on clean tweets; effect of the disguises = gain minus control gain, with a 95% range
  - effect for tricks used in fine-tuning (look-alike, dot, space) vs. unseen tricks (number, swap)
  - change on clean tweets (does fine-tuning hurt normal spelling?) and MARBERT's effect minus each small model's
- **Cost metrics:**
  - number of parameters and model file size (MB)
  - CPU latency per tweet, batch size 1 (the real-time case)
  - GPU throughput, tweets per second at batch size 64
  - peak memory during prediction
  - training time
- Every model is trained with 3 random seeds and reported as mean ± standard deviation.
- For M1-M3 we also report the vocabulary OOV rate (words AraVec does not know) and, per test set, the share of words that become `<unk>`.
- CPU latency is measured from the raw tweet, so it includes text cleaning, which every model needs in real use.

## 9. Method

The step numbers are also used in the code comments.

1. **Framework.** One shared training loop, metrics and benchmark script for all models (`docs/framework_guide.md`).
2. **Download** the three datasets from the Hugging Face Hub.
3. **Splits and duplicate checks.** Map labels to offensive / not offensive, make the train / val / test splits described in Section 6, remove duplicates and test tweets seen in any train or val split (including across datasets), and save size and class-share statistics.
4. **Text normalisation**, the same for all models: remove diacritics and tatweel; unify alef, ya and ta marbuta forms; replace URLs and mentions with `URL` and `@USER`; reduce letters repeated 3+ times to 2; remove Latin words and digits; split hashtags into words; keep punctuation and emojis as separate tokens.
5. **Disguised copies** (`src/disguise.py`). Each trick makes one small change to a word in the **raw** tweet, before cleaning. Words are chosen at random, 20% or 50% of the Arabic words with 3+ letters. Every model gets identical text, checked by fingerprints (`data/disguised_fingerprints.json`).
   - **Test copies:** every test tweet with every trick and amount (disguise seed 1).
   - **Fine-tuning copies (flow 3):** one copy of every OSACT 2020 train and val tweet, offensive and normal alike (otherwise "strange spelling" would mean "offensive"), each with one of 3 tricks (look-alike, dot, space) at 20% or 50%, picked at random (other seeds than the test). These are the most documented types: replacement 41% and splitting 30% of Arabic disguises [17]. Number and swap are kept out of fine-tuning, to test whether the recovery carries over to unseen tricks.

   | Trick | Example | After our cleaning |
   |---|---|---|
   | Look-alike letter | كلب → كلت | stays |
   | Dot inside the word | كلب → ك.لب | word is split, the dot is its own token |
   | Number for a letter | حمار → 7مار | the letter is lost |
   | Swapped letters | حمار → حامر | stays |
   | Space inside the word | كلب → ك لب | word is split |
   | Tatweel (sanity check) | كلب → كـلب | undone, so scores must not change |

6. **Vocabulary and AraVec** (M1-M3). The vocabulary contains training words seen at least twice, training words that AraVec knows, and the 50,000 most frequent AraVec words, so that words missing from the training set or used only in another dialect are not all unknown.
7. **Models** M1-M4 (and optionally M5), all using the same splits and preprocessing.
8. **Training.** Choose the learning rate and dropout on the val set, then train each model on the full OSACT 2022 training set, clean tweets, seeds 1, 2, 3: 4 models x 3 seeds = 12 runs. All settings are in *Training recipe* below.
9. **Flows 1 and 2, testing** on OSACT 2020 (main), OSACT 2022 and L-HSAB: clean tweets, then the disguised copies (`src/robustness.py`). No retraining.
10. **Flow 3, fine-tuning** (`src/finetune.py`). Each of the 12 clean models is trained further on the disguised OSACT 2020 train copies, with the best epoch picked on the disguised OSACT 2020 val copies (12 runs), and, as the control, on the clean OSACT 2020 train tweets (12 runs). Settings: *Fine-tuning settings* below. Then the same test as step 9, on the same tweets.
11. **Efficiency benchmark** on one machine: size, CPU latency per tweet (batch size 1, one thread), peak memory, GPU throughput (batch size 64).
12. **Gap analysis and report** (`src/gap_analysis.py` for flows 1-2, `src/recovery.py` for flow 3): answer RQ1-RQ5 with tables and plots.

The commands for every step are in [step_by_step.md](step_by_step.md).

### Training recipe

The settings follow published work, mainly the closest benchmark [4], which also compares a BiLSTM with MARBERT on Arabic text.

**All 4 models**

| Setting | Value | Source |
|---|---|---|
| Loss | Class-weighted | [4] |
| Seeds | 3 (1, 2, 3) | [4] |
| Gradient clipping | 1.0 | [22] |
| Epoch we keep | Best val macro-F1 | Our choice, the same for every model |

**GRU, BiLSTM, CNN-BiLSTM (M1-M3)**

| Setting | Value | Source |
|---|---|---|
| Network | 1 layer, 128 units (per direction), max-pooling | [4] |
| CNN part (M3 only) | 300 filters of size 3 | [23] |
| Word vectors | AraVec, 300 dimensions | [1] |
| Word vectors updated in training | Yes | Our choice |
| Optimizer and batch size | Adam, 64 | [4] |
| Epochs | Up to 20, stop after 3 without improvement on val | [4] |
| Maximum length | 64 words | [4] |
| Learning rate | Chosen on val: 0.001 or 0.003 | [4] |
| Dropout | Chosen on val: 0.25 or 0.5 | [4] |

**MARBERT (M4)**

| Setting | Value | Source |
|---|---|---|
| Optimizer | AdamW, weight decay 0.01 | [4] |
| Warm-up | Learning rate rises over the first epoch, then stays constant | Our choice (no fixed end to decay towards) |
| Batch size | 32 | [4] |
| Learning rate | Chosen on val: 0.000002 or 0.00001 | 0.000002 in [14], 0.00001 in [24] |
| Epochs | No fixed number: stop after 5 without improvement on val (30 at most, as a safety limit) | Our choice; [14] trains for 25 |
| Maximum length | 128 word pieces | [25]; [4] uses 64 |

**How the settings are chosen**

1. **Tune with seed 1, looking only at val macro-F1:** 4 runs for each small model and 2 for MARBERT, 14 in total.
2. **Lock the settings.** Nobody changes them after this.
3. **Final runs:** 4 models x 3 seeds = 12, including the BiLSTM again, because its first runs used older settings.

MARBERT was first trained with learning rate 0.00001 or 0.00002 for up to 5 epochs (version 1). It reached its best val score after 2 epochs and then overfitted, so we retrained it (version 2) as MARBERTv2 (`UBC-NLP/MARBERTv2`, the same word pieces as MARBERT, pretrained on more data [14]), with the much smaller learning rate of MARBERT's authors [14] and no fixed number of epochs. MARBERT therefore stops after 5 epochs without improvement, the small models after 3; we state this in the report. Only version 2 results are reported.

### Fine-tuning settings (flow 3)

Our choice, the same for every model: each model continues with **its own locked settings** from the clean training (learning rate, dropout, batch size, epochs, patience, warm-up for MARBERT) and starts from its clean weights. So the only things that change are the tweets and their spelling. The small models keep their vocabulary: a disguised word they never saw stays `<unk>`, as it would in real use. Every model is fine-tuned on the same tweets, 3 seeds, 2 versions (disguised, clean control): 4 x 3 x 2 = 24 runs.

## 10. Possible outcomes

| Outcome | What we would see | What it would mean |
|---|---|---|
| Lead holds | Gap stays about the same | MARBERT's extra cost still buys accuracy on disguised text |
| Lead shrinks or reverses | Gap falls, or drops below zero | Clean test scores oversell MARBERT |
| Lead grows | Small models fall faster | Whole-word vectors are the weak point |
| Depends on the trick | Gap moves differently per trick | The type of disguise matters more than the model family |

- Every outcome answers RQ1. We always report the raw scores next to the gap, because a gap can also shrink when all models fail.
- **Flow 3 (RQ4), our guess, not a result:** the small models have a fixed vocabulary, so many disguised words stay `<unk>` even after fine-tuning; MARBERT can learn the new word pieces and may recover more. If the small models recover as much, cheap fine-tuning on disguised text would be enough to close the gap. If the recovery is only on the tricks seen in fine-tuning, the models memorised the tricks rather than learning to read disguised words.
- The English attacks in [18] search for the most harmful change. Ours are random, so smaller drops are expected.

## 11. Risks and mitigation

| Risk | Mitigation |
|---|---|
| Class imbalance (most tweets are not offensive) | Macro-F1 as main metric, class weights, per-class scores |
| Disguises are automatic, not written by real users | Use trick types documented for Arabic [17]; state it as a limitation |
| Random words are disguised, not only the offensive ones | Same text for every model; state it as a limitation |
| The number trick only fits words with certain letters, so it changes fewer words | Report the share of words really changed for every trick |
| Words missing from AraVec | Add training words AraVec knows and the 50k most frequent AraVec words to the vocabulary; random initialisation for the rest; report OOV and `<unk>` rates |
| Unfair speed comparison | Same machine, one CPU thread, warm-up runs, median and p95 over 1,000 tweets, cleaning included for every model |
| Limited GPU time | MARBERT fine-tuning on 7,100 tweets, then 6 short fine-tunes on 5,452 tweets, fits within free Colab/Kaggle limits |
| Overlapping tweets between datasets | Duplicate check in Step 3 (Section 9) |
| Fine-tuning gain comes from seeing OSACT 2020, not from the disguises | Control fine-tune on clean OSACT 2020; report the effect = disguised minus control |
| Fine-tuning on the test tweets by mistake | Fine-tuning uses only OSACT 2020 train and val; test tweets that appear in any train or val split were removed in Step 3 |
| Models learn the exact tricks of the test | Number and swap are never used in fine-tuning; fine-tuning copies use other random seeds than the test copies |

## 12. References

1. Daouadi, Boualleg, and Guehairia, "Comparing pre-trained language model for Arabic hate speech detection," *Computación y Sistemas*, vol. 28, no. 2, 2024. [Link](https://scielo.org.mx/j/cys/a/VypTG8PZb6PBPRbJgbb7QGm/?lang=en)
2. Hatem, Omar, Ali, and Farghaly, "Tackling toxicity in Arabic social media through advanced detection techniques," *Scientific Reports*, 2025. [Link](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12638896/)
3. Mubarak, Al-Khalifa, and Al-Thubaity, "Overview of OSACT5 shared task on Arabic offensive language and hate speech detection," *Proc. OSACT5 Workshop, LREC*, 2022. [Link](https://aclanthology.org/2022.osact-1.20)
4. Almolhis and Alhazmi, "Accuracy, CPU time and estimated energy of lightweight models for Arabic dialectal text classification: A single-core benchmark," *Electronics*, vol. 15, no. 23, 5550, 2026. [Link](https://www.mdpi.com/2079-9292/15/23/5550)
5. Tillmann, Trivedi, and Bhattacharjee, "Efficient models for the detection of hate, abuse and profanity," arXiv:2402.05624 (preprint), 2024. [Link](https://arxiv.org/abs/2402.05624)
6. Chvasta et al., "Lost in distillation: A case study in toxicity modeling," *Proc. WOAH*, 2022. [Link](https://aclanthology.org/2022.woah-1.9)
7. Abdelali et al., "LAraBench: Benchmarking Arabic AI with large language models," *Proc. EACL*, 2024. [Link](https://aclanthology.org/2024.eacl-long.30)
8. Khondaker et al., "GPTAraEval: A comprehensive evaluation of ChatGPT on Arabic NLP," *Proc. EMNLP*, 2023. [Link](https://aclanthology.org/2023.emnlp-main.16)
9. Tereshchenko and Hämäläinen, "Efficient toxicity detection in gaming chats: A comparative study of embeddings, fine-tuned transformers and LLMs," arXiv:2510.17924 (preprint), 2025. [Link](https://arxiv.org/abs/2510.17924)
10. Allwaibed, Anbar, Manickam, and Bintang, "Cyberbullying detection approaches for Arabic texts: A systematic literature review," *Frontiers in Artificial Intelligence*, vol. 8, 2025. [Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC12571721/)
11. H. Mubarak, K. Darwish, W. Magdy, T. Elsayed, H. Al-Khalifa, "Overview of OSACT4 Arabic Offensive Language Detection Shared Task," *Proc. OSACT4 Workshop, LREC*, 2020. [Link](https://lrec2020.lrec-conf.org/media/proceedings/Workshops/Books/OSACT2020book.pdf)
12. H. Mulki, H. Haddad, C. Bechikh Ali, H. Alshabani, "L-HSAB: A Levantine Twitter Dataset for Hate Speech and Abusive Language," *Proc. 3rd Workshop on Abusive Language Online*, 2019. [Link](https://aclanthology.org/W19-3512/)
13. H. Mubarak, A. Rashed, K. Darwish, Y. Samih, A. Abdelali, "Arabic Offensive Language on Twitter: Analysis and Experiments," *Proc. WANLP*, 2021. [Link](https://aclanthology.org/2021.wanlp-1.13)
14. M. Abdul-Mageed, A. Elmadany, E. M. B. Nagoudi, "ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic," *Proc. ACL*, 2021. [Link](https://aclanthology.org/2021.acl-long.551/)
15. I. Abu Farha, W. Magdy, "A Comparative Study of Effective Approaches for Arabic Sentiment Analysis," *Information Processing & Management*, 2021. [Link](https://core.ac.uk/download/483869709.pdf)
16. A. B. Soliman, K. Eissa, S. R. El-Beltagy, "AraVec: A set of Arabic Word Embedding Models for use in Arabic NLP," *Procedia Computer Science*, vol. 117, 2017. [Link](https://github.com/bakrianoo/aravec)
17. Hosny and Nasef, "Lexical algorithmic resistance: Tactics of deceiving Arabic content moderation algorithms on Facebook," 2025. [Link](https://api.repository.cam.ac.uk/server/api/core/bitstreams/ece27ce7-0608-44d2-85a2-9d6fa4e653a6/content)
18. Pruthi, Dhingra, and Lipton, "Combating adversarial misspellings with robust word recognition," *Proc. ACL*, 2019. [Link](https://arxiv.org/abs/1905.11268)
19. Alajmi, Salman, and Ahmad, "Evaluation of adversarial robustness in Arabic language models," arXiv:2607.25814 (preprint), 2026. [Link](https://arxiv.org/abs/2607.25814)
20. Alshemali and Kalita, "Character-level adversarial examples in Arabic," 2021. [Link](https://lin-web.clarkson.edu/class/cs607/cs607.fa2022/alshahsf/Alshemali-and-Kalita-2021.pdf)
21. Alshahrani and Aksoy, "Adversarially robust multitask learning for offensive and hate speech detection in Arabic text," *Applied Sciences*, vol. 15, no. 17, 9602, 2025. [Link](https://www.mdpi.com/2076-3417/15/17/9602)
22. M. Mosbach, M. Andriushchenko, D. Klakow, "On the Stability of Fine-Tuning BERT: Misconceptions, Explanations, and Strong Baselines," *Proc. ICLR*, 2021. [Link](https://arxiv.org/abs/2006.04884)
23. I. Abu Farha, W. Magdy, "Multitask Learning for Arabic Offensive Language and Hate-Speech Detection," *Proc. OSACT4 Workshop, LREC*, 2020. [Link](https://aclanthology.org/2020.osact-1.14)
24. S. Alzu'bi, T. Castro Ferreira, L. Pavanelli, M. Al-Badrashiny, "aiXplain at Arabic Hate Speech 2022: An Ensemble Based Approach to Detecting Offensive Tweets," *Proc. OSACT5 Workshop, LREC*, 2022. [Link](https://aclanthology.org/2022.osact-1.28.pdf)
25. F. Husain, O. Uzuner, "Fine-Tuning Approach for Arabic Offensive Language Detection System: BERT-Based Model," arXiv:2203.03542 (preprint), 2022. [Link](https://arxiv.org/abs/2203.03542)
