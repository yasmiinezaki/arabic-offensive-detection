# Project Plan: Lightweight Arabic Offensive Tweet Detection

## 1. Overview

- **Title:** Lightweight sequence models for real-time Arabic offensive tweet detection
- **Course option:** D3, a new comparison of at least 4 literature models on the same datasets, with at least 3 sequence models
- **Aim:** compare small recurrent models with a large Arabic Transformer for detecting offensive Arabic tweets, measuring accuracy, speed and memory, with full and with limited labelled data

## 2. Motivation

- Social media platforms must detect aggression and foul language as posts arrive.
- The most accurate Arabic models (AraBERT, MARBERT) have about 135-160M parameters and are slow on CPU.
- Real-time Arabic detection is described as "still in its infancy", and published studies report no latency figures ([Allwaibed et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12571721/)).
- Labelled offensive-language data is expensive to create, so models that work with few labels are valuable.

## 3. Literature review

### Key findings

- **BERT beats RNNs on accuracy.** Fine-tuned Arabic BERTs score about 7-19 macro-F1 points higher than RNNs with word vectors on hard tasks, but only about 2 points on large, simple binary tasks [1], [2].
- **Shared-task winners are all Transformers.** On OSACT 2022 the best offensive-detection score was 0.852 macro-F1 [3].
- **Small models are much faster.** Distilled or small models run about 7x faster on CPU and lose only 1-2 F1 points on their own test data [5], [6].
- **LLMs are not the answer for real-time use.** Prompted GPT models score below fine-tuned Arabic BERTs and are far slower and more costly [8], [9], [10].
- **Few labels can be enough.** With well-chosen examples, about 170 labels reached 90% of full-data F1 in English [7].
- **Cost is rarely measured.** A 2025 review found no Arabic study that reports latency or model size [11].

### Key papers

| # | Paper | What they did | Main result |
|---|---|---|---|
| 1 | Daouadi et al., 2024 | Compared CNN, LSTM, BiLSTM (AraVec) with AraBERT on 11.6K Arabic hate tweets | BiLSTM 51.5 vs AraBERT 70.8 macro-F1 |
| 2 | Hatem et al., 2025 | Compared fastText with MARBERTv2 on 49.6K Arabic toxic tweets | 90.3 vs 92.4 F1 |
| 3 | Mubarak et al., 2022 (OSACT5) | Arabic offensive and hate speech shared task, 12,698 tweets | Best offensive macro-F1 0.852 |
| 4 | Almolhis & Alhazmi, 2026 | CPU speed and energy benchmark of SVM, fastText, CNN, BiLSTM and MARBERT, incl. L-HSAB | MARBERT 0.798 vs best small model 0.700; MARBERT uses ~3,000x more energy (estimated) |
| 5 | Tillmann et al., 2024 (preprint) | Distilled a 4-layer model for hate and profanity detection | 9.4 ms vs 63.7 ms per post on CPU |
| 6 | Chvasta et al., 2022 | Distilled BERT (110M) into a CNN (8M) for toxicity | Same accuracy on test data, much worse on harder tests |
| 7 | Kirk et al., 2022 | Active learning for abusive language with few labels | 90% of full F1 with ~170 labels |
| 8 | Abdelali et al., 2024 (LAraBench) | GPT-4 vs fine-tuned models on Arabic offensive and hate tasks | Offensive 0.874 vs 0.905; hate 0.644 vs 0.823 |
| 9 | Khondaker et al., 2023 (GPTAraEval) | ChatGPT vs MARBERTv2 on Arabic tasks | Offensive 60-74 vs 97.4 macro-F1 |
| 10 | Tereshchenko & Hämäläinen, 2025 (preprint) | Speed and cost of DistilBERT vs GPT models for toxic chat | 100 ms vs ~800 ms per message; $5 vs ~$1,500 per 1M messages |
| 11 | Allwaibed et al., 2025 | Review of 35 Arabic cyberbullying studies | No study reports latency or model size |

### Research gap

- No study compares GRU, BiLSTM and CNN-BiLSTM with MARBERT on the same Arabic offensive tweet data over several runs.
- No study measures CPU speed, memory and model size next to macro-F1. The closest work [4] only estimates costs and uses one offensive dataset.
- No study tests these models with only 500 or 1,000 labelled Arabic tweets.
- This project fills these gaps.

### Literature review references

1. Daouadi, Boualleg, and Guehairia, "Comparing pre-trained language model for Arabic hate speech detection," *Computación y Sistemas*, vol. 28, no. 2, 2024. [Link](https://scielo.org.mx/j/cys/a/VypTG8PZb6PBPRbJgbb7QGm/?lang=en)
2. Hatem, Omar, Ali, and Farghaly, "Tackling toxicity in Arabic social media through advanced detection techniques," *Scientific Reports*, 2025. [Link](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12638896/)
3. Mubarak, Al-Khalifa, and Al-Thubaity, "Overview of OSACT5 shared task on Arabic offensive language and hate speech detection," *Proc. OSACT5 Workshop, LREC*, 2022. [Link](https://aclanthology.org/2022.osact-1.20)
4. Almolhis and Alhazmi, "Accuracy, CPU time and estimated energy of lightweight models for Arabic dialectal text classification: A single-core benchmark," *Electronics*, vol. 15, no. 23, 5550, 2026. [Link](https://www.mdpi.com/2079-9292/15/23/5550)
5. Tillmann, Trivedi, and Bhattacharjee, "Efficient models for the detection of hate, abuse and profanity," arXiv:2402.05624 (preprint), 2024. [Link](https://arxiv.org/abs/2402.05624)
6. Chvasta et al., "Lost in distillation: A case study in toxicity modeling," *Proc. WOAH*, 2022. [Link](https://aclanthology.org/2022.woah-1.9)
7. Kirk, Vidgen, and Hale, "Is more data better? Re-thinking the importance of efficiency in abusive language detection with transformers-based active learning," *Proc. TRAC Workshop, COLING*, 2022. [Link](https://aclanthology.org/2022.trac-1.7)
8. Abdelali et al., "LAraBench: Benchmarking Arabic AI with large language models," *Proc. EACL*, 2024. [Link](https://aclanthology.org/2024.eacl-long.30)
9. Khondaker et al., "GPTAraEval: A comprehensive evaluation of ChatGPT on Arabic NLP," *Proc. EMNLP*, 2023. [Link](https://aclanthology.org/2023.emnlp-main.16)
10. Tereshchenko and Hämäläinen, "Efficient toxicity detection in gaming chats: A comparative study of embeddings, fine-tuned transformers and LLMs," arXiv:2510.17924 (preprint), 2025. [Link](https://arxiv.org/abs/2510.17924)
11. Allwaibed, Anbar, Manickam, and Bintang, "Cyberbullying detection approaches for Arabic texts: A systematic literature review," *Frontiers in Artificial Intelligence*, vol. 8, 2025. [Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC12571721/)

## 4. Research questions

- **RQ1:** How much macro-F1 do small recurrent models lose compared with MARBERT?
- **RQ2:** How much faster and smaller are they at prediction time on CPU?
- **RQ3:** Which models stay accurate when trained on only 500 or 1,000 labelled tweets?
- **RQ4:** How well do the models perform on tweets from a dataset they were not trained on?

## 5. Scope

- Task: binary classification, **offensive** vs **not offensive**.
- Dialect is not used as a feature, a data split or a reported result.
- Hate-speech and fine-grained labels are not part of the main task.

## 6. Datasets

| Dataset | Size | Labels | Role |
|---|---|---|---|
| [OSACT 2022 (OSACT5)](https://aclanthology.org/2022.osact-1.20) | 12,698 tweets, 70/10/20 split | offensive ~35%, hate speech ~11% | Main dataset |
| [OSACT 2020 (OSACT4)](https://lrec2020.lrec-conf.org/media/proceedings/Workshops/Books/OSACT2020book.pdf) | 10,000 tweets, 70/10/20 split | offensive ~20%, hate speech ~5% | Second dataset |
| [L-HSAB](https://aclanthology.org/W19-3512/) | 5,846 tweets | normal 3,650 / abusive 1,728 / hate 468 | Unseen-data test set |

- All three datasets are released with tweet text.
- For L-HSAB, *abusive* and *hate* are merged into *offensive*.

## 7. Models

| # | Model | Family | Role |
|---|---|---|---|
| M1 | GRU + AraVec embeddings | Sequence (RNN) | Smallest recurrent model |
| M2 | BiLSTM + AraVec embeddings | Sequence (RNN) | Standard recurrent model |
| M3 | CNN-BiLSTM + AraVec embeddings | Sequence (CNN + RNN) | Mazajak-style hybrid; CNN finds local word patterns, BiLSTM reads word order |
| M4 | MARBERT, fine-tuned | Transformer | Accuracy upper bound; pretrained on 1B Arabic tweets |
| M5 (optional) | Small or distilled BERT, or small Mamba | Transformer / state-space | Middle point between M1-M3 and M4 |

- AraVec: pretrained Arabic word2vec embeddings trained on tweets.
- M1-M3 share the same tokenizer, preprocessing, embeddings and data splits.
- M1-M3 use 1-2 layers and 128 hidden units.

## 8. Evaluation metrics

- **Accuracy metrics:** macro-F1 (primary), F1 of the offensive class, accuracy, confusion matrix.
- **Cost metrics:**
  - number of parameters and model file size (MB)
  - CPU latency per tweet, batch size 1 (the real-time case)
  - GPU throughput, tweets per second at batch size 64
  - peak memory during prediction
  - training time
- Every setting is run with 3 random seeds and reported as mean ± standard deviation.

## 9. Work plan

- The step-by-step work plan (Steps 1-13, with tasks and outputs) is in [work_plan.md](work_plan.md).

## 10. Timeline

| Week | Steps |
|---|---|
| 1 | Steps 1-5: setup, data, checks, preprocessing, subsets |
| 2 | Steps 6-7: embeddings and recurrent models |
| 3 | Step 8: MARBERT fine-tuning; start Step 9 (E1) |
| 4 | Step 9: E2, E3, E4 |
| 5 | Steps 10-12: efficiency measurement, optional M5, analysis |
| 6 | Step 13: report and presentation |

## 11. Expected outcomes

- MARBERT is expected to give the highest macro-F1; shared-task winners reached about 0.85 (OSACT 2022) and 0.90 (OSACT 2020).
- The recurrent models are expected to be a few points lower but many times smaller and faster on CPU.
- The low-data experiments show whether this gap grows or shrinks with fewer labels.

## 12. Risks and mitigation

| Risk | Mitigation |
|---|---|
| Class imbalance (most tweets are not offensive) | Macro-F1 as main metric, class weights, per-class scores |
| Obfuscated spelling of offensive words | Letter normalisation, repeated-letter reduction |
| Words missing from AraVec | Report OOV rate; random initialisation for unknown words |
| Unfair speed comparison | Same machine, warm-up runs, averages over 1,000 tweets |
| Limited GPU time | MARBERT fine-tuning on 12K tweets fits within free Colab/Kaggle limits |
| Overlapping tweets between datasets | Duplicate check in Step 3 |

## 13. References

1. H. Mubarak, K. Darwish, W. Magdy, T. Elsayed, H. Al-Khalifa, "Overview of OSACT4 Arabic Offensive Language Detection Shared Task," *Proc. OSACT4 Workshop, LREC*, 2020. [Link](https://lrec2020.lrec-conf.org/media/proceedings/Workshops/Books/OSACT2020book.pdf)
2. H. Mubarak, H. Al-Khalifa, A. Al-Thubaity, "Overview of OSACT5 Shared Task on Arabic Offensive Language and Hate Speech Detection," *Proc. OSACT5 Workshop, LREC*, 2022. [Link](https://aclanthology.org/2022.osact-1.20)
3. H. Mulki, H. Haddad, C. Bechikh Ali, H. Alshabani, "L-HSAB: A Levantine Twitter Dataset for Hate Speech and Abusive Language," *Proc. 3rd Workshop on Abusive Language Online*, 2019. [Link](https://aclanthology.org/W19-3512/)
4. H. Mubarak, A. Rashed, K. Darwish, Y. Samih, A. Abdelali, "Arabic Offensive Language on Twitter: Analysis and Experiments," *Proc. WANLP*, 2021. [Link](https://aclanthology.org/2021.wanlp-1.13)
5. M. Abdul-Mageed, A. Elmadany, E. M. B. Nagoudi, "ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic," *Proc. ACL*, 2021. [Link](https://aclanthology.org/2021.acl-long.551/)
6. I. Abu Farha, W. Magdy, "A Comparative Study of Effective Approaches for Arabic Sentiment Analysis," *Information Processing & Management*, 2021. [Link](https://core.ac.uk/download/483869709.pdf)
7. Allwaibed et al., "Cyberbullying Detection Approaches for Arabic Texts: A Systematic Literature Review," *Frontiers in Artificial Intelligence*, vol. 8, 2025. [Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC12571721/)
