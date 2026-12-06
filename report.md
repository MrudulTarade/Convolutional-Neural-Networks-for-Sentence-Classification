#  Sentiment Predictor using Convolutional Neural Networks for Movie and Customer reviews

**Deep Learning · M.Sc. Applied Data Science and AI · SRH University Munich · Winter semester 2026/27**
**Author(s):** Ashok Rai & Mrudul Tarade · **Repository:** (https://github.com/MrudulTarade/Convolutional-Neural-Networks-for-Sentence-Classification) · **Date:** 22-10-2026

---

## Abstract

We reproduce Kim's (2014) CNN sentence classification experiments on Movie Review (MR) and Customer Review (CR) datasets. On MR, NBSVM achieved 78.4 ± 1.1% accuracy and CNN-non-static achieved 75.7 ± 1.0%, compared with 79.4% and 81.5% in the paper. Combining CNN and NBSVM produced 79.7 ± 0.5% accuracy across three runs; the tuned ensemble reached 79.9 ± 0.5%, without a statistically significant tuning gain. On CR, transfer learning from MR improved CNN-rand accuracy from 79.1 ± 1.9% to 80.5 ± 1.7%.

## 1 · The paper and the task (research understanding, part of 15 %)

- **Paper:** Yoon Kim, Convolutional Neural Networks for Sentence Classification, EMNLP, 2014, doi.org/10.3115/v1/D14-1181
- **Task:** Classify single-sentence movie reviews as positive or negative. Customer reviews of various products (cameras, MP3s etc.) goes in and prediction of positive/negative reviews comes out.
- **Their method in your own words:** Represent words with trainable embeddings, apply convolution filters of widths 3, 4 and 5, then max-pool the strongest features.
- **Their main result:**

| Model | Movie Review (MR) | Customer Review (CR) |
|---|---|---|
| CNN-rand (random word vectors) | 76.1 % | 79.8 % |
| CNN-static (word2vec, frozen) | 81.0 % | 84.7 % |
| CNN-non-static (word2vec, fine-tuned) | 81.5 % | 84.3 % |
| NBSVM (Wang and Manning 2012), not a network | 79.4 % | 81.8 % |

## 2 · The data

| Dataset | Movie Review (MR) | Customer Review (CR) |
|---|---|---|
| Source and version | Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP), 1.0.0 , 15-10-2026 | Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP), 1.0.0 , 15-10-2026 |
| Licence | Apache 2.0 | Unknown (From Research Paper: https://www.cs.uic.edu/~liub/FBS/opinion-mining-final-WSDM.pdf) |
| Size | 10,662 samples, avg_len = 114 char/s | 3,770 samples, avg_len = 19 - 20 words |
| Classes or targets | [1 0], [5331 5331] (balanced) | [1 0], [2405 1365] (unbalanced) |
| Splits | Stratified 10-fold CV; original Parquet splits combined. | Stratified 10-fold CV (seed 42), as in the paper (CR has no official split); HF train/test merged; 10 % of each training part = dev set for early stopping. Same folds for all models. |
| Preprocessing | Pre-cleaned text; fold-specific tokenization, padding and Word2Vec lookup for CNNs. | Kim's `clean_str` tokenizer (lowercase, split clitics/punctuation); vocab from training folds only (unseen → `UNK`); zero-padding; no stop-word removal (keeps "not"/"no"). |
| Leakage checks | No duplicates reported; balanced classes (50% majority floor); fold-specific vocabulary. | 5 exact duplicates removed (3,770 → 3,765; 2,400 pos / 1,365 neg), 0 conflicting labels; all vectorisers/vocab fitted inside training folds; imbalanced → majority floor 63.75 %, macro-F1 also reported. |
| Shared with Biomedical Image Analysis? | NO | NO |

EXAMPLE · NEGATIVE · Movie Review
“The film was dull and the story was disappointing.”

EXAMPLE · POSITIVE · Movie Review
“A wonderful film with excellent performances.”

EXAMPLE · NEGATIVE · Customer Review
“there is no way the battery supplied lasts 14 hours !”

EXAMPLE · POSITIVE · Customer Review
“the appearance is okay ed ( at least not ugly )”

## 3 · Reproducing the baseline (part of 15 %, and 25 % implementation)

**Reproduction settings:**

| | The paper says | Where (page, table, code) | What we use (MR) | What we use (CR) |
|---|---|---|---|---|
| Data: version, split | 1.0.0, 10 fold CV | page 1748 | 1.0.0, 10 fold CV | SetFit/CR (Hu & Liu 2004), 3,765 sentences; stratified 10-fold CV + 10 % dev |
| Model: layers, sizes, pretrained? |One convolutional layer; filter widths 3, 4, 5; 100 feature maps per width; 300-dimensional pretrained word2vec embeddings; max-over-time pooling; fully connected softmax output; ReLU activation. | page 1748/49 | CNN-rand, CNN-static, CNN-non-static; NBSVM and TF-IDF + LogReg baselines. CNN–NBSVM ensemble. | Kim's CNN: filter widths 3, 4, 5 (100 each), ReLU, max-pooling, dropout 0.5, softmax. Three embedding versions: random (CNN-rand), word2vec frozen (CNN-static), word2vec fine-tuned (CNN-non-static). Baselines: TF-IDF + LogReg, NBSVM |
| Training: optimiser, learning rate, schedule |Adadelta; explicit learning rate and external schedule not reported; early stopping on development data.| Not Specified | Adadelta (lr 1.0); fixed epochs; ensemble uses CNN-non-static and NBSVM with calibration.| Adadelta (lr 1.0, ρ 0.95, ε 1e-6, from Kim's code); no schedule; max-norm 3; early stopping = best dev epoch |
| Training: epochs, batch size | 25 (from Kim's code), 50 | Kim's code | 25 baseline epochs, batch size 50 | 25 (from Kim's code), 50 |
| Augmentation and preprocessing |Tokenization, Padding, Embedding | page 1748/49 | Tokenization, padding, random or Word2Vec embeddings; no augmentation reported. | No augmentation; `clean_str` tokenization, padding (+4 each side), random embeddings |
| Metric, and how it was averaged | Accuracy (%); 10-fold cross-validation for datasets without standard train/test splits. Exact fold aggregation and macro/micro averaging are not specified.| | Mean held-out fold accuracy ± SD; ensemble threshold selected using calibration macro-F1. | Accuracy (%) mean ± SD over 10 test folds (+ macro-F1); 1 seed per fold |

- **Setup:**
  - **CR:** Python 3.11, PyTorch 2.15, scikit-learn 1.9.1, Hugging Face datasets 5.1.0, gensim 4.4.0. Apple MPS; the word2vec runs on a Colab T4 GPU.
- **What the paper did not say, and what we chose instead:**
  - **CR:** Number of epochs (we use 25), Adadelta settings (from Kim's code), dev-set size (10 %), fold seed (42), how folds are averaged (mean ± sample SD), which sentences build the vocabulary (training part only), number of seeds (we use 3).

**(MR · Mrudul)**

### Experimental Setup and Implementation Details

The CNN baselines use TensorFlow/Keras with 300-dimensional embeddings, parallel convolution widths 3, 4 and 5, 100 filters per width, ReLU, masked max pooling, dropout 0.5 and a max-norm constraint of 3. The output uses sigmoid activation and binary cross-entropy. CNN-rand learns random embeddings; CNN-static freezes Word2Vec embeddings; CNN-non-static fine-tunes them.

The documented baseline CV implementation uses 25 fixed epochs, batch size 50 and Adadelta (learning rate 1.0, rho 0.95, epsilon 1e-6). Tokenizers are fitted on training folds only, with a vocabulary limit of 30,000 and sequence length derived from training data. The ensemble separately reserves 15% of each outer training fold for calibration and threshold selection. Hyperparameter screening uses seed 42; only the base and selected ensemble configurations are repeated across three seeds.

| | Paper | Ours (mean ± spread, n seeds) |
|---|---|---|
| CR ·TF-IDF + LogReg	| not in the paper |	78.5 ± 1.8 % (10 folds, 1 seed each) |
| CR ·NBSVM |	81.8 % |	80.2 ± 2.0 % (10 folds, 1 seed each)	|
| CR ·CNN-rand |	79.8 % |	79.1 ± 1.9 %	(10 folds, 1 seed each) |
| CR ·CNN-static (word2vec, frozen) |	84.7 % |	82.8 ± 1.5 % (10 folds, 1 seed each)|
| CR ·CNN-non-static (word2vec, fine-tuned) |	84.3 % |	83.2 ± 1.5 % (10 folds, 1 seed each)|
| MR · CNN-rand accuracy | 76.1 % | 74.8 ± 1.2% (10 folds) |
| MR · CNN-static accuracy | 81 % | 74 ± 1.6 % (10 folds) |
| MR · CNN-NonStatic accuracy | 81.5 % | 75.7 ± 1.0 % (10 folds) |
| MR · NBSVM accuracy | 79.4 % | 78.4 ± 1.1 % (10 folds) |

**(CR):** CNN-rand (−0.7 pp), NBSVM (−1.6) and CNN-non-static (−1.1) are within one SD of the paper; CNN-static (−1.9, SD 1.5) is just outside. Likely causes: our vocabulary comes from the training folds only, we have 10 fewer sentences, our random folds differ, our NBSVM is simplified, and the hardware differs. word2vec clearly helps: +3.6 pp (static) and +4.1 pp (non-static) over CNN-rand, better on 9 and 10 of the 10 folds (p ≤ 0.004, results/cr_word2vec_paired.csv). The mid-course slides showed CNN-rand at 79.3 %: that was an earlier single-seed run, and Apple MPS is not fully deterministic.

**(MR):** CNN-rand was 1.3 percentage points below Kim's result, CNN-static 7.0 points below and CNN-non-static 5.8 points below. Fine-tuning improved accuracy by 1.7 points over frozen embeddings, but NBSVM remained the strongest individual model. Differences in Word2Vec coverage, tokenization, masked pooling and fixed-epoch training may explain the gap; their individual effects were not measured.

## 4 · Your improvement (20 %)

**(CR · Ashok)**
 
- **Idea:** pretrain the Kim CNN on MR (10,662 movie-review sentences), then fine-tune all layers on each CR training fold. The fine-tuning vocabulary is MR ∪ CR-train; CR words not in the MR vocabulary keep the random U[−0.25, 0.25] initialisation.
- **Why it should help:** CR is small (3,765 sentences), so randomly initialised embeddings have little data to learn from. A zero-shot check shows the MR-trained model sits at the majority floor on CR (63.9 % vs 63.8 %) — domain shift (8.5 % of CR tokens have no MR vocab entry) and prior shift (MR is 50/50, CR is 64/36) stop direct transfer — but the learned polarity filters should still transfer after fine-tuning.
- **Expected effect:** higher accuracy and macro-F1 than CNN-rand on the same folds.
- **Second change (from feedback):** class balancing on the training folds only — a class-weighted cross-entropy loss (weights n/(2·n_c)) and, separately, random oversampling of the minority (negative) class. Expected: macro-F1 and negative recall up, accuracy roughly flat.

**(MR · Movie Review)**

- **Idea:** Combine CNN-non-static and NBSVM using equal-weight soft voting. Calibrate both models on a separate calibration subset and select the classification threshold using macro-F1.
- **Why it should help:** NBSVM achieved 78.46% accuracy, outperforming TF-IDF + Logistic Regression (76.36%) and all three CNN variants. The CNN learns local phrase patterns, while NBSVM uses sentiment-weighted word features. Combining them may correct errors made by either model alone.
- **Expected effect:** Improve accuracy over NBSVM and examine prediction confidence. Complementary errors and improved macro-F1 remain hypotheses to test.

## 5 · Experiments (part of 20 % and 15 %)

**(MR · Mrudul)**

- **Design:** Change one CNN parameter at a time using the same 10 folds (seed 42). Combine the best values and compare the base and selected configurations using seeds 21, 42 and 100. The first table reports the best observed setting or seed; the second reports variation across the three seed-level means.

| Setting | Best mean accuracy | Fold SD | Seeds tested | Values tried | Best value / seed |
|---|---|---|---|---|---|
| CNN + NBSVM | 79.9% | 1.2% | 21, 42, 100 | - | **21** |
| dropout | 79.2% | 1.2% | 42 | 0.3, 0.5, 0.7 | **0.3** | 
| filter_size | 79.36% | 1% | 42 | [2,3,4], [3,4,5], [3,4,5,6] | **[3,4,5,6]** |
| num_filters | 79.5% | 0.6% | 42 | 50, 100, 150 | **50** |
| epochs | 79.4% | 1.1% | 42 | 15, 25, 35 | **15** |
| CNN + NBSVM (with best of above)| 80.3% | 1.1% | 21, 42, 100 | - | **21** |

| Model | test accuracy (%), 3 runs |
|---|---|
| CNN + NBSVM (base configuration) | 79.7 ± 0.5 |
| CNN + NBSVM (best configuration) | 79.9 ± 0.5 |

The selected configuration improved mean accuracy by 0.2 percentage points (paired difference: 0.2 ± 0.2 pp). Neither the paired t-test (p = 0.2801) nor Wilcoxon test (p = 0.5000) showed a significant tuning gain. The 80.3% result is the best individual seed, not the three-seed mean. Each seed changes both fold assignments and model randomness; the screening results use only seed 42.

**(CR · Ashok)**
 
**Design:** we change one thing at a time and keep everything else fixed: the same 10 folds, the same dev split, 25 epochs, 3 seeds per setting. Numbers are mean ± sample SD over the 10 folds (`results/cr_ablation_summary.csv`).
 
| Setting | Accuracy % | Macro-F1 % | Negative recall % |
|---|---|---|---|
| CNN-rand (reference, see section 3) | 79.1 ± 1.9 | 76.8 ± 2.2 | 65.9 ± 5.0 |
| + class-weighted loss | 79.1 ± 2.0 | 76.9 ± 2.5 | 67.1 ± 6.2 |
| + oversampling of negatives (training part only) | 79.3 ± 2.3 | 77.2 ± 2.3 | 67.8 ± 3.3 |
| **MR → CR fine-tune (our improvement)** | **80.5 ± 1.7** | **78.7 ± 1.9** | **70.8 ± 2.9** |
 
**Is it significant?** Paired test over the 10 folds (paired t-test and Wilcoxon, `results/cr_paired_tests.csv`):
- **MR → CR fine-tune vs CNN-rand:** +1.4 pp accuracy (better on 9 of 10 folds, p = 0.005 / 0.004) and +1.9 pp macro-F1 (10 of 10, p = 0.0006 / 0.002). **Significant.**
- **Class weights** (0.0 pp, p = 0.84) and **oversampling** (+0.2 pp, p = 0.58): no significant change. Adding oversampling to the fine-tuned model gives 80.7 ± 1.4 % (+0.2 pp, p = 0.50): also not significant.
- **For the linear baselines, class weights do help:** NBSVM +1.1 pp accuracy (p = 0.001), LogReg +4.5 pp macro-F1.
 
**Test folds:** each fold is the test set exactly once; nothing was tuned on a test fold.
 
**In context:** the word2vec CNN (83.2 %, section 3) is still the most accurate model. Our improvement is the best result without external word vectors.

## 6 · Evaluation and error analysis (15 %)

**(MR · Mrudul)**

1. **Summary:** The selected ensemble achieved 79.9 ± 0.5% accuracy across three seeds, compared with 79.7 ± 0.5% for the base ensemble and approximately 78.4% for NBSVM alone. The comparison with NBSVM is descriptive, not a paired significance test.

2. **Evaluation analysis:** Confidence analysis covered 10,662 reviews.

   | Prediction category | Count | Share |
   |---|---:|---:|
   | Confident and correct | 7,393 | 69.34% |
   | Confident and incorrect | 1,272 | 11.93% |
   | Uncertain | 970 | 9.10% |
   | Intermediate confidence | 1,027 | 9.63% |

   Of the 8,665 predictions with confidence of at least 0.60, 85.32% were correct. The uncertainty band was defined by positive-class probabilities between 0.45 and 0.55.

3. **Error analysis and limitations:** 14.68% of predictions in the confident group were incorrect. A class-wise error breakdown, model disagreement analysis and calibration metrics (Brier score or ECE) are not reported, so the causes of these errors and reliability of the probabilities remain unverified. Macro-F1 results are not available in the report. The three-seed comparison provides limited evidence, and tuning on CV results can introduce selection bias.

**(CR · Ashok)**
- **Metrics:** accuracy, macro-F1 and negative recall. CR is 64 % positive, so accuracy alone rewards always saying "positive" (63.8 %).
- **Best CNN without word2vec** (MR → CR fine-tune + oversampling, seed 0, all 3,765 sentences): negative precision 0.75, recall 0.70; positive precision 0.84, recall 0.86; accuracy 0.80. Confusion matrix: `figures/cr_confusion_best_cnn.png`.
- **Where it fails:** its most confident mistakes are negative sentences predicted positive with p ≈ 1.0. They are mixed sentences ("although the sd500 takes great quality photos, the sensitivity of the lcd compromises the quality overall") or sentences whose label depends on context ("i replaced it with a router raiser and it works much better"). Some are hard even for a human.
- **Limitations:** one dataset only; the 10 folds share training data, so the p-values are a little optimistic (Nadeau & Bengio 2003); the word2vec runs used a different computer (Colab T4 GPU) than the rest (Apple MPS), with the same folds, seeds and code.

## 7 · Conclusion

**(MR · Mrudul):** NBSVM was the strongest individual baseline at approximately 78.4%. The CNN–NBSVM ensemble reached 79.7 ± 0.5%, increasing to 79.9 ± 0.5% after hyperparameter tuning. The observed improvement over NBSVM is descriptive; the 0.2 percentage-point tuning gain was not statistically significant. Confidence analysis identified 1,272 incorrect predictions with confidence of at least 0.60. Next, we would examine model disagreement, class-wise errors and probability calibration.

**(CR · Ashok):** We reproduced Kim's CR results within about one SD: CNN-rand 79.1 % (paper 79.8 %), NBSVM 80.2 % (81.8 %), CNN-non-static 83.2 % (84.3 %). Our improvement, pretraining on movie reviews and then fine-tuning on CR, beats CNN-rand by +1.4 pp accuracy and +1.9 pp macro-F1, significant over the 10 folds. Class balancing did not help the CNN. Next steps: combine both ideas (start from word2vec, then pretrain on MR), and try freezing the convolution filters during fine-tuning.

## 8 · Use of AI tools (5 %)

**(MR · Mrudul): ChatGPT (OpenAI)**
- Used to understand NBSVM, CNN architectures, Word2Vec, cross-validation and probability calibration.
- Assisted with debugging the Pandas/SciPy indexing error and developing the experiment runners, fold-level result saving and resumption logic.
- Assisted with experimental planning and report writing.

**Verification:** Code suggestions were tested through execution, and reported results were checked against experiment outputs. Architecture details were compared with Kim (2014).

## 9 · Reproducibility (part of 25 %)

#### 1. Requirements

Make sure Python is installed on your system. Install the required dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```
You will also require ` GoogleNews-vectors-Negative300.bin `(3.64GB) for CNN models that use pre-trained word vectors. 
Download-link: https://www.kaggle.com/datasets/leadbest/googlenewsvectorsnegative300

#### 2. Clone the Repository

Clone the repository using Git:

```bash
git clone https://github.com/MrudulTarade/Convolutional-Neural-Networks-for-Sentence-Classification.git
```

Navigate into the project directory:

```bash
cd Convolutional-Neural-Networks-for-Sentence-Classification
```

#### 3. Repository Structure

The repository is organized as follows:

```text
├── data/
│   └── Movie and Customer Review datasets
│
├── notebooks/
│   ├── movie_review.ipynb
|   ├── cnn_nbsvm_hyperparameter_runner.py
|   ├── cnn_nbsvm_seed_experiment_runner.py
|   ├── cnn_nbsvm_predictions_runner.py
│   └── customer_review.ipynb
|   
│
├── results/
│   └── Model evaluation results
│
├── figures/
│   └── Generated plots and visualizations
│
├── requirements.txt
└── README.md
```

**Directory overview:**

- **data/** – Contains the datasets used for movie review and customer review sentiment classification.
- **notebooks/** – Contains the Jupyter notebooks with the respective experiments:
  - `movie_review.ipynb` – Movie review sentiment classification.
  - `customer_review.ipynb` – Customer review sentiment classification.
  - `cnn_nbsvm_hyperparameter_runner.py` – Screen CNN hyperparameters.
  - `cnn_nbsvm_seed_experiment_runner.py` – Compare configurations across seeds.
  - `cnn_nbsvm_predictions_runner.py` – Generate predictions for confidence analysis.
- **results/** – Contains the evaluation results and model performance comparisons.
- **figures/** – Contains plots and visualizations generated during the experiments.

#### 4. Running the Experiments

Open the notebook for the selected dataset and execute its cells in order. For MR, run the three experiment scripts separately as needed.

**MR CNN implementation:** use Google Colab with a GPU runtime and make the Google News Word2Vec binary available to the notebook.

**(CR · Ashok)**
- **Install:** `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt` (pinned versions).
- **Quick check (about 1 min, no training):** `python scripts/cr_tables.py` prints the results tables from `results/`.
- **Full run:** open `notebook/customer_review.ipynb` and run all cells. About 45–60 min on Apple MPS; the word2vec part also downloads 1.7 GB, and we ran it on a Colab T4 GPU. A full run rewrites `results/`; expect the same numbers within the ± spread. The data downloads automatically from Hugging Face (no token needed).
- **Seeds and hardware:** folds `StratifiedKFold(10, shuffle=True, random_state=42)`; dev split `random_state=fold`; model seeds 0, 1, 2. Apple MPS (word2vec: Colab T4 GPU). Checkpoints (`*.pt`) are not in Git; the notebook recreates them.
- **Where the results come from** (notebook parts = the numbered headings in `notebook/customer_review.ipynb`):
 
| Notebook part | Result files (in `results/` unless noted) |
|---|---|
| 1–12: data, LogReg, NBSVM, CNN-rand, MR zero-shot | `cr_baseline_cv.csv`, `cr_cnn_rand_cv.csv`, `cr_transfer_mr.csv`, `figures/cr_class_balance.png`, `figures/cr_confusion_logreg.png` |
| 13–15: ablation, paired tests, error analysis | `cr_ablation_cv.csv`, `cr_ablation_summary.csv`, `cr_paired_tests.csv`, `cr_oof_seed0.csv`, `cr_error_analysis.txt`, `figures/cr_confusion_best_cnn.png` |
| 16–17: word2vec CNNs | `cr_word2vec_cv.csv`, `cr_word2vec_summary.csv`, `cr_word2vec_paired.csv` |

**(MR · Mrudul)**
- **Environment:** TensorFlow/Keras, scikit-learn, Gensim and Google Colab GPU. Exact library versions and GPU used for every run were not recorded in this report.
- **Data:** concatenate `train.parquet`, `validation.parquet` and `test.parquet` for stratified 10-fold CV. The original test split is therefore no longer an independent test set.
- **Embeddings:** load the 300-dimensional Google News Word2Vec binary.
- **Seeds:** 42 for hyperparameter screening; 21, 42 and 100 for the base and selected ensemble configurations.
- **Execution:** run `movie_review.ipynb` for baselines, followed by the hyperparameter, seed and prediction runners. Set dataset and embedding paths before running. The runners save completed folds and support resuming interrupted experiments.

For each ensemble fold, split the outer training data into 85% fitting and 15% calibration data, train both models, calibrate their probabilities, average them equally and select the decision threshold using calibration macro-F1. Evaluate on the held-out fold. Use the final notebook cell to group saved predictions by confidence.

## References
 
- Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification. EMNLP, doi.org/10.3115/v1/D14-1181.
- Hu, M. & Liu, B. (2004). Mining and Summarizing Customer Reviews. KDD (CR dataset).
- Pang, B. & Lee, L. (2005). Seeing Stars: Exploiting Class Relationships for Sentiment Categorization with Respect to Rating Scales. ACL (MR dataset).
- Wang, S. & Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. ACL (NBSVM).
- Zeiler, M. D. (2012). ADADELTA: An Adaptive Learning Rate Method. arXiv:1212.5701.
- Srivastava, N. et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR 15.
- Nadeau, C. & Bengio, Y. (2003). Inference for the Generalization Error. Machine Learning 52.
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G. & Dean, J. (2013). Distributed representations of words and phrases and their compositionality. NeurIPS.
- Code: yoonkim/CNN_sentence (github.com/yoonkim/CNN_sentence).
- Data: Hugging Face `SetFit/CR`; `cornell-movie-review-data/rotten_tomatoes`.
- Libraries: PyTorch; scikit-learn (Pedregosa et al., JMLR 12). 
