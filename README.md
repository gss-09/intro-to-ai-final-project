# COSC 4368 – Intro to AI Final Project

**Classifying Aircraft Maintenance Reports by Affected System**
Joshua Nguyen Au · Shriyans Sai · Matthew Rodriguez · Angel Garcia

Given the free-text description in an FAA Service Difficulty Report (SDR), predict which aircraft system it concerns: the first two digits of its JASC/ATA code (e.g. `32` landing gear, `53` fuselage). We compare a classical TF-IDF + Logistic Regression baseline with a fine-tuned DistilBERT transformer.

## Deadlines

| Date | Deliverable | Status |
| --- | --- | --- |
| Sep 28 | One-page proposal | Submitted (`COSC_4368_Final_Project_Proposal.pdf`) |
| **Sun Nov 29, night** | Presentation (10 min + 2 min Q&A) | In progress |
| Dec 11, 11:59 pm | 4–6 page report on the course template + supplementary ZIP | [Report PDF](output/pdf/COSC%204368%20Group%2020%20Final%20Report.pdf) and [supplement ZIP](output/pdf/COSC%204368%20Group%2020%20Supplement.zip) ready |

## Current state (Dec 11)

| Step | Status |
| --- | --- |
| Download data | Done: FAA SDR 2024 and 2025 CSVs in `data/raw/` (133,735 reports) |
| Clean + split (`prepare.py`) | Done |
| Leakage check + masking | Done: see below |
| Baseline (`baseline.py`) | Done: test accuracy 0.905, macro-F1 0.799 |
| DistilBERT (`bert.py`) | Done: test accuracy 0.911, macro-F1 0.804 (2 epochs, ~31 min on Apple MPS) |
| Learning curve (training-set size) | Logistic regression complete at 10%, 30%, and 100%. DistilBERT complete at 10% and 100%, with 30% running on Oracle. |
| DistilBERT third epoch | Queued after the 30% run |
| Four-digit JASC classification | Done for 68 eligible codes, with 89.6% test coverage |
| Top-three predictions and confidence flagging | Done for the logistic regression baseline |
| Error analysis | Completed for the original models: common confusion pairs and disagreement examples |
| Slides | Planned |
| Report | Complete using the results available at the report cutoff |

### Data and splits

- **Input:** the `Discrepancy` text only. JASC code and all other structured fields are never model inputs.
- **Label:** first two digits of `JASCCode`.
- **Cleaning:** drop texts shorter than 20 characters, drop every copy of a text that appears with different labels (1,331 rows), and drop near-duplicates (8,269 rows; same text once digits and punctuation are removed).
- **Classes:** the 25 systems with at least 200 reports in 2024.
- **Split by time:** train/validation = 2024 (90/10, stratified, seed 42); test = all of 2025. This matches real use (train on the past, label new reports) and no 2025 report duplicates a 2024 one.

| Split | Reports |
| --- | ---: |
| Train (2024) | 54,522 |
| Validation (2024) | 6,059 |
| Test (2025) | 61,160 |

Classes are very imbalanced: `53` fuselage is 40% of the data, while the smallest kept classes have about 200 training reports. This is why we report **macro-F1** (every system counts equally) alongside accuracy. Per-class counts are in `data/summary.txt`.

### Finding: label leakage in the text

Mechanics cite manual sections such as `AMM 52-11-21` or `SRM 51-40-02`, whose first two digits are the ATA chapter. **74% of reports contain such a reference, and in 44% the cited chapter equals the label.** A model could score well by reading the answer instead of understanding the description. `prepare.py` replaces these references (and `ATA 32`, `CH 32`) with `REF`. The baseline is also trained on unmasked text as an ablation to measure how much the leak inflates scores.

### Results so far

**Test set (2025, 61,160 reports, 25 systems):**

| Model | Text | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| TF-IDF + Logistic Regression (C=16, balanced) | masked | **0.905** | **0.799** |
| TF-IDF + Logistic Regression (C=16, balanced) | unmasked (leakage ablation) | 0.909 | 0.812 |
| DistilBERT (2 epochs, lr 5e-5, max_len 128) | masked | **0.911** | **0.804** |

Baseline validation sweep (2024 validation split, macro-F1; manual, no tuning library):

| C | none | balanced |
| ---: | ---: | ---: |
| 1 | 0.797 | 0.831 |
| 4 | 0.836 | 0.849 |
| 16 | 0.844 | **0.851** |

What the baseline shows so far:

- **Balanced class weights help** at every C, because they raise recall on rare systems.
- **The leak is real but small for TF-IDF:** unmasked text adds 1.4 macro-F1 points. The description words already carry most of the signal.
- **Year-to-year drift:** macro-F1 drops from 0.851 on 2024 validation to 0.799 on 2025 test.
- **Weakest systems (test F1):** `31` indicating/recording systems 0.23, `51` standard practices/structures 0.42, `30` ice and rain protection 0.61. `51` is a generic structures chapter that overlaps with fuselage `53` and wings `57`. Best: `33` lights 0.98, `35` oxygen 0.96, `53` fuselage 0.95.

What DistilBERT shows so far:

- **Only slightly better than the baseline on test:** +0.6 accuracy points and +0.5 macro-F1 points, after ~31 minutes of GPU training against a few minutes of CPU training for the baseline.
- **Less year-to-year drift:** validation macro-F1 is 0.833 (below the baseline's 0.851), but test macro-F1 is 0.804 (above the baseline's 0.799).
- **Epoch 2 was clearly better than epoch 1** (validation macro-F1 0.790 → 0.833), so a third epoch may still help.
- **Same weak systems:** `31` 0.23, `51` 0.41, `30` 0.61. Both models fail on the same chapters, which points to label overlap rather than model capacity. DistilBERT gains most on `49` APU (+0.04), `56` windows (+0.04) and `78` exhaust (+0.03), and loses most on `73` engine fuel (−0.05) and `75` engine air (−0.03).

Files: `results/baseline_test.json` and `results/bert_frac1_test.json` (per-class scores), `results/*_confusion.png`, `results/baseline_top_words.json`, `results/bert_frac1_log.csv` (per-epoch loss and validation macro-F1).

### Where the models disagree

On the 61,160 held-out reports, the models predicted different chapters for 3,862 reports (6.3%). DistilBERT alone matched the recorded label on 1,883 reports, logistic regression alone matched it on 1,502, and both missed it on 477. The most frequent error for either model was predicting equipment and furnishings (25) for reports labeled doors (52): 859 reports for logistic regression and 1,069 for DistilBERT.

| Held-out report, paraphrased | Recorded chapter | Logistic regression | DistilBERT |
| --- | --- | --- | --- |
| A beam below a passenger-door opening had corrosion. | 53 Fuselage | 52 Doors | 53 Fuselage |
| A lower main beam on the passenger door itself was cracked and replaced. | 52 Doors | 52 Doors | 53 Fuselage |
| The engine fuel-flow indicator stopped working after takeoff. | 31 Indicating and recording | 28 Fuel | 73 Engine fuel |

The first pair illustrates how similar door and beam wording can refer to either the door assembly or the surrounding structure. The last example mentions a fuel system, but the reported fault is with its indicator. These cases were selected to illustrate different types of disagreements. Aggregate counts are in `results/model_disagreements.json`.

### Follow-up experiments

The learning curve uses stratified samples of the 2024 training split and evaluates on the same 61,160 reports from 2025. Entries are test macro-F1.

| Training fraction | Logistic regression | DistilBERT (2 epochs) |
| --- | ---: | ---: |
| 10% | 0.720 | 0.377 |
| 30% | 0.770 | Running |
| 100% | 0.799 | 0.804 |

The four-digit logistic regression experiment retained the 68 codes with at least 100 unambiguously labeled training reports. It covered 54,816 of 61,160 test reports (89.6%) and achieved 79.35% exact-code accuracy and 0.721 macro-F1 on that subset. Collapsing predictions to two digits yielded 92.30% chapter accuracy on the same subset. See `results/baseline_jasc4_summary.json`.

The two-digit baseline achieved 98.74% top-three accuracy. A threshold set to flag 20% of 2024 validation reports flagged 22.44% of the 2025 test reports. Top-one accuracy was 70.66% on flagged reports and 96.22% on reports above or at the threshold. See `results/baseline_review.json`.

## Files

| File | Purpose |
| --- | --- |
| `prepare.py` | Load raw CSVs, label, mask references, dedupe, split → `data/{train,val,test}.csv`, `data/summary.txt` |
| `metrics.py` | Shared scoring: accuracy, macro P/R/F1, per-class scores → `results/<name>.json`, confusion-matrix PNG. `python3 metrics.py` runs a self-check |
| `baseline.py` | TF-IDF (1–2-grams) + Logistic Regression: validation sweep, test score, unmasked ablation, top words per class |
| `bert.py` | DistilBERT fine-tuning on MPS/CUDA; keeps the epoch with best validation macro-F1; `--train-frac` for the learning curve |
| `results/` | Metrics, confusion matrices, predictions, logs |

## How to run

```bash
python3 prepare.py                      # ~1 min
python3 baseline.py                     # ~10 min on CPU
python3 -m venv --system-site-packages .venv && .venv/bin/pip install transformers==4.57.1
.venv/bin/python bert.py                # full run; downloads distilbert-base-uncased on first use
.venv/bin/python bert.py --train-frac 0.1   # learning-curve point
```

## Plan to the presentation (Sun Nov 29)

1. **Thu night (done):** baseline test results; full DistilBERT run.
2. **Fri:** learning curve: both models at 10%, 30%, 100% of the training data. Error analysis: most-confused system pairs, examples where the models disagree.
3. **Sat:** slides: problem, data and class distribution, leakage finding, methods, results table, confusion matrix, learning curve, takeaways.
4. **Sun:** rehearse (10 minutes), final checks.

Everyone works on the models and experiments. Slides are drafted quickly with AI from this README and the results files.

## Future vision

- **Report (by Dec 11):** expand the slides into the 4–6 page template with abstract, background, data, methods, experiments, conclusion, references, and the author-contribution footnote with percentages.
- **Is the transformer worth it?** Compare the accuracy gain with training and inference cost (minutes on CPU vs. GPU fine-tuning).
- **Hierarchical labels:** predict the full four-digit JASC code (sub-system), using the two-digit system as the first stage.
- **More years:** train on several years and test how performance drifts over time.
- **Practical use:** rank the top-3 likely systems so a reviewer can confirm quickly, and flag low-confidence reports for manual review.

## Data sources

- FAA, Download Service Difficulty Reports (SDR) by Year: https://www.faa.gov/av-info/download_SDR
- FAA, Joint Aircraft System/Component Code Table and Definitions: https://www.faa.gov/sites/faa.gov/files/JASC_Code.pdf
