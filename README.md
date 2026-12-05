# Mental Health Assessment

**Can 15 survey questions tell you what 26 would?** Turns out, mostly yes. This repo is the full pipeline behind a machine learning study of mental health among Bangladeshi university students, plus a tiny web app (Bindu) that puts the winning model in your browser.

> Screening aid. Not a diagnosis. Not a therapist. Not a replacement for one.

---

## The vibe in 30 seconds

University is a lot. Stress, anxiety and low mood stack up fast, and the standard way to measure them is three long questionnaires back to back. We took those three scales, merged them into one overall status (**Stable / Challenged / Critical**), and asked a simple question: how few questions can we get away with before the answer falls apart?

What came out:

| Thing | Result |
|---|---|
| Students in the study | 2,022 (after dropping 6 exact duplicate rows) |
| Questions in the full screening | 26 |
| Questions the final model actually needs | 15 |
| Test accuracy (405 students the model never saw) | 92.6% |
| Test macro F1 | 0.894 (95% interval 0.844 to 0.934) |
| Test macro AUC | 0.987 |

Those test numbers come from a single held-out split with only 22 Stable students in it, so we put intervals on everything and never crown a winner off one score. More on that below.

---

## The data

- Public dataset from Syeed et al.: survey responses from students at 15 Bangladeshi universities, collected in March and April 2024.
- Three validated scales, reworded by the dataset authors to be about academic life ("In a semester, how often have you..."):
  - **PSS-10** for stress (10 items, scored 0 to 4)
  - **GAD-7** for anxiety (7 items, scored 0 to 3)
  - **PHQ-9** for depression (9 items, scored 0 to 3)
- Seven demographic columns too (age, gender, university, department, year, CGPA, scholarship). Spoiler: they did not help.

### How the label is made

Each scale total gets bucketed into three levels:

| Scale | Stable | Challenged | Critical |
|---|---|---|---|
| PSS-10 total | 0 to 13 | 14 to 26 | 27 to 40 |
| GAD-7 total | 0 to 4 | 5 to 14 | 15 and up |
| PHQ-9 total | 0 to 4 | 5 to 14 | 15 and up |

The overall status is the **median** of the three ordered levels. If two scales agree, that level wins. If all three disagree, the status is Challenged. No arbitrary tiebreaker, and we run a sensitivity check on the tie rule too.

One thing to be upfront about: because the label is a deterministic function of the 26 items, the models are learning a function of their own inputs. That is why "how much can we drop" is the interesting question here, not "can ML find signal".

---

## Architecture

```
                      mhp_dataset.csv  (raw survey responses)
                               |
                               v
        +-----------------------------------------------+
        | 01  Data preprocessing                        |
        |     clean, dedupe, score scales, build label  |
        |     EDA figures                               |
        +-----------------------+-----------------------+
                                |
                                v
        +-----------------------------------------------+
        | 02  Feature engineering                       |
        |     8 selection methods, 15 items each        |
        |     stratified 80/20 split saved as raw data  |
        +-----------+---------------+-------------------+
                    |               |
        +-----------v---+   +-------v-----------------+
        | 03  Models    |   | 05  NLP fine-tuning     |
        |  ML baselines |   |  answers turned into    |
        |  ANN and CNN  |   |  plain English, then    |
        |               |   |  5 transformers         |
        +-----------+---+   +-------+-----------------+
                    |               |
        +-----------v---------------v-------------------+
        | 04  Hyperparameter optimisation               |
        |     random, grid and Bayesian search          |
        |     re-scored on fresh CV folds               |
        +-----------------------+-----------------------+
                                |
                                v
        +-----------------------------------------------+
        | 06  Explainability     07  Evaluation         |
        |     SHAP, LIME,            ROC, calibration,  |
        |     permutation            statistical tests, |
        |                            ablations          |
        +-----------------------+-----------------------+
                                |
                                v
                  rf_randomized.pkl  -->  Bindu web app
```

### What each notebook does

| # | Notebook | What it does |
|---|---|---|
| 01 | `Data_Preprocessing` | Cleans the raw survey, removes duplicates, computes scale totals, builds the label, produces the EDA figures and reliability checks |
| 02 | `Feature_Engineering` | Runs 8 feature selection methods (RFE, SKB, FSCS, ETC, PC, MI, MIR, VT), each picking 15 of the 26 items. Looks at how stable those picks are across resamples. Saves the raw train/test split |
| 03 | `Model_Training` | Trains 8 classical algorithms (LR, DT, RF, KNN, SVM, GB, XGBoost, LightGBM) plus an ANN and a CNN on every feature set |
| 04 | `Hyperparameter_Optimisation` | Tunes each distinct feature set and algorithm with randomized, grid and Bayesian (Optuna) search, then re-scores everything on fresh CV folds. 192 tuned models in total |
| 05 | `NLP_Fine_Tuning` | Writes each student's answers as natural English and fine-tunes BERT, DistilBERT, ALBERT, BioBERT and ClinicalBERT. An extra ablation shows how much giving the model the scale totals inflates the score |
| 06 | `Explainability_Analysis` | Opens up the final model with SHAP, LIME and permutation importance, including how stable those explanations are |
| 07 | `Evaluation_Experiments` | ROC, calibration, bootstrap intervals, best vs runner-up tests, and three extra experiments (demographics, ablation, multi-output) |

### Rules the whole pipeline plays by

- **No leakage.** SMOTE and scaling happen inside each CV training fold (an imbalanced-learn pipeline: SMOTE, then StandardScaler, then the classifier). Validation folds never see synthetic neighbours of their own students.
- **Test set is touched once.** Not for tuning, not for picking checkpoints, not for picking the model.
- **Model selection is by fresh-fold CV macro F1,** drawn with a seed the search never used. Test score is for reporting, not choosing.
- **Duplicate feature sets are tuned once.** Some selection methods land on identical 15-item sets. Those are the same model, not independent wins, and the results tables say so.
- **Macro F1 is the headline metric,** because Stable is the smallest class and accuracy would happily ignore it.
- **No hard-coded results.** Every number in a notebook is computed from files the earlier notebooks wrote.

---

## The final model

Random Forest (200 trees), tuned with randomized search, on the **RFE-selected 15 items**:

- PSS-10: items 1, 2, 4, 10
- GAD-7: items 1, 3, 4, 5, 6, 7
- PHQ-9: items 2, 3, 4, 6, 7

It ranks first out of 192 tuned models by fresh-fold CV macro F1. Here is the honest bit: the runner-up (Random Forest on the MI feature set, Bayesian search) is statistically indistinguishable from it. McNemar and the Nadeau-Bengio corrected t-test both say we cannot tell them apart, and in repeated CV with a new seed the runner-up was actually ahead in more folds. So read it as "best supported", not "proven champion".

---

## What the experiments say

**Explainability (06).** GAD-7 items 1 (nervous or on edge) and 4 (easily annoyed) carry the most weight in the forest. By scale, anxiety holds about 54% of the total attribution, depression about 31%, stress about 15%. SHAP for a random forest is exact here (additivity check passes to rounding error). SHAP and permutation importance only partly agree on the ranking, and LIME is shaky for individual students, so we treat LIME as illustration and SHAP as the main story.

**Do 15 items really match 26? (06, 07).** Within noise, yes. The 26-item model scores slightly higher in CV but the gap is not statistically significant, and the SHAP rankings of the two models agree closely.

**Does tuning help? (07).** Barely. A default forest on the same 15 items scores almost the same as the tuned one. Tuning is not where the performance comes from.

**Do demographics help? (07).** No. Adding age, gender, university, department, year, CGPA and scholarship does not improve CV macro F1 and lowers the test score slightly. The demographics hold under 4% of the forest's importance. Questionnaire answers are doing all the work.

**Predict the three levels, then derive the status? (07).** Deriving the status from three predicted scale levels beats predicting the status directly in this experiment. We label that exploratory: it runs without SMOTE and has no paired significance test behind it.

**Language models (05).** Fine-tuning transformers on a text version of the answers gets in the same ballpark as the tabular models, with much more compute. Giving them the scale totals in the text inflates scores, which is why the main comparison uses answers only.

**Calibration (07).** Probabilities are decent but not perfect (expected calibration error 0.069 on the test set), so the app shows them as model probabilities, not guarantees.

---

## Bindu, the web app

Bindu is a stateless screening page: answer 15 questions one at a time, get a predicted group, the probability for each group, a plain-language interpretation and support information. No login, no database, nothing stored. Answers are processed in memory and gone.

```
Browser (index.html)
   |   POST /api/predict   { "responses": { "PSS1": 2, ... } }
   v
Vercel Python function (api/bindu.py)
   |   1. validate: all 15 items present, integers, in range  (400 otherwise)
   |   2. scale with the mean and scale stored in the trained pipeline
   |   3. walk 200 trees, read as flat numpy arrays straight from rf_randomized.pkl
   |   4. average the leaf class probabilities
   v
JSON: predicted group, probabilities, held-out scores
```

Design choices worth knowing:

- **The pickle is the model.** `rf_randomized.pkl` ships unchanged. At start-up the function opens it with a restricted unpickler that never imports scikit-learn (those classes are swapped for empty stand-ins that just hold their saved state) and lifts out the scaler's mean and scale and every tree's node table. No separate export file, no extra build step.
- **Numpy and joblib only.** No scikit-learn, SciPy or imbalanced-learn on the server, so the function stays small and cold starts stay quick.
- **Provably the same model.** Thresholds stay in scaled space and the scaled input is cast to float32 before every split, exactly like scikit-learn. A test compares the app's model against the original pipeline on every real student plus 20,000 random answer patterns: same predicted class every time, probabilities identical.
- **Held-out numbers are checked, not trusted.** The accuracy and Stable-group caveat shown on the result screen come from Notebook 07, and the same test fails if they ever stop matching the pipeline.
- **Strict validation.** Missing, non-integer or out-of-range answers get a 400. Nothing silently becomes a zero.
- **Safety first.** Support information appears on every result, with extra emphasis on Critical. Bindu does not ask PHQ-9 item 9 (thoughts of self-harm), so the result screen says so and tells users to reach out for help regardless of what the model says.

The questions use the dataset paper's own item wording.

---

## Repo layout

```
.
├── notebooks/        the seven notebooks, run in order
├── data/
│   ├── raw/          original survey file
│   ├── processed/    cleaned tabular dataset
│   └── splits/       raw (pre-SMOTE) train/test split and selected features
├── features/         per-method feature sets
├── models/           trained models from every stage
├── figures/          every plot, grouped by notebook
├── summary/          result tables (CSV) from every stage
├── results/          predictions, explanation outputs, LIME reports
├── app/              Bindu (Vercel app, model pickle, tests)
└── requirements.txt
```

---

## Honest limitations

- The label is computed from the 26 items, so high accuracy is partly built in. The interesting finding is how little accuracy is lost when 11 items are dropped, not that the models score high.
- Feature selection runs once on all training students, so CV scores carry a bit of selection optimism. The held-out test set is the unbiased number.
- Only 22 Stable students are in the test set. Stable-class numbers have wide intervals and the app says so.
- Picking the best of 192 tuned models invites a winner's curse. That is why the top two are reported as a tie.
- This is secondary analysis of a public, anonymised dataset. It tells you about screening scores, not clinical diagnoses.

---

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, LightGBM, Optuna, PyTorch, Hugging Face Transformers, SHAP, LIME, matplotlib and seaborn. The app is plain HTML and JavaScript with a Python serverless function on Vercel.