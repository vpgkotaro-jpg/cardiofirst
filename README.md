# CardioFirst

A research prototype that scores the probability of significant coronary artery narrowing, using public data from patients who underwent coronary angiography.

**Scope.** The dataset describes 303 patients undergoing angiography at the Cleveland Clinic (Detrano et al. 1989, abstract: https://pubmed.ncbi.nlm.nih.gov/2756873/). The model learns from and is evaluated on angiography patients only. It has **not** been tested on patients who are waiting for angiography, and it has not been validated at any other centre. It is not for clinical use, and it is not yet usable for triage.

## AI tools disclosure

Claude (Anthropic, Claude Code) was used to write parts of the code, the evaluation script and this documentation.

## Question and motivation

The WHO reports that cardiovascular diseases are the leading cause of death globally: an estimated 19.8 million deaths in 2022, about 32% of all deaths, and it notes that early detection matters (https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds), checked 2026-11-22).

The question studied here: among angiography patients, how well does a model built from routine clinical measurements rank patients by their probability of significant narrowing? A ranking like this would only be relevant to triage if it held for patients waiting for angiography. That has not been tested. Whether referral queues are a real bottleneck is not measured here.

## Data

- UCI Machine Learning Repository, Heart Disease, Cleveland file (`processed.cleveland.data`): 303 patients, 13 features.
- Licence: CC BY 4.0. Citation (as given on the UCI page): Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- Donation: 1988 (the UCI page and the names file give different days in 1988, so only the year is used here). The collection period is not stated in the UCI files or in the 1989 paper's abstract.
- Sex: 206 of 303 (68%) are male.
- Target: `num > 0` (UCI field for angiographic disease status: 0 = less than 50% narrowing; 1 to 4 = more than 50% narrowing). 139 of 303 are positive.
- Missing values: 6 cells (`?`), imputed with the training-set median.
- Files included: `data/processed.cleveland.data`, `data/UCI_heart-disease.names.txt`.

## Method

1. **Split.** Stratified 75/25 train/test split, seed 42: 227 training and 76 test patients (35 positive). The test set is used only for reporting.
2. **Model selection inside the training split.** Two models are compared: logistic regression (LR, standardised, C = 1.0, the scikit-learn default) and random forest (RF, 300 trees). C = 1.0 and 300 trees were written into the code before the first run and were never changed afterwards. No hyperparameter search was run, and the test set was not used to choose either value. Each is scored by 5-fold stratified cross-validation on the training split only. The rule is written in the code: the higher inner-CV AUROC is selected (ties go to LR). Inner-CV AUROC: LR 0.882, RF 0.888, so **RF is the selected model**. The difference is small, and in the 20 repeated splits RF was selected 7 times.
3. **Threshold.** The threshold is picked on the training split's out-of-fold probabilities, minimising an assumed expected cost (missed patient = 5, false alarm = 1). The 5:1 ratio is a working assumption. It has not been reviewed by a clinician. Results at 1:1, 2:1 and 10:1 are shown below.
4. **Final models.** The threshold is applied to the model trained on the full training split (227 patients). Test predictions are made once.
5. **Calibration and decision curves.** Calibration on the test set (5 quantile bins, Brier score, recalibration slope and intercept) and decision curve analysis (net benefit against "flag all" and "flag none") on the test set.
6. **Stability.** Steps 1 to 4 repeated over 20 random splits (seeds 0 to 19).
7. **Browser demo.** The demo runs the **logistic regression** (LR), not the selected RF. Exporting a 300-tree forest to a static page was not attempted, and LR is the more transparent model. Its coefficients are exported with the same threshold rule, and `check_demo_parity.js` confirms the browser code matches scikit-learn on all 303 rows. LR's test results are reported next to RF's throughout.

Other comparisons: a logistic regression on age and sex only (weak baseline), and the trivial "flag everyone" and "flag no one" rules.

## Results (test set, seed 42, n = 76, 35 positive)

All numbers come from `results/metrics.json`, produced by `train_eval.py`.

| Model | AUROC (bootstrap 95% CI) | Brier | Threshold | Sensitivity (Wilson 95% CI) | Specificity (Wilson 95% CI) | Flagged |
|---|---|---|---|---|---|---|
| **Random forest (selected)** | 0.936 (0.876 to 0.981) | 0.107 | 0.20 | 100% (35/35; 90 to 100%) | 49% (20/41; 34 to 64%) | 74% (56/76) |
| Logistic regression (demo) | 0.931 (0.862 to 0.978) | 0.103 | 0.10 | 100% (35/35; 90 to 100%) | 39% (16/41; 26 to 54%) | 79% (60/76) |
| Age and sex only (LR) | 0.660 | 0.234 | 0.20 | 97% (34/35) | 22% (9/41) | 87% |
| Flag everyone | 0.500 | 0.539 | - | 100% | 0% | 100% |
| Flag no one | 0.500 | 0.461 | - | 0% | 100% | 0% |

Calibration on the test set (recalibration of logit(p)):
- Random forest: slope 1.72, intercept -0.31. The RF probabilities are compressed toward the middle, so the absolute probabilities should not be read as risks.
- Logistic regression: slope 1.10, intercept -0.35. Closer to ideal.
- Plot: `results/calibration_seed42.png`.

Decision curve analysis (test set; net benefit at a threshold probability):

| Threshold probability | LR | RF | Flag all | Flag none |
|---|---|---|---|---|
| 0.05 | 0.438 | 0.438 | 0.432 | 0 |
| 0.10 | 0.424 | 0.418 | 0.401 | 0 |
| 0.20 | 0.405 | 0.391 | 0.326 | 0 |
| 0.30 | 0.348 | 0.357 | 0.229 | 0 |
| 0.50 | 0.329 | 0.329 | -0.079 | 0 |

Reading: below about 0.10 the models add little over flagging everyone (test prevalence is 46%). Between about 0.2 and 0.5 the gain over flagging everyone is clear. The margins are small and come from 76 patients. Plot: `results/decision_curve_seed42.png`; values: `results/decision_curve_seed42.csv`.

Cost-ratio check (LR, the demo model; threshold re-picked on the training split for each ratio, then evaluated once on the test set):

| FN:FP ratio | Threshold | Sensitivity | Specificity | Flagged |
|---|---|---|---|---|
| 1:1 | 0.51 | 86% | 88% | 46% |
| 2:1 | 0.39 | 89% | 83% | 50% |
| 5:1 (working assumption) | 0.10 | 100% | 39% | 79% |
| 10:1 | 0.07 | 100% | 32% | 83% |

Stability over 20 random splits (seeds 0 to 19), mean (range):

| Model | AUROC | Sensitivity | Specificity |
|---|---|---|---|
| Random forest | 0.889 (0.822 to 0.953) | 0.934 (0.771 to 1.000) | 0.502 (0.366 to 0.634) |
| Logistic regression | 0.893 (0.844 to 0.960) | 0.929 (0.829 to 1.000) | 0.498 (0.341 to 0.732) |
| Age and sex only | 0.706 (0.646 to 0.762) | 0.987 (0.943 to 1.000) | 0.179 (0.024 to 0.293) |

## Reading the results

- The ranking is useful on this data (AUROC about 0.93), and the test set had no false negatives at the chosen thresholds. The 95% interval for sensitivity still reaches down to about 90%.
- At the working 5:1 assumption, most patients are flagged: 74% for RF and 79% for LR (both on the 76 test patients). That is too broad to serve as a shortlist. Whether any setting is acceptable is a clinical decision.
- RF and LR are nearly tied in discrimination. Their calibration differs, and that matters if the probabilities are ever shown to people.

## Limits and possible harms

- **Population.** All patients underwent angiography. The model is not validated for patients waiting for angiography, or for anyone who was not referred.
- **Data.** One centre, one public dataset, 303 patients, with an unstated collection period (donated to UCI in 1988). No external validation.
- **Sample size.** 76 test patients. Confidence intervals are wide.
- **Inputs.** Some inputs are coded categories (chest pain type, rest ECG, ST slope, thalassaemia test) and are used as numbers. This is a simplification.
- **Cost ratio.** The 5:1 ratio is an assumption. The threshold depends on it.
- **Harms.** A false negative could delay review of a patient with significant disease. A false positive could cost a patient extra tests and take clinician time. Errors could fall unevenly on women (32% of the data), younger patients or other groups. None of this was measured.
- **Clinical review.** No clinician has reviewed the task definition, the cost ratio or the outputs.

## Not done yet

- External validation on another dataset or centre.
- Clinician review of the task and the cost ratio.
- Subgroup performance (sex, age bands).
- Comparison with a gradient-boosting model, and a check of the stated clinical units (number of referrals avoided or delayed) against real queue data.

## Requirements

Tested on macOS with Python 3.15.2 and the versions in `requirements.txt` (numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2). Node.js (v24 tested) is needed only for the optional parity check.

## How to reproduce

```bash
git clone https://github.com/vpgkotaro-jpg/cardiofirst.git
cd cardiofirst
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -I train_eval.py
node check_demo_parity.js      # optional: browser code vs scikit-learn
```

`train_eval.py` writes:
- `results/metrics.json` (all numbers above)
- `results/test_predictions_seed42.csv` (test-set probabilities and flags)
- `results/final_lr_probs_all_rows.csv` (demo model probabilities for all 303 rows, used by the parity check)
- `results/decision_curve_seed42.csv` and `.png`
- `results/calibration_seed42.png`
- `model.json` and `demo/model_params.js` (the logistic regression used by the demo)

The run takes about 40 seconds. All seeds are fixed (split seed 42, forest `random_state=42`, CV seeds equal to the split seed, bootstrap seed 42).

The script also checks that the exported formula gives the same test-set probabilities as scikit-learn (maximum difference about 2e-16).

## Demo

Live: https://vpgkotaro-jpg.github.io/cardiofirst/demo/ (nothing to install; values you enter stay in the browser).

Or open `demo/index.html` locally in any modern browser. No server, no internet, no install.

- Enter a patient, or use one of the three example buttons (the first three rows of the public dataset; these may have been used in training).
- Move the threshold slider to see how the flagged share changes.
- The page shows the logistic regression's held-out numbers and the limits.

## Files

- `train_eval.py`: data loading, model selection, held-out evaluation, calibration, decision curves, export.
- `demo/index.html`, `demo/predict.js`, `demo/model_params.js`: browser demo (logistic regression).
- `results/`: metrics, predictions, decision curve and calibration outputs.
- `data/`: UCI data and description file.
- `model.json`: exported logistic regression coefficients.
- `requirements.txt`: Python dependencies.
- `check_demo_parity.js`: checks the browser scoring code against scikit-learn.

## Licence

Code: MIT (see `LICENSE`). Data in `data/`: CC BY 4.0, UCI Machine Learning Repository.
