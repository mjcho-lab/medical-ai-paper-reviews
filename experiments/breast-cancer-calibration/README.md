# Breast Cancer Probability Calibration

A reproducible educational experiment in medical machine learning and statistical evaluation.

## Research question

How do discrimination and probability calibration differ for logistic regression and sigmoid calibration on the same held-out examples?

## Data

The UCI Breast Cancer Wisconsin (Diagnostic) dataset contains 569 examples and 30 cell-nucleus features extracted from fine-needle aspirate images. The target is recoded so malignant = 1 and benign = 0. Data are loaded from the copy bundled with scikit-learn. Dataset credit belongs to Wolberg, Mangasarian, and the Street contributors, under CC BY 4.0. Source and citation are available at https://doi.org/10.24432/C5DW2B.

## Protocol

A fixed seed of 42 defines a stratified 75/25 row split. Each preprocessing scaler is fitted within its training pipeline. Five-fold stratified calibration uses only the training partition, including fold-local scaling. The held-out test partition is used for final evaluation. Models and the 0.5 classification threshold are fixed before inspecting results.

Compare a prevalence-only baseline, standardized logistic regression, and an ensemble of five logistic models with sigmoid calibration. The calibrated model also changes training sample size and ensembles predictions, so the comparison includes those effects.

ROC AUC and average precision measure ranking. Brier score is the mean squared error between predicted probabilities and binary outcomes. Log loss penalizes confident errors. Lower Brier score and log loss are better. The reliability diagram groups predictions into eight equal-width probability bins and omits empty bins.

## Reproduce

Use Python 3.13 and run from this directory.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python experiment.py --seed 42 --output results
```

The run writes metrics.json with exact split row indices, predictions.csv, and calibration.png. requirements.txt records the versions used in the executed experiment.

## Limitations

This small historical dataset supports an educational evaluation. The loader supplies row-level records without patient grouping or site identifiers, so independence across patients and institutions is unverified. External validation, demographic subgroup analysis, confidence intervals, and clinical utility evaluation remain future work. Reliability bins can contain few examples. A single random split cannot establish robust superiority, and additional seeds should be treated as sensitivity analysis rather than independent replication. Clinical deployment is outside the validated scope.

## Next experiment

Predefine repeated splits, paired bootstrap uncertainty, and a validation-only threshold selection rule. Keep each test partition isolated from model selection and report all predefined runs.

## Executed results

Python 3.13.2, seed 42, training size 426, held-out size 143. All three unittest tests passed.

| Model | ROC AUC | Average precision | Brier score | Log loss |
| --- | --- | --- | --- | --- |
| Prevalence baseline | 0.5000 | 0.3706 | 0.2333 | 0.6593 |
| Logistic regression | 0.9962 | 0.9943 | 0.0224 | 0.0776 |
| Sigmoid calibrated ensemble | 0.9969 | 0.9952 | 0.0309 | 0.1198 |

In this split, sigmoid calibration has slightly higher ranking metrics and worse probability error than plain logistic regression. This illustrates why calibration should be measured empirically. The single-split result supports further investigation of uncertainty and sample size.
