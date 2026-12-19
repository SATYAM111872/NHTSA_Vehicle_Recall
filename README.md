# Vehicle Recall Prediction

## Project Overview

A machine learning project to predict whether a vehicle make-model-model-year combination will experience a safety recall within the next **six calendar months**, using historical vehicle complaint data.

The objective is to identify potentially high-risk vehicles and prioritise them for further investigation.

## Target Definition

This is a binary classification task:

- **1:** At least one matching recall occurs within the six months following the observation month.
- **0:** No matching recall is recorded within that prediction window.

Predictions use information available up to the observation month.

## Model Performance

| Metric | Score |
|---|---:|
| PR-AUC | **0.4265** |
| ROC-AUC | **0.7820** |
| F1 Score | 0.4601 |
| F2 Score | **0.6424** |
| Recall | **0.8729** |
| Precision | 0.3124 |
| Precision@50 | **0.5720** |

## Key Results

- Achieved a **0.7820 ROC-AUC** and **0.4265 PR-AUC**.
- Identified **87.3% of actual future recalls** using an F2-optimised classification threshold.
- Achieved **57.2% average monthly Precision@50**, indicating that approximately 29 out of the 50 highest-ranked predictions per month correspond to actual future recalls.
- Used F2 to prioritise recall while evaluating the trade-off between false positives and false negatives.

---