# Bank Note Authentication Classifier

A machine learning project that classifies banknotes as authentic or forged based on
image-derived statistical features (variance, skewness, curtosis, entropy).

## Overview
This project compares four classical ML approaches on the same dataset to find the
best-performing model, using proper train/test splits and 5-fold cross-validation
throughout.

## Results
| Model | Test Accuracy | CV Average |
|---|---|---|
| Logistic Regression | 98.5% | 98.98% |
| Decision Tree (depth=10) | 98.2% | — |
| Random Forest | 99.3% | 99.56% |
| Gradient Boosting (depth=3) | 100% | 99.56% |

## Tech Stack
- Python, Pandas, scikit-learn
- Data cleaning, feature engineering, cross-validation

## Dataset
UCI Bank Note Authentication dataset — 1,372 samples, 4 numeric features extracted
from wavelet-transformed banknote images.

## Next Steps
- Deploy the best model (Gradient Boosting) via FastAPI