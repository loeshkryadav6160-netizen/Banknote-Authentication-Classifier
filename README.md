# Bank Note Authentication Classifier

A machine learning project that classifies banknotes as authentic or forged based on
image-derived statistical features (variance, skewness, curtosis, entropy), deployed
as a live REST API.

## Overview
This project compares four classical ML approaches on the same dataset to find the
best-performing model, using proper train/test splits and 5-fold cross-validation
throughout. The best model is deployed via FastAPI as a working prediction endpoint.

## Results
| Model | Test Accuracy | CV Average |
|---|---|---|
| Logistic Regression | 98.5% | 98.98% |
| Decision Tree (depth=10) | 98.2% | — |
| Random Forest | 99.3% | 99.56% |
| **Gradient Boosting (depth=3)** | **100%** | **99.56%** |

Gradient Boosting was selected as the final model, with max_depth tuned specifically
to avoid overfitting (tested depths 1–10; depth=3 gave the best train/test balance).

## API Usage
Run locally:
```bash
uvicorn Main:app --reload
```
Then visit `http://127.0.0.1:8000/docs` for interactive testing, or send a POST
request to `/predict`:
```json
{
  "variance": 3.6216,
  "skewness": 8.6661,
  "curtosis": -2.8073,
  "entropy": -0.44699
}
```
Returns:
```json
{
  "prediction": "authentic",
  "confidence": 0.99
}
```

## Tech Stack
- Python, Pandas, scikit-learn
- FastAPI, Pydantic, Uvicorn
- Git/GitHub for version control

## Dataset
UCI Bank Note Authentication dataset — 1,372 samples, 4 numeric features extracted
from wavelet-transformed banknote images.