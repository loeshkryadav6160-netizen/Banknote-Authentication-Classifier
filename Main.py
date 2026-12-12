from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

app = FastAPI()
model = joblib.load("Banknote_model.pkl")

class Banknotefeatures(BaseModel):
    variance:float = Field(..., ge = -10, le = 15)
    skewness:float = Field(..., ge = -15, le = 20)
    curtosis:float = Field(..., ge = -10, le = 20)
    entropy:float = Field(..., ge = -10, le = 5)

@app.get ("/")
def home():
    return {"message": "Banknote Authentication API is running"}

@app.post ("/predict")
def predict(features:Banknotefeatures):
    data = [[features.variance, 
             features.skewness,
             features.curtosis,
             features.entropy]]

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0]

    return {
        "prediction": "authentic" if prediction == 0 else "forged",
        "confidence": float(max(probability))
    }

