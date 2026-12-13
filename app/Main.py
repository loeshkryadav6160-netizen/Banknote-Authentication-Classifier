from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path
import joblib

app = FastAPI()
File_parent = Path (__file__).resolve().parent.parent
File_path = File_parent/"model"/"banknote_model.pkl"
model = joblib.load(File_path)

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

