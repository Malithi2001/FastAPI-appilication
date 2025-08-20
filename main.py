from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Iris Classification API", description="API for Iris flower classification inference")

class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

model = joblib.load('model.pkl')
feature_names = joblib.load('feature_names.pkl')
class_names = joblib.load('target_names.pkl')

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running"}

@app.post("/predict")
def predict(input_data: PredictionInput):
    try:
        features = np.array([[input_data.sepal_length, input_data.sepal_width, input_data.petal_length, input_data.petal_width]])
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        return {
            "prediction": class_names[prediction],
            "probabilities": dict(zip(class_names, probabilities))
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "problem_type": "classification",
        "features": feature_names
    }
