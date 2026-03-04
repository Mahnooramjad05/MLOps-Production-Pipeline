from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import mlflow.pyfunc
import os

app = FastAPI(title="Sales Forecasting Production API")

# Load model from Registry or local artifact
# In production: "models:/sales_forecaster/Production"
MODEL_PATH = "training/mlruns/0/model" 
model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        # For demo, we check if model directory exists
        if os.path.exists(MODEL_PATH):
            model = mlflow.pyfunc.load_model(MODEL_PATH)
    except Exception as e:
        print(f"Model load failed: {e}")

class ForecastRequest(BaseModel):
    data: list # List of feature dictionaries

@app.get("/")
def health():
    return {"status": "active", "model_version": "1.0.0"}

@app.post("/predict")
def predict(request: ForecastRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    df = pd.DataFrame(request.data)
    predictions = model.predict(df)
    
    return {"forecast": predictions.tolist()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
