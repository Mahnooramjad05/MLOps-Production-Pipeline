import xgboost as xgb
import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd
import numpy as np
import os

class ModelTrainer:
    def __init__(self, model_name="sales_forecaster"):
        self.model_name = model_name

    def train(self, X_train, y_train, X_val, y_val):
        """Trains XGBoost model and logs to MLflow."""
        with mlflow.start_run():
            params = {
                "objective": "reg:squarederror",
                "n_estimators": 100,
                "learning_rate": 0.05,
                "max_depth": 6
            }
            
            model = xgb.XGBRegressor(**params)
            model.fit(X_train, y_train)
            
            # Predict and Evaluate
            preds = model.predict(X_val)
            mae = mean_absolute_error(y_val, preds)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("rmse", rmse)
            
            # Save Model
            mlflow.sklearn.log_model(model, "model")
            
            print(f"Training Complete. MAE: {mae:.2f}, RMSE: {rmse:.2f}")
            return model, mae
