from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
import pandas as pd
import numpy as np

class TimeSeriesFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, target_col="sales", lag_periods=[1, 7, 30]):
        self.target_col = target_col
        self.lag_periods = lag_periods

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X['date'] = pd.to_datetime(X['date'])
        
        # Lag features
        for lag in self.lag_periods:
            X[f'lag_{lag}'] = X[self.target_col].shift(lag)
            
        # Rolling features
        X['rolling_mean_7'] = X[self.target_col].shift(1).rolling(window=7).mean()
        X['rolling_std_7'] = X[self.target_col].shift(1).rolling(window=7).std()
        
        # Calendar features
        X['day_of_week'] = X['date'].dt.dayofweek
        X['month'] = X['date'].dt.month
        
        return X.dropna()

def get_feature_pipeline():
    """Returns the serialized feature engineering pipeline."""
    return Pipeline([
        ("time_features", TimeSeriesFeatures())
    ])
