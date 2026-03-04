import pandas as pd
import numpy as np
import logging
from typing import Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataIngestor:
    def __init__(self):
        pass

    def load_data(self, path: str) -> pd.DataFrame:
        """Loads raw time-series data."""
        logger.info(f"Loading data from {path}")
        # In production, this might be a SQL query or S3 link
        df = pd.read_csv(path)
        return df

    def validate_data(self, df: pd.DataFrame) -> bool:
        """Validates schema and data quality."""
        required_columns = ["date", "sales"]
        if not all(col in df.columns for col in required_columns):
            logger.error("Missing required columns")
            return False
        
        if df["sales"].isnull().sum() > 0:
            logger.warning("Missing values detected in sales")
            
        return True

    def split_data(self, df: pd.DataFrame, test_size=0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Time-aware split for forecasting."""
        df = df.sort_values("date")
        split_idx = int(len(df) * (1 - test_size))
        train, test = df.iloc[:split_idx], df.iloc[split_idx:]
        return train, test
