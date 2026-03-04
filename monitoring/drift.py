import pandas as pd
from scipy.stats import ks_2samp
import logging

logger = logging.getLogger(__name__)

class DriftDetector:
    def __init__(self, threshold=0.05):
        self.threshold = threshold

    def detect_drift(self, reference_data: pd.DataFrame, current_data: pd.DataFrame):
        """Detects drift using Kolmogorov-Smirnov test."""
        drift_results = {}
        for column in reference_data.select_dtypes(include=['number']).columns:
            stat, p_value = ks_2samp(reference_data[column], current_data[column])
            is_drift = p_value < self.threshold
            drift_results[column] = {
                "p_value": p_value,
                "is_drift": is_drift
            }
            if is_drift:
                logger.warning(f"DRIFT DETECTED in column: {column}")
                
        return drift_results

    def should_retrain(self, drift_results: dict):
        """Business logic to trigger retraining."""
        drift_count = sum(1 for v in drift_results.values() if v["is_drift"])
        # Retrain if more than 30% of features show drift
        return drift_count / len(drift_results) > 0.3
