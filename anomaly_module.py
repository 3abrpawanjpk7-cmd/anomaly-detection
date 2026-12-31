from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


@dataclass(frozen=True)
class AnomalyConfig:
    contamination: float = 0.01
    random_state: int = 42
    score_threshold: float = 0.65


class AnomalyDetectionModule:
    def __init__(self, config: AnomalyConfig = AnomalyConfig()) -> None:
        self.config = config
        self.model = IsolationForest(
            contamination=config.contamination,
            random_state=config.random_state,
        )
        self._min_raw: float = 0.0
        self._max_raw: float = 1.0

    def _raw_scores(self, X: pd.DataFrame) -> np.ndarray:
        return -self.model.decision_function(X)

    def fit(self, baseline_df: pd.DataFrame) -> "AnomalyDetectionModule":
        self.model.fit(baseline_df)
        raw = self._raw_scores(baseline_df)
        self._min_raw = float(np.percentile(raw, 1))
        self._max_raw = float(np.percentile(raw, 99.9))
        return self

    def score(self, df: pd.DataFrame) -> pd.Series:
        raw = self._raw_scores(df)
        denom = max(self._max_raw - self._min_raw, 1e-9)
        normalized = np.clip((raw - self._min_raw) / denom, 0.0, 1.0)
        return pd.Series(normalized, index=df.index, name="anomaly_score")

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        scores = self.score(df)
        return pd.DataFrame(
            {
                "anomaly_score": scores,
                "is_anomaly": scores >= self.config.score_threshold,
            },
            index=df.index,
        )