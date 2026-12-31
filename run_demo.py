import numpy as np
import pandas as pd
from anomaly_module import AnomalyDetectionModule

rng = np.random.default_rng(42)
baseline = pd.DataFrame(rng.normal(loc=50, scale=5, size=(500, 3)), columns=["f1", "f2", "f3"])

incoming = pd.DataFrame(
    np.vstack([
        rng.normal(loc=50, scale=5, size=(20, 3)),
        np.array([[120.0, 5.0, 140.0]]),
    ]),
    columns=["f1", "f2", "f3"],
)

detector = AnomalyDetectionModule().fit(baseline)
print(detector.predict(incoming).tail(5))
