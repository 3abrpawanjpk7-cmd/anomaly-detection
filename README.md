# Anomaly Detection Module

Reusable Isolation Forest anomaly detection module in Python with Joblib serialization and a CSV CLI scorer.

## Files
- `anomaly_module.py` — core `AnomalyDetectionModule` class (`fit`, `score`, `predict`)
- `run_demo.py` — validation script
- `score_csv.py` — CLI wrapper for scoring CSV files
- `model.joblib` — serialized model artifact
- `data.csv` — sample input dataset
- `scored_output.csv` — sample CLI output

## Usage
~~~powershell
python run_demo.py
python score_csv.py --input data.csv --output scored_output.csv
~~~
