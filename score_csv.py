import argparse
import joblib
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a CSV for anomalies.")
    parser.add_argument("--model", default="model.joblib")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="scored_output.csv")
    args = parser.parse_args()

    model = joblib.load(args.model)
    raw_df = pd.read_csv(args.input)
    features = raw_df.select_dtypes(include="number").dropna()

    preds = model.predict(features)
    out = raw_df.loc[features.index].copy()
    out["anomaly_score"] = preds["anomaly_score"]
    out["is_anomaly"] = preds["is_anomaly"]
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} rows to {args.output}")


if __name__ == "__main__":
    main()
