import argparse
import os
import sys
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# --- Make running the file directly work (adds project root to sys.path) ---
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Absolute imports so both "python -m src.main" and "python src/main.py" work
from src.utils import load_data  # type: ignore
from src.preprocess import split_X_y, build_preprocessor  # type: ignore
from src.evaluate import evaluate_classification, pretty_report  # type: ignore


def build_pipeline(X_train):
    """
    Build the full pipeline: ColumnTransformer preprocessing + LogisticRegression.
    """
    preprocessor = build_preprocessor(X_train)
    clf = LogisticRegression(max_iter=200, solver="lbfgs")  # safe across sklearn versions
    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", clf),
    ])
    return pipe


def run(args):
    df = load_data(args.data_path)
    if args.limit and args.limit > 0:
        df = df.sample(args.limit, random_state=42)

    # Ensure target exists before splitting (helpful error if not)
    if "default.payment.next.month" not in df.columns:
        raise KeyError(
            "Target column 'default.payment.next.month' not found in the dataset. "
            "Please confirm the CSV is the UCI Credit Card dataset."
        )

    X, y = split_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    pipe = build_pipeline(X_train)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    try:
        y_proba = pipe.predict_proba(X_test)
    except Exception:
        y_proba = None

    metrics = evaluate_classification(y_test, y_pred, y_proba)
    print("Metrics:", metrics)
    print(pretty_report(y_test, y_pred))

    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "model.joblib")
    joblib.dump(pipe, model_path)
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UCI Credit Default: EDA → Preprocess → Model → Evaluate"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=os.path.join("data", "UCI_Credit_Card.csv"),
        help="Path to CSV (local).",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test size fraction")
    parser.add_argument("--limit", type=int, default=0, help="Optional row limit for quick runs")
    parser.add_argument("--out-dir", type=str, default="artifacts", help="Where to save model and outputs")
    args = parser.parse_args()
    run(args)
