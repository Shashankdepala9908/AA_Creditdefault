import os
import glob
import pandas as pd


def load_data(path=None):
    """
    Load the UCI Credit Card Default dataset from a local file.
    Priority:
      1) --data-path argument
      2) data/UCI_Credit_Card.csv in project folder
      3) Any CSV with similar name anywhere in project

    Raises FileNotFoundError with clear instructions if not found.
    """

    # 1) If user provided a path
    if path and os.path.exists(path):
        print(f"[INFO] Loading dataset from --data-path: {path}")
        return pd.read_csv(path)

    # 2) Default expected location
    default_path = os.path.join("data", "UCI_Credit_Card.csv")
    if os.path.exists(default_path):
        print(f"[INFO] Loading dataset from data/: {default_path}")
        return pd.read_csv(default_path)

    # 3) Search project for any matching CSV file
    search_patterns = [
        "**/UCI_Credit_Card.csv",
        "**/*credit*card*default*.csv",
        "**/*default*of*credit*card*.csv",
    ]
    for pattern in search_patterns:
        for found_path in glob.glob(pattern, recursive=True):
            print(f"[INFO] Found dataset automatically: {found_path}")
            return pd.read_csv(found_path)

    # If we reach here → nothing found
    raise FileNotFoundError(
        "\nDataset NOT found.\n"
        "Fix by doing one of the following:\n"
        "1) Place `UCI_Credit_Card.csv` inside the folder: data/\n"
        "2) OR run with full path, example:\n"
        '   python -m src.main --data-path "C:\\Users\\YourName\\Downloads\\UCI_Credit_Card.csv"'
    )
