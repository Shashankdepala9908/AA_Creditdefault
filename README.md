# Credit Default Classification — VS Code Repo

This repository converts your Jupyter notebook work into a clean Python script workflow suitable for **Visual Studio Code** and **GitHub**.

## Dataset
- **Name:** Default of Credit Card Clients (UCI)
- **Columns:** Matches `UCI_Credit_Card.csv` as provided by UCI.
- **Source/URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/00350/UCI%20Credit%20Card.csv

> If the URL becomes unavailable, place the file `UCI_Credit_Card.csv` into `data/` or provide `--data-path` to `src/main.py`.

## Environment
- Developed and tested on Python 3.10+

## Setup (VS Code)
1. Clone this repo (or unzip the provided artifact).
2. Open the folder in **VS Code**.
3. Create & select a virtual environment:
   ```bash
   python -m venv .venv
   .venv/Scripts/activate  # Windows
   # or
   source .venv/bin/activate  # macOS/Linux
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run Instructions
Run end-to-end training and evaluation:
```bash
python -m src.main --data-path data/UCI_Credit_Card.csv --test-size 0.2 --limit 0 --out-dir artifacts
```
If `--data-path` is missing, the script attempts to download the dataset from UCI automatically.

## What it does
1. **EDA (minimal, scripted):** `src/eda.py` can generate basic figures in `figures/` (target distribution + correlation heatmap). You can call it from your own script or integrate as needed.
2. **Preprocessing:** `src/preprocess.py` builds a `ColumnTransformer` that imputes/scales numeric features and one-hot encodes categoricals.
3. **Model:** `src/model.py` defines a `Pipeline` with the preprocessor and a `LogisticRegression` classifier.
4. **Evaluation:** `src/evaluate.py` reports accuracy, F1 (macro), and ROC AUC (if available), plus a confusion matrix and `classification_report`.
5. **Main:** `src/main.py` stitches it all together and saves a trained pipeline to `artifacts/model.joblib`.

## Decisions & Notes
- **Model choice:** Logistic Regression is a strong baseline for tabular classification and trains quickly.
- **Imputation:** Median for numeric; most-frequent for categorical.
- **Scaling:** StandardScaler for numeric features ensures model stability.
- **Encoding:** OneHotEncoder with `handle_unknown="ignore"` for safety on test-time categories.
- **Stratified split:** Preserves class balance.
- **Figures:** Optional outputs saved under `figures/` if you use `eda.quick_overview()`.
- **Reproducibility:** Fixed `random_state=42` where relevant.

## Project Structure
```
.
├─ src/
│  ├─ __init__.py
│  ├─ utils.py
│  ├─ eda.py
│  ├─ preprocess.py
│  ├─ model.py
│  ├─ evaluate.py
│  └─ main.py
├─ figures/        # optional plots referenced in PPT
├─ data/           # put UCI_Credit_Card.csv here (not committed)
├─ requirements.txt
├─ README.md
└─ .gitignore
```

## VS Code Tips
- Use the **Python** extension for IntelliSense, debugging, and testing.
- Configure a launch config (Run and Debug) with `module`: `src.main` and args you prefer.
- Use **GitHub Copilot** responsibly to speed up boilerplate—but validate all code before committing.

---
*Generated on 2025-11-07*
