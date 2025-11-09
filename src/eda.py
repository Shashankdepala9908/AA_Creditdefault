# --- add to src/eda.py ---
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

def save_confusion_matrix(y_true, y_pred, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def save_roc_curve(y_true, y_proba, out_path: str):
    """y_proba can be 1D scores or 2D probs; handles binary only."""
    if y_proba is None:
        return
    # Get positive class probabilities if 2D
    if hasattr(y_proba, "ndim") and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
        y_score = y_proba[:, 1]
    else:
        y_score = y_proba
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax)
    ax.set_title("ROC Curve (binary)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
