from __future__ import annotations

from typing import Dict, Optional, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from numpy.typing import ArrayLike


def _to_numpy(x: Optional[ArrayLike]) -> Optional[np.ndarray]:
    """Best-effort convert lists/Series/DataFrames to a NumPy array."""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    try:
        # Handles pandas Series/DataFrame and Python lists
        return np.asarray(x)
    except Exception:
        return None


def evaluate_classification(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: Optional[Union[ArrayLike, np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Compute common classification metrics.

    Returns:
        {
            "accuracy": ...,
            "f1_macro": ...,
            "roc_auc": ... (if y_proba supplied and valid)
        }

    ROC-AUC handling:
      - Binary:
          * If y_proba is 2D with shape[1] == 2, uses column 1 (positive class).
          * If y_proba is 1D, uses it directly.
      - Multiclass (K > 2):
          * If y_proba is 2D with shape[1] > 2, computes macro OVR ROC-AUC.
    """
    y_true_np = _to_numpy(y_true)
    y_pred_np = _to_numpy(y_pred)
    y_proba_np = _to_numpy(y_proba)

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true_np, y_pred_np)),
        "f1_macro": float(f1_score(y_true_np, y_pred_np, average="macro")),
    }

    # Try to compute ROC-AUC if we have probabilities/scores
    if y_proba_np is not None:
        try:
            if y_proba_np.ndim == 1:
                # Binary or decision scores
                metrics["roc_auc"] = float(roc_auc_score(y_true_np, y_proba_np))
            elif y_proba_np.ndim == 2:
                n_classes = y_proba_np.shape[1]
                if n_classes == 2:
                    # Positive class probability
                    metrics["roc_auc"] = float(roc_auc_score(y_true_np, y_proba_np[:, 1]))
                elif n_classes > 2:
                    # Multiclass probabilities
                    metrics["roc_auc"] = float(
                        roc_auc_score(y_true_np, y_proba_np, multi_class="ovr", average="macro")
                    )
        except Exception:
            # Leave ROC-AUC out if it can't be computed
            pass

    return metrics


def pretty_report(y_true: ArrayLike, y_pred: ArrayLike) -> str:
    """
    Return a human-readable report including per-class precision/recall/F1 and the confusion matrix.
    """
    report = classification_report(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    return f"{report}\nConfusion Matrix:\n{cm}"
