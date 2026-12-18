"""Model evaluation, baseline comparison, and permutation feature importance."""

from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_predictions(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    """Compute MAE, RMSE, MAPE (safe for zero actuals), R2, and directional accuracy."""
    actual_arr = np.asarray(actual, dtype=np.float64).reshape(-1)
    pred_arr = np.asarray(predicted, dtype=np.float64).reshape(-1)

    if len(actual_arr) == 0 or len(actual_arr) != len(pred_arr):
        raise ValueError("Actual and predicted arrays must be non-empty and of equal length.")

    mae = float(mean_absolute_error(actual_arr, pred_arr))
    rmse = float(np.sqrt(mean_squared_error(actual_arr, pred_arr)))

    non_zero_mask = actual_arr != 0
    if np.any(non_zero_mask):
        mape = float(
            np.mean(np.abs((actual_arr[non_zero_mask] - pred_arr[non_zero_mask]) / actual_arr[non_zero_mask])) * 100.0
        )
    else:
        mape = None

    r2 = float(r2_score(actual_arr, pred_arr)) if len(actual_arr) >= 2 else None

    directional_accuracy = None
    if len(actual_arr) >= 2:
        actual_dir = np.sign(np.diff(actual_arr))
        pred_dir = np.sign(pred_arr[1:] - actual_arr[:-1])
        directional_accuracy = float(np.mean(actual_dir == pred_dir) * 100.0)

    errors = (pred_arr - actual_arr).tolist()

    return {
        "metrics": {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 4) if mape is not None else None,
            "r2": round(r2, 4) if r2 is not None else None,
            "directional_accuracy": round(directional_accuracy, 2) if directional_accuracy is not None else None,
            "test_samples": int(len(actual_arr)),
        },
        "errors": [round(float(e), 4) for e in errors],
    }


def compare_with_baselines(
    actual: np.ndarray,
    lstm_predicted: np.ndarray,
    persistence_pred: np.ndarray,
    sma20_pred: np.ndarray,
) -> dict[str, Any]:
    """Compare LSTM against Last-Value Persistence and SMA-20 baselines on the same test set."""
    return {
        "lstm": evaluate_predictions(actual, lstm_predicted)["metrics"],
        "persistence": evaluate_predictions(actual, persistence_pred)["metrics"],
        "sma_20": evaluate_predictions(actual, sma20_pred)["metrics"],
    }


def compute_permutation_importance(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Estimate feature contribution on test sequences by measuring MSE increase upon permutation."""
    if len(X_test) == 0 or len(feature_names) == 0:
        return []

    rng = np.random.default_rng(seed)
    base_preds = model.predict(X_test, verbose=0).reshape(-1)
    base_mse = float(np.mean((y_test - base_preds) ** 2))

    raw_scores: list[tuple[str, float]] = []
    for idx, name in enumerate(feature_names):
        X_perm = X_test.copy()
        perm_indices = rng.permutation(len(X_perm))
        X_perm[:, :, idx] = X_perm[perm_indices, :, idx]
        perm_preds = model.predict(X_perm, verbose=0).reshape(-1)
        perm_mse = float(np.mean((y_test - perm_preds) ** 2))
        delta = max(0.0, perm_mse - base_mse)
        raw_scores.append((name, delta))

    total = sum(s for _, s in raw_scores)
    results = []
    for name, score in sorted(raw_scores, key=lambda x: x[1], reverse=True):
        pct = round((score / total) * 100.0, 2) if total > 0 else round(100.0 / len(feature_names), 2)
        results.append({"feature": name, "contribution_percent": pct, "mse_increase": round(score, 6)})
    return results
