"""End-to-end tests for Step 2 LSTM training, evaluation, and forecasting."""

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from config import Config
from services.sequence_generator import (
    inverse_transform_close,
    prepare_chronological_splits,
    validate_training_feasibility,
)


@pytest.fixture()
def client(tmp_path):
    """Create an isolated Flask test client for Step 1 + Step 2."""

    class TestConfig(Config):
        TESTING = True
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODELS_FOLDER = tmp_path / "models"
        STATE_FILE = PROCESSED_FOLDER / ".dataset_state.json"

    app = create_app(TestConfig)
    with app.test_client() as test_client:
        yield test_client, TestConfig


def _build_ohlcv_csv(num_rows: int = 120, start_price: float = 120.0) -> bytes:
    """Create a deterministic synthetic OHLCV CSV solely for test execution."""
    dates = pd.bdate_range("2024-01-01", periods=num_rows)
    rows = ["Date,Open,High,Low,Close,Volume"]
    price = start_price
    for i, d in enumerate(dates):
        delta = np.sin(i / 5.0) * 1.5 + 0.25
        open_p = round(price, 2)
        close_p = round(max(10.0, open_p + delta), 2)
        high_p = round(max(open_p, close_p) + 1.2, 2)
        low_p = round(max(1.0, min(open_p, close_p) - 1.1), 2)
        vol = 1000000 + (i * 5000)
        rows.append(f"{d.strftime('%Y-%m-%d')},{open_p},{high_p},{low_p},{close_p},{vol}")
        price = close_p
    return ("\n".join(rows) + "\n").encode("utf-8")


def test_chronological_split_and_no_leakage():
    df = pd.read_csv(io.BytesIO(_build_ohlcv_csv(160)))
    prepared = prepare_chronological_splits(df, lookback=15, train_ratio=0.70, val_ratio=0.15)

    n = prepared["split_info"]["total_rows"]
    train_rows = prepared["split_info"]["train_rows"]
    assert n == len(df) - 49  # 49-row SMA_50 warm-up dropped causally
    assert len(prepared["features"]) == 15
    assert prepared["dates_train"][-1] < prepared["dates_val"][0] < prepared["dates_test"][0]

    # Verify scaler was fitted on training split only
    train_scaled_close_max = prepared["scaled_all"][:train_rows, prepared["target_idx"]].max()
    assert np.isclose(train_scaled_close_max, 1.0, atol=1e-6)

    # Verify inverse transform round-trip
    inv = inverse_transform_close(
        prepared["y_test"],
        prepared["scaler"],
        n_features=len(prepared["features"]),
        target_idx=prepared["target_idx"],
    )
    assert np.allclose(inv, prepared["actual_test_prices"], atol=1e-3)


def test_insufficient_data_rejected(client):
    test_client, _ = client
    small_csv = _build_ohlcv_csv(30)
    up = test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(small_csv), "small.csv")},
        content_type="multipart/form-data",
    )
    assert up.status_code == 201
    prep = test_client.post("/api/dataset/preprocess", json={"missing_method": "ffill"})
    assert prep.status_code == 200

    res = test_client.post("/api/model/train", json={"lookback_window": 60, "epochs": 2})
    assert res.status_code == 400
    assert "Insufficient historical data" in res.get_json()["error"]


def test_end_to_end_lstm_training_evaluation_and_forecasting(client):
    test_client, cfg = client
    csv_bytes = _build_ohlcv_csv(120)

    assert test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(csv_bytes), "tatasteel_test.csv")},
        content_type="multipart/form-data",
    ).status_code == 201

    assert test_client.post("/api/dataset/preprocess", json={"missing_method": "ffill"}).status_code == 200

    # Start background training
    train_res = test_client.post(
        "/api/model/train",
        json={"lookback_window": 15, "epochs": 2, "batch_size": 16, "learning_rate": 0.002},
    )
    assert train_res.status_code == 202

    # Poll until complete (up to 120s)
    deadline = time.time() + 120
    status_data = None
    while time.time() < deadline:
        st = test_client.get("/api/model/status").get_json()
        status_data = st["training"]
        if status_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    assert status_data is not None
    assert status_data["status"] == "completed", f"Training failed: {status_data.get('error')}"
    model_dirs = [d for d in cfg.MODELS_FOLDER.iterdir() if d.is_dir() and d.name.startswith("model_")]
    assert len(model_dirs) == 1
    assert (model_dirs[0] / "lstm_model.keras").exists()
    assert (model_dirs[0] / "scaler.pkl").exists()
    assert (model_dirs[0] / "model_metadata.json").exists()

    # Evaluation + baselines + feature importance + indicators
    eval_res = test_client.get("/api/model/evaluation")
    assert eval_res.status_code == 200
    eval_json = eval_res.get_json()
    assert eval_json["metrics"]["test_samples"] > 0
    assert eval_json["metrics"]["mae"] >= 0
    assert eval_json["metrics"]["rmse"] >= 0
    assert "persistence" in eval_json["baseline_comparison"]
    assert "sma_20" in eval_json["baseline_comparison"]
    assert len(eval_json["feature_importance"]) == 14
    assert len(eval_json["technical_indicators_tail"]["dates"]) > 0

    # Training history
    hist_res = test_client.get("/api/model/training-history")
    assert hist_res.status_code == 200
    assert len(hist_res.get_json()["history"]) == 2

    # Test prediction endpoint
    test_pred_res = test_client.post("/api/prediction/test")
    assert test_pred_res.status_code == 200
    tp = test_pred_res.get_json()
    assert len(tp["dates"]) == eval_json["metrics"]["test_samples"]
    assert len(tp["actual_prices"]) == eval_json["metrics"]["test_samples"]
    assert len(tp["predicted_prices"]) == eval_json["metrics"]["test_samples"]

    # Future forecast endpoint with calibrated uncertainty bands
    fc_res = test_client.post("/api/prediction/forecast", json={"horizon": 7})
    assert fc_res.status_code == 200
    fc = fc_res.get_json()
    assert fc["horizon_trading_days"] == 7
    assert len(fc["forecasts"]) == 7
    assert "lower_95" in fc["forecasts"][0]
    assert "upper_95" in fc["forecasts"][0]
    assert "uncertainty_disclaimer" in fc

    # Prediction history
    ph_res = test_client.get("/api/prediction/history")
    assert ph_res.status_code == 200
    assert len(ph_res.get_json()["history"]) >= 1


def test_adaptive_lookback_and_dataset_sizes(client):
    # 100 rows: SMA_50 disabled -> 80 usable rows (20-row Volatility_20 warm-up) -> lookback=60 is infeasible (needs 93)
    df_100 = pd.read_csv(io.BytesIO(_build_ohlcv_csv(100)))
    f_100_60 = validate_training_feasibility(df_100, lookback=60)
    assert f_100_60["is_feasible"] is False
    assert f_100_60["total_uploaded_rows"] == 100
    assert f_100_60["usable_rows"] == 80
    assert f_100_60["rows_removed_warmup"] == 20
    assert any("SMA_50" in item for item in f_100_60["disabled_indicators"])
    assert f_100_60["required_minimum_rows"] == 90

    # 120 rows: SMA_50 disabled -> 100 usable rows (vs 71 before), recommended lookback 15 (10-20)
    df_120 = pd.read_csv(io.BytesIO(_build_ohlcv_csv(120)))
    f_120_60 = validate_training_feasibility(df_120, lookback=60)
    assert f_120_60["is_feasible"] is True
    assert f_120_60["total_uploaded_rows"] == 120
    assert f_120_60["usable_rows"] == 100
    assert f_120_60["rows_removed_warmup"] == 20
    assert any("SMA_50" in item for item in f_120_60["disabled_indicators"])
    assert f_120_60["recommended_lookback"] == 15
    assert f_120_60["recommended_range"] == "10–20"

    f_120_80 = validate_training_feasibility(df_120, lookback=80)
    assert f_120_80["is_feasible"] is False
    assert f_120_80["required_minimum_rows"] > 100

    f_120_15 = validate_training_feasibility(df_120, lookback=15)
    assert f_120_15["is_feasible"] is True
    assert prepare_chronological_splits(df_120, lookback=15)["split_info"]["total_rows"] == 100

    # 250 rows: SMA_50 enabled -> 201 usable rows, recommended lookback 25 (20-30)
    df_250 = pd.read_csv(io.BytesIO(_build_ohlcv_csv(250)))
    f_250 = validate_training_feasibility(df_250, lookback=25)
    assert f_250["is_feasible"] is True
    assert f_250["usable_rows"] == 201
    assert f_250["disabled_indicators"] == []
    assert f_250["recommended_lookback"] == 25
    assert f_250["recommended_range"] == "20–30"
    assert prepare_chronological_splits(df_250, lookback=25)["split_info"]["total_rows"] == 201

    # 500 rows: 451 usable rows, recommended lookback 45 (30-60)
    df_500 = pd.read_csv(io.BytesIO(_build_ohlcv_csv(500)))
    f_500 = validate_training_feasibility(df_500, lookback=45)
    assert f_500["is_feasible"] is True
    assert f_500["usable_rows"] == 451
    assert f_500["recommended_lookback"] == 45
    assert f_500["recommended_range"] == "30–60"
    assert prepare_chronological_splits(df_500, lookback=45)["split_info"]["total_rows"] == 451

    # 600 rows: 551 usable rows, recommended lookback 60 (60-90)
    df_600 = pd.read_csv(io.BytesIO(_build_ohlcv_csv(600)))
    f_600 = validate_training_feasibility(df_600, lookback=60)
    assert f_600["is_feasible"] is True
    assert f_600["usable_rows"] == 551
    assert f_600["recommended_lookback"] == 60
    assert f_600["recommended_range"] == "60–90"
    assert prepare_chronological_splits(df_600, lookback=60)["split_info"]["total_rows"] == 551

    # API integration on 120-row dataset with infeasible lookback=80
    test_client, _ = client
    assert test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(_build_ohlcv_csv(120)), "short_120.csv")},
        content_type="multipart/form-data",
    ).status_code == 201
    assert test_client.post("/api/dataset/preprocess", json={"missing_method": "ffill"}).status_code == 200

    cfg_res = test_client.get("/api/model/config?lookback_window=80")
    assert cfg_res.status_code == 200
    feas = cfg_res.get_json()["dataset_feasibility"]
    assert feas["is_feasible"] is False
    assert feas["usable_rows"] == 100
    assert feas["recommended_lookback"] == 15

    bad_train = test_client.post("/api/model/train", json={"lookback_window": 80, "epochs": 2})
    assert bad_train.status_code == 400
    bad_json = bad_train.get_json()
    assert "validation_details" in bad_json
    assert bad_json["validation_details"]["total_uploaded_rows"] == 120
    assert bad_json["validation_details"]["usable_rows"] == 100
    assert bad_json["validation_details"]["selected_lookback"] == 80
    assert bad_json["validation_details"]["recommended_lookback"] == 15
