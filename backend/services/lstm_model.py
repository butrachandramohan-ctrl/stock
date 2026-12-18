"""Configurable Keras LSTM architecture for stock closing price forecasting."""

import os
import random
from typing import Any

import numpy as np


def set_reproducible_seeds(seed: int = 42) -> None:
    """Set fixed random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)


def build_lstm_model(lookback: int, n_features: int, config: dict[str, Any]):
    """Build and compile the configurable stacked Sequential LSTM model."""
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Input, LSTM
    from tensorflow.keras.losses import Huber
    from tensorflow.keras.optimizers import Adam

    lstm_units_1 = int(config.get("lstm_units_1", 128))
    lstm_units_2 = int(config.get("lstm_units_2", 64))
    dropout_rate = float(config.get("dropout_rate", 0.2))
    dense_units = int(config.get("dense_units", 32))
    learning_rate = float(config.get("learning_rate", 0.001))
    loss_name = str(config.get("loss", "huber")).strip().lower()
    loss_fn = Huber() if loss_name == "huber" else "mse"

    model = Sequential(
        [
            Input(shape=(lookback, n_features)),
            LSTM(lstm_units_1, return_sequences=True),
            Dropout(dropout_rate),
            LSTM(lstm_units_2, return_sequences=False),
            Dropout(dropout_rate),
            Dense(dense_units, activation="relu"),
            Dense(1),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=["mae"],
    )
    return model
