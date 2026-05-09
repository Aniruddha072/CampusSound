"""
YAMNet Fine-Tuning Head
=========================
A lightweight dense classifier head placed on top of frozen YAMNet embeddings
for domain-specific campus sound classification.

Architecture:
    YAMNet embeddings (1024-d, frozen)
        → Dense(256, ReLU) + BatchNorm + Dropout(0.4)
        → Dense(128, ReLU) + BatchNorm + Dropout(0.3)
        → Dense(num_classes, Softmax)
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def build_yamnet_head(
    num_classes: int,
    embedding_dim: int = 1024,
    hidden_units: list[int] = [256, 128],
    dropout_rate: float = 0.4,
    learning_rate: float = 1e-3,
):
    """
    Build a dense classifier head for YAMNet embeddings.

    Args:
        num_classes: Number of output classes.
        embedding_dim: Dimension of input embeddings (1024 for YAMNet).
        hidden_units: List of hidden layer sizes.
        dropout_rate: Dropout fraction after each hidden layer.
        learning_rate: Adam optimizer learning rate.

    Returns:
        Compiled Keras Sequential model.
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.layers import (  # type: ignore
            BatchNormalization, Dense, Dropout, Input,
        )
        from tensorflow.keras.models import Sequential  # type: ignore
    except ImportError as e:
        raise ImportError(
            "TensorFlow is required. Install with: pip install tensorflow"
        ) from e

    model = Sequential(name="yamnet_head")
    model.add(Input(shape=(embedding_dim,), name="yamnet_embedding"))

    for i, units in enumerate(hidden_units):
        model.add(Dense(units, activation="relu", name=f"dense_{i+1}"))
        model.add(BatchNormalization(name=f"bn_{i+1}"))
        model.add(Dropout(dropout_rate, name=f"dropout_{i+1}"))

    model.add(Dense(num_classes, activation="softmax", name="output"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(
        "YAMNet head built: %d → %s → %d classes",
        embedding_dim, hidden_units, num_classes,
    )
    return model


def train_yamnet_head(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    patience: int = 5,
    save_path: str | Path | None = None,
):
    """
    Train the YAMNet head with early stopping and optional checkpointing.

    Args:
        model: Compiled Keras model.
        X_train, y_train: Training embeddings and integer labels.
        X_val, y_val: Validation embeddings and labels.
        epochs: Max training epochs.
        batch_size: Mini-batch size.
        patience: EarlyStopping patience (in epochs).
        save_path: If provided, saves best model weights here.

    Returns:
        Keras History object.
    """
    try:
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint  # type: ignore
    except ImportError as e:
        raise ImportError("TensorFlow is required.") from e

    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        )
    ]

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            ModelCheckpoint(
                filepath=str(save_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            )
        )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    logger.info(
        "Training complete. Best val_accuracy: %.4f",
        max(history.history["val_accuracy"]),
    )
    return history
