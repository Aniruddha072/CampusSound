"""
CNN Model for Log-Mel Spectrogram Classification
==================================================
A configurable 2D CNN that operates on log-mel spectrograms.
Supports variable depth, batch normalization, and dropout.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def build_cnn(
    input_shape: tuple[int, int, int],
    num_classes: int,
    filters: list[int] = [32, 64, 128],
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
):
    """
    Build a CNN for log-mel spectrogram classification.

    Args:
        input_shape: (n_mels, time_frames, 1) — height, width, channels.
        num_classes: Number of output classes.
        filters: Number of filters per Conv2D block.
        dropout_rate: Dropout after flatten.
        learning_rate: Adam learning rate.

    Returns:
        Compiled Keras model.
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.layers import (  # type: ignore
            BatchNormalization, Conv2D, Dense, Dropout,
            Flatten, GlobalAveragePooling2D, Input, MaxPooling2D,
        )
        from tensorflow.keras.models import Sequential  # type: ignore
    except ImportError as e:
        raise ImportError("TensorFlow is required for CNN model.") from e

    model = Sequential(name="campus_sound_cnn")
    model.add(Input(shape=input_shape))

    for i, f in enumerate(filters):
        model.add(Conv2D(f, (3, 3), activation="relu", padding="same", name=f"conv_{i+1}"))
        model.add(BatchNormalization(name=f"bn_{i+1}"))
        model.add(MaxPooling2D((2, 2), name=f"pool_{i+1}"))

    model.add(Flatten(name="flatten"))
    model.add(Dense(256, activation="relu", name="fc1"))
    model.add(Dropout(dropout_rate, name="dropout"))
    model.add(Dense(num_classes, activation="softmax", name="output"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(
        "CNN built: input=%s, filters=%s, classes=%d",
        input_shape, filters, num_classes,
    )
    return model


def train_cnn(
    model,
    X_train: np.ndarray,
    y_train_onehot: np.ndarray,
    X_val: np.ndarray,
    y_val_onehot: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    patience: int = 7,
    save_path: str | Path | None = None,
    class_weight: dict | None = None,
):
    """
    Train the CNN with early stopping and optional model saving.

    Args:
        model: Compiled Keras CNN model.
        X_train: Shape (N, n_mels, max_len, 1).
        y_train_onehot: One-hot encoded labels.
        X_val, y_val_onehot: Validation data.
        epochs: Max training epochs.
        batch_size: Mini-batch size.
        patience: EarlyStopping patience.
        save_path: Save best model here if provided.
        class_weight: Dict of {class_idx: weight} for imbalanced data.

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
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            ModelCheckpoint(
                filepath=str(save_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            )
        )

    history = model.fit(
        X_train, y_train_onehot,
        validation_data=(X_val, y_val_onehot),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=2,
    )
    logger.info(
        "CNN training complete. Best val_accuracy: %.4f",
        max(history.history["val_accuracy"]),
    )
    return history
