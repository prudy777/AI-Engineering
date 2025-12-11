# src/pipelines/classifier_train.py
from __future__ import annotations
from src.utils.paths import cfg_get

from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.utils.paths import ensure_dir, path_from_cfg
from src.utils.io import write_json
from src.runtime.preprocess import IMAGENET_MEAN, IMAGENET_STD

AUTOTUNE = tf.data.AUTOTUNE

def imagenet_norm(im: tf.Tensor) -> tf.Tensor:
    """Normalize image to ImageNet mean/std."""
    return (tf.cast(im, tf.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

# ---------- backbone + head ----------

def build_backbone(name: str, input_size: int) -> keras.Model:
    """
    Build an ImageNet-pretrained backbone without the classification head.

    name: "efficientnet_b0" or "mobilenet_v2"
    """
    input_shape = (input_size, input_size, 3)

    name = name.lower()
    if name == "efficientnet_b0":
        base = keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    elif name == "mobilenet_v2":
        base = keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    else:
        raise ValueError(f"Unsupported backbone: {name}")

    base.trainable = False  # frozen at first
    return base


def attach_head(backbone: keras.Model, n_classes: int, dropout: float = 0.2) -> keras.Model:
    """
    Attach a small classification head:
      GAP -> Dropout -> Dense(n_classes, softmax)
    """
    inputs = backbone.input

    # ImageNet-style normalization in the model (using constants from preprocess.py)
    x = layers.Lambda(
        imagenet_norm,                 # use named function
        name="imagenet_norm",
        output_shape=lambda s: s,      # output shape = input shape
    )(inputs)

    x = backbone(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    if dropout > 0:
        x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="img_classifier")
    return model


def compile_model(model: keras.Model, lr: float = 1e-3) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


# ---------- datasets ----------

def make_datasets(
    train_dir: Path,
    val_dir: Path,
    image_size: int,
    batch_size: int = 32,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    """
    Build train/val datasets from folder structure:

    train_dir/class_x/*.jpg
    train_dir/class_y/*.jpg
    val_dir/class_x/*.jpg
    val_dir/class_y/*.jpg

    Returns (train_ds, val_ds, class_names).
    """
    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=True,
    )

    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="int",
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=False,
    )

    class_names = train_ds.class_names

    # Basic augmentations (can be extended later)
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    def augment(images, labels):
        return data_augmentation(images), labels

    train_ds = train_ds.map(augment, num_parallel_calls=AUTOTUNE)

    # Prefetch to improve throughput
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names


# ---------- training phases ----------

def train_freeze_head(
    model: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int = 5,
) -> keras.callbacks.History:
    """
    Train only the classification head while the backbone stays frozen.
    """
    compile_model(model, lr=1e-3)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=2,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )
    return history


def fine_tune(
    model: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    unfreeze_from: int = -30,
    epochs: int = 5,
    lr: float = 1e-4,
) -> keras.callbacks.History:
    """
    Fine-tune the top of the backbone with a small learning rate.

    unfreeze_from: index in model.layers where we start unfreezing
                   (negative means 'from the end').
    """
    # Unfreeze top layers of the backbone
    for layer in model.layers[unfreeze_from:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    compile_model(model, lr=lr)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=2,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )
    return history


# ---------- saving ----------

def save_bundle(
    model: keras.Model,
    labels: List[str],
    out_dir: Path | None = None,
) -> None:
    """
    Save the trained model weights + labels.json.

    We ONLY save weights and rebuild the model architecture at inference time.
    This avoids all the Lambda deserialization issues in Keras 3.
    """
    if out_dir is None:
        # Use paths from the config directly
        model_path = path_from_cfg("paths.classifier_model")
        labels_path = path_from_cfg("paths.labels_path")
        out_dir = model_path.parent
    else:
        out_dir = Path(out_dir)
        model_path = out_dir / "model.h5"
        labels_path = out_dir / "labels.json"

    ensure_dir(out_dir)

    # Save ONLY weights at model_path (path string from config is fine)
    model.save_weights(model_path)
    write_json(labels_path, labels)

# ---------- convenience main ----------

def train_from_folders(
    backbone_name: str = "efficientnet_b0",
    image_size: int | None = None,
    batch_size: int = 32,
    freeze_epochs: int = 5,
    fine_tune_epochs: int = 5,
) -> None:
    """
    End-to-end helper:
      - loads data from data/train and data/val
      - builds + trains model (frozen head, then fine-tune)
      - saves model + labels bundle.
    """
    from pathlib import Path

    if image_size is None:
        image_size = int(cfg_get("runtime.img_size_classifier", 224))

    project_root = Path(__file__).resolve().parents[2]
    train_dir = project_root / "data" / "train"
    val_dir = project_root / "data" / "val"

    train_ds, val_ds, class_names = make_datasets(
        train_dir=train_dir,
        val_dir=val_dir,
        image_size=image_size,
        batch_size=batch_size,
    )

    n_classes = len(class_names)
    backbone = build_backbone(backbone_name, input_size=image_size)
    model = attach_head(backbone, n_classes=n_classes, dropout=0.2)

    print(">>> Phase 1: training head with frozen backbone")
    train_freeze_head(model, train_ds, val_ds, epochs=freeze_epochs)

    print(">>> Phase 2: fine-tuning top backbone layers")
    fine_tune(model, train_ds, val_ds, unfreeze_from=-40, epochs=fine_tune_epochs, lr=1e-4)

    save_bundle(model, class_names)
    print("Model + labels saved.")

if __name__ == "__main__":
    train_from_folders(
        backbone_name="efficientnet_b0",
        image_size=224,
        batch_size=16,
        freeze_epochs=3,
        fine_tune_epochs=3,
    )