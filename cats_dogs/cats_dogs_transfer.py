# cats_dogs_transfer_finetune.py
import os, json, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


# ---- paths & params ----
data_dir = "/Users/progressive/Downloads/AI Engineering/cats_dogs"  # <--- change if needed
img_size = (160, 160)
batch_size = 32
epochs_frozen = 5
epochs_finetune = 10

# ---- datasets ----
train_ds = keras.utils.image_dataset_from_directory(
    os.path.join(data_dir, "train"), image_size=img_size,
    batch_size=batch_size, shuffle=True)
val_ds = keras.utils.image_dataset_from_directory(
    os.path.join(data_dir, "val"), image_size=img_size,
    batch_size=batch_size, shuffle=False)

class_names = train_ds.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# ---- build model (frozen feature extractor) ----
base = MobileNetV2(input_shape=img_size+(3,), include_top=False, weights="imagenet")
base.trainable = False  # freeze
model = keras.Sequential([
    layers.Rescaling(scale=1./127.5, offset=-1.0),   # official preprocessing
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer=keras.optimizers.Adam(5e-4),
              loss="binary_crossentropy", metrics=["accuracy"])

# ---- train (frozen) ----
hist1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_frozen)

# ---- unfreeze top layers and fine-tune ----
# unfreeze last ~30 layers of base model (but keep BatchNorm frozen for stability)
base.trainable = True
fine_tune_at = len(base.layers) - 30
for i, layer in enumerate(base.layers):
    if i < fine_tune_at or isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = True

model.compile(optimizer=keras.optimizers.Adam(1e-5),  # lower LR for fine-tuning
              loss="binary_crossentropy", metrics=["accuracy"])

hist2 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_finetune)

# ---- plot training curves ----
plt.figure(figsize=(8,4))
plt.plot(hist1.history["accuracy"] + hist2.history["accuracy"], label="train_acc")
plt.plot(hist1.history["val_accuracy"] + hist2.history["val_accuracy"], label="val_acc")
plt.legend(); plt.title("Transfer Learning + Fine-tune"); plt.xlabel("epoch"); plt.ylabel("acc"); plt.show()

# ---- evaluate: confusion matrix + misclassified ----
# collect y_true and images from val_ds
val_images, val_labels = [], []
for x, y in val_ds.unbatch():
    val_images.append(x.numpy())
    val_labels.append(int(y.numpy()))
val_images = np.stack(val_images, axis=0)
y_true = np.array(val_labels)

# predict
y_prob = model.predict(val_images, batch_size=32).ravel()
y_pred = (y_prob > 0.5).astype(int)

print("\nClassification report:\n", classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix"); plt.show()

# show some misclassified images
mis_idx = np.where(y_true != y_pred)[0]
num_show = min(12, len(mis_idx))
if num_show > 0:
    cols = 4; rows = int(np.ceil(num_show/cols))
    plt.figure(figsize=(3*cols, 3*rows))
    for i, idx in enumerate(mis_idx[:num_show]):
        plt.subplot(rows, cols, i+1)
        plt.imshow(val_images[idx].astype("uint8"))
        plt.title(f"T:{class_names[y_true[idx]]} / P:{class_names[y_pred[idx]]}")
        plt.axis("off")
    plt.suptitle("Misclassified examples", fontsize=14)
    plt.tight_layout(); plt.show()
else:
    print("No misclassifications to show. 🎉")

# ---- save model + classes ----
os.makedirs("saved_model", exist_ok=True)
model_path = "saved_model/cats_dogs_mnetv2.keras"
classes_path = "saved_model/classes.json"
model.save(model_path)
with open(classes_path, "w") as f:
    json.dump(class_names, f)
print(f"Saved model to {model_path}")
print(f"Saved class names to {classes_path}")
