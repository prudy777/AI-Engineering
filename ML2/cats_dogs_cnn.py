import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

data_dir = "/Users/progressive/Downloads/AI Engineering/cats_dogs"
image_size = (180, 180)
batch_size = 32

train_dir = os.path.join(data_dir, "train")
val_dir = os.path.join(data_dir, "val")

train_ds =  tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=True,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False,
)

class_names = train_ds.class_names
print('class_names: ', class_names)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size= AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size= AUTOTUNE)

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.5),
    layers.RandomZoom(1)
], name = "data_augmentation"
)

model = keras.Sequential([
    layers.Input(shape=image_size + (3,)),
    data_augmentation,
    layers.Rescaling(1.0/255),
    layers.Conv2D(32, (3, 3),activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.25),
    layers.Dense(1, activation="sigmoid")
],
    name = "cats_dogs_cnn"
)
model.summary()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

epochs = 10

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
)

plt.figure(figsize=(8, 4))
plt.plot(history.history["accuracy"], label="train_acc")       # accuracy per epoch on train
plt.plot(history.history["val_accuracy"], label="val_acc")     # accuracy per epoch on val
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Cats vs Dogs – Accuracy")
plt.show()


from tensorflow.keras.preprocessing import image

def predict_image(path):
    img = image.load_img(path, target_size= image_size)
    img_arr = image.img_to_array(img)
    img_arr = np.expand_dims(img_arr, axis=0)
    probs = model.predict(img_arr)[0][0]
    preds_idx = int(probs > 0.5)
    pred_class = class_names[preds_idx]
    print(f"Predicted class is {pred_class} (probability is {probs})")
    plt.imshow(img)
    plt.title(f"Pred: {pred_class} ({probs:.2f})")
    plt.axis("off")
    plt.show()

predict_image("/Users/progressive/Downloads/AI Engineering/cats_dogs/train/dogs/img_3.png")


