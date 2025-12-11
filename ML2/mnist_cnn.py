import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

(x_train,y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Train images: ", y_train.shape)
print("Test labels:",x_train.shape)
print("Train images:",y_test.shape)
print("Test labels:",x_test.shape)

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

print("New Train Shape: ", x_train.shape)
print("New Test Shape: ", x_test.shape)

model = keras.Sequential([
    keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(pool_size=(2, 2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(pool_size=(2, 2)),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

print("\n Model Summary:")
print(model.summary())

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    verbose=1,
    validation_split=0.1
)

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print("\nTest accuracy:", test_acc)


# 1. Pick one test digit to inspect
index = 0  # you can change this to see other digits
test_image = x_test[index]          # shape: (28,28,1)
test_label = y_test[index]

print("True label:", test_label)

import matplotlib.pyplot as plt

plt.imshow(test_image.squeeze(), cmap="gray")
plt.title(f"Original test image (label = {test_label})")
plt.axis("off")
plt.show()


# 2. Build a new model that outputs the first conv layer's activations
first_conv_layer = model.layers[0]  # this is your Conv2D(32, (3,3), ...)
feature_model = keras.Model(
    inputs=model.layers[0].input,
    outputs=first_conv_layer.output
)

# 3. Prepare image batch (model expects batches)
test_image_batch = np.expand_dims(test_image, axis=0)  # shape: (1, 28, 28, 1)

# 4. Get the activations (feature maps)
feature_maps = feature_model.predict(test_image_batch)  # shape: (1, h, w, 32)
print("Feature maps shape:", feature_maps.shape)


# 5. Remove batch dimension
feature_maps = feature_maps[0]  # now shape: (h, w, 32)

num_filters = feature_maps.shape[-1]
cols = 8
rows = num_filters // cols

plt.figure(figsize=(12, 6))
for i in range(num_filters):
    plt.subplot(rows, cols, i + 1)
    plt.imshow(feature_maps[:, :, i], cmap="viridis")
    plt.axis("off")
    plt.title(f"{i}", fontsize=8)

plt.suptitle("First Conv Layer Feature Maps", fontsize=14)
plt.tight_layout()
plt.show()


from tensorflow.keras import Model

# 2. Prepare image batch (model expects batches)
test_image_batch = np.expand_dims(test_image, axis=0)  # shape: (1, 28, 28, 1)

# 3. Find all Conv2D layers in the model
conv_layers = [layer for layer in model.layers if isinstance(layer, layers.Conv2D)]
print("Conv layers:", [layer.name for layer in conv_layers])

# 4. Loop over conv layers and visualize their feature maps
for conv_layer in conv_layers:
    print(f"\n=== Visualizing layer: {conv_layer.name} ===")

    # Build a model that outputs this layer’s activations
    feature_model = Model(
        inputs=model.layers[0].input,          # we have an explicit Input layer above
        outputs=conv_layer.output
    )

    # Get the activations (feature maps)
    feature_maps = feature_model.predict(test_image_batch)   # shape: (1, h, w, channels)
    print("Feature maps shape:", feature_maps.shape)

    # Remove batch dimension
    feature_maps = feature_maps[0]   # shape: (h, w, channels)

    num_filters = feature_maps.shape[-1]
    cols = 8
    rows = int(np.ceil(num_filters / cols))

    plt.figure(figsize=(2 * cols, 2 * rows))
    for i in range(num_filters):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(feature_maps[:, :, i], cmap="viridis")
        plt.axis("off")
        plt.title(f"{i}", fontsize=6)

    plt.suptitle(f"Feature Maps – {conv_layer.name}", fontsize=14)
    plt.tight_layout()
    plt.show()
