# cli_predict.py
import sys, json, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image

MODEL_PATH = "saved_model/cats_dogs_mnetv2.keras"
CLASSES_PATH = "saved_model/classes.json"
IMG_SIZE = (160, 160)

def main():
    if len(sys.argv) != 2:
        print("Usage: python cli_predict.py /path/to/image.jpg")
        sys.exit(1)

    img_path = sys.argv[1]
    model = keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH) as f:
        class_names = json.load(f)

    img = image.load_img(img_path, target_size=IMG_SIZE)
    arr = image.img_to_array(img)[None, ...]
    arr = preprocess_input(arr)
    prob = model.predict(arr)[0][0]
    pred = class_names[int(prob > 0.5)]
    print(f"Predicted: {pred} (prob={prob:.3f})")

if __name__ == "__main__":
    main()
