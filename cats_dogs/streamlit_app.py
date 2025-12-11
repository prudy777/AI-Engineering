# streamlit_app.py
import json, numpy as np, streamlit as st
from PIL import Image
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_PATH = "saved_model/cats_dogs_mnetv2.keras"
CLASSES_PATH = "saved_model/classes.json"
IMG_SIZE = (160, 160)

@st.cache_resource
def load_artifacts():
    model = keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH) as f:
        class_names = json.load(f)
    return model, class_names

st.title("🐱🐶 Cats vs Dogs Classifier")
model, class_names = load_artifacts()

file = st.file_uploader("Upload a cat or dog image", type=["jpg","jpeg","png"])
if file:
    img = Image.open(file).convert("RGB").resize(IMG_SIZE)
    st.image(img, caption="Your image", use_column_width=True)

    arr = np.array(img, dtype=np.float32)[None, ...]
    arr = preprocess_input(arr)
    prob = model.predict(arr)[0][0]
    pred = class_names[int(prob > 0.5)]
    st.markdown(f"### Prediction: **{pred}**")
    st.write(f"Confidence: `{prob:.3f}`")
