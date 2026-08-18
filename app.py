import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="centered"
)


# ==========================================
# Configuration
# ==========================================

MODEL_PATH = "models/plant_disease_model.keras"
DATASET_DIR = "dataset"
IMG_SIZE = 128


# ==========================================
# Load Model
# ==========================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


# ==========================================
# Get Class Names
# ==========================================

class_names = sorted(
    [
        folder
        for folder in os.listdir(DATASET_DIR)
        if os.path.isdir(
            os.path.join(DATASET_DIR, folder)
        )
    ]
)


# ==========================================
# Prediction Function
# ==========================================

def predict_image(img):

    img = img.resize(
        (IMG_SIZE, IMG_SIZE)
    )

    img_array = np.array(img)

    if img_array.shape[-1] == 4:
        img_array = img_array[:, :, :3]

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = img_array / 255.0

    predictions = model.predict(
        img_array,
        verbose=0
    )

    predicted_index = np.argmax(
        predictions[0]
    )

    predicted_class = class_names[
        predicted_index
    ]

    confidence = (
        predictions[0][predicted_index]
        * 100
    )

    return predicted_class, confidence


# ==========================================
# User Interface
# ==========================================

st.title("🌱 Plant Disease Detection")

st.write(
    "Upload a plant leaf image to detect "
    "possible diseases using a CNN deep learning model."
)


st.divider()


uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    )

    st.image(
        image,
        caption="Uploaded Leaf Image",
        use_column_width=True
    )


    if st.button(
        "🔍 Predict Disease"
    ):

        with st.spinner(
            "Analyzing the image..."
        ):

            disease, confidence = predict_image(
                image
            )


        st.success(
            "Prediction completed!"
        )


        st.subheader(
            "🌿 Prediction Result"
        )


        st.write(
            f"**Disease / Class:** {disease}"
        )


        st.write(
            f"**Confidence:** {confidence:.2f}%"
        )


        st.progress(
            min(int(confidence), 100)
        )


st.divider()


st.caption(
    "Plant Disease Detection | "
    "CNN + Deep Learning + Computer Vision"
)