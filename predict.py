import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# ==============================
# Settings
# ==============================

MODEL_PATH = "models/plant_disease_model.keras"
DATASET_DIR = "dataset"
IMG_SIZE = 128

# ==============================
# Load Model
# ==============================

model = tf.keras.models.load_model(MODEL_PATH)

# ==============================
# Get Class Names
# ==============================

class_names = sorted(
    [
        folder
        for folder in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, folder))
    ]
)

# ==============================
# Prediction Function
# ==============================

def predict_disease(image_path):

    img = image.load_img(
        image_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = img_array / 255.0

    predictions = model.predict(img_array, verbose=0)

    predicted_index = np.argmax(predictions[0])

    predicted_class = class_names[predicted_index]

    confidence = predictions[0][predicted_index] * 100

    return predicted_class, confidence


# ==============================
# Test Prediction
# ==============================

if __name__ == "__main__":

    image_path = input(
        "Enter the path of the leaf image: "
    ).strip()

    if not os.path.exists(image_path):

        print("Image not found!")

    else:

        disease, confidence = predict_disease(
            image_path
        )

        print("\n==============================")
        print("   PLANT DISEASE PREDICTION")
        print("==============================")

        print(f"\nPrediction : {disease}")
        print(f"Confidence : {confidence:.2f}%")