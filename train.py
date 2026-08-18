import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ==============================
# 1. Project Settings
# ==============================

DATASET_DIR = "dataset"
MODEL_DIR = "models"
PLOT_DIR = "plots"

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 10

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ==============================
# 2. Load and Preprocess Dataset
# ==============================

datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

train_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

validation_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# ==============================
# 3. Build CNN Model
# ==============================

model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(
        train_data.num_classes,
        activation="softmax"
    )
])

# ==============================
# 4. Compile Model
# ==============================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==============================
# 5. Train Model
# ==============================

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS
)

# ==============================
# 6. Save Model
# ==============================

model_path = os.path.join(
    MODEL_DIR,
    "plant_disease_model.keras"
)

model.save(model_path)

print("\nModel saved successfully!")
print(f"Location: {model_path}")

# ==============================
# 7. Plot Accuracy
# ==============================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Plant Disease Detection - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

accuracy_path = os.path.join(
    PLOT_DIR,
    "accuracy.png"
)

plt.savefig(accuracy_path)
plt.close()

# ==============================
# 8. Plot Loss
# ==============================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Plant Disease Detection - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

loss_path = os.path.join(
    PLOT_DIR,
    "loss.png"
)

plt.savefig(loss_path)
plt.close()

print(f"Accuracy graph saved: {accuracy_path}")
print(f"Loss graph saved: {loss_path}")

# ==============================
# 9. Print Class Names
# ==============================

print("\nDetected Classes:")

for class_name, class_index in train_data.class_indices.items():
    print(f"{class_index}: {class_name}")

print("\nTraining completed successfully!")