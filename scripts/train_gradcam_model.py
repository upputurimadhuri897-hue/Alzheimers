
import os
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "gradcam_mobilenetv2.keras"

# =====================================
# 2. CONFIGURATION
# =====================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15

CLASS_NAMES = [
    "Alzheimers",
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented"
]

print("TensorFlow version:", tf.__version__)

# =====================================
# 3. LOAD MRI DATASET
# =====================================

print("\nLoading MRI images...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    str(IMAGE_DIR),
    class_names=CLASS_NAMES,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=16,
    label_mode="categorical",
    shuffle=True
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    str(IMAGE_DIR),
    class_names=CLASS_NAMES,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=16,
    label_mode="categorical",
    shuffle=False
)
print("\nClass names:", train_ds.class_names)

# =====================================
# 4. PREPROCESS IMAGES
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

val_ds = val_ds.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

# =====================================
# 5. LOAD MOBILENETV2
# =====================================

print("\nLoading MobileNetV2...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# =====================================
# 6. BUILD CLASSIFICATION MODEL
# =====================================

inputs = layers.Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(CLASS_NAMES),
    activation="softmax",
    name="alzheimer_predictions"
)(x)

model = models.Model(inputs, outputs)

# =====================================
# 7. COMPILE MODEL
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 8. CALLBACKS
# =====================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# =====================================
# 9. TRAIN MODEL
# =====================================

print("\nStarting MobileNetV2 training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint]
)

# =====================================
# 10. EVALUATE MODEL
# =====================================

print("\nEvaluating model...")

loss, accuracy = model.evaluate(val_ds)

print("\n========== MODEL RESULTS ==========")

print("Validation Loss:", round(loss, 4))
print("Validation Accuracy:", round(accuracy * 100, 2), "%")

# =====================================
# 11. SAVE MODEL
# =====================================

model.save(MODEL_PATH)

print("\nMobileNetV2 training completed!")
print("Saved model:", MODEL_PATH)
