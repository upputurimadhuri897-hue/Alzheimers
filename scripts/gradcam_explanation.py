
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. Load trained model
MODEL_PATH = "models/gradcam_mobilenetv2.keras"
IMAGE_PATH = "dataset/processed/Alzheimers/Alzheimers_00001.jpg"

class_names = [
    "Alzheimers",
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented"
]

model = tf.keras.models.load_model(MODEL_PATH)

# 2. Find MobileNetV2 base model
base_model = next(
    (layer for layer in model.layers
     if isinstance(layer, tf.keras.Model)),
    None
)

if base_model is None:
    raise ValueError("MobileNetV2 base model not found.")

# 3. Find last convolutional layer
last_conv_layer = base_model.get_layer("out_relu")

# 4. Create feature extractor
feature_extractor = tf.keras.Model(
    inputs=base_model.inputs,
    outputs=[
        last_conv_layer.output,
        base_model.output
    ]
)

# 5. Build classification head separately
base_index = model.layers.index(base_model)

head_input = tf.keras.Input(
    shape=base_model.output_shape[1:]
)

x = head_input

for layer in model.layers[base_index + 1:]:
    x = layer(x)

classifier_head = tf.keras.Model(
    inputs=head_input,
    outputs=x
)

# 6. Load MRI image
img = image.load_img(
    IMAGE_PATH,
    target_size=(224, 224)
)

img_array = image.img_to_array(img)
input_array = np.expand_dims(img_array, axis=0)
input_array = preprocess_input(input_array)

# 7. Generate Grad-CAM
with tf.GradientTape() as tape:

    conv_outputs, base_features = feature_extractor(
        input_array,
        training=False
    )

    tape.watch(conv_outputs)

    predictions = classifier_head(
        base_features,
        training=False
    )

    predicted_class = tf.argmax(
        predictions[0]
    )

    class_score = predictions[:, predicted_class]

gradients = tape.gradient(
    class_score,
    conv_outputs
)

if gradients is None:
    raise ValueError("Gradients are None. Please share model summary.")

# 8. Calculate heatmap
weights = tf.reduce_mean(
    gradients,
    axis=(0, 1, 2)
)

conv_outputs = conv_outputs[0]

heatmap = tf.reduce_sum(
    conv_outputs * weights,
    axis=-1
)

heatmap = tf.maximum(heatmap, 0)

heatmap = heatmap / (
    tf.reduce_max(heatmap) + 1e-8
)

heatmap = tf.image.resize(
    heatmap[..., tf.newaxis],
    (224, 224)
).numpy().squeeze()

# 9. Prediction result
predicted_index = int(predicted_class.numpy())
confidence = float(predictions[0][predicted_index]) * 100

print("\n========== GRAD-CAM RESULTS ==========")
print("Predicted Class:", class_names[predicted_index])
print(f"Confidence: {confidence:.2f}%")

# 10. Create visualization
original = image.img_to_array(img).astype("uint8")

colored_heatmap = plt.get_cmap("jet")(heatmap)[:, :, :3]
colored_heatmap = (colored_heatmap * 255).astype("uint8")

overlay = (
    0.6 * original + 0.4 * colored_heatmap
).astype("uint8")

# 11. Save output
os.makedirs("xai_results/gradcam", exist_ok=True)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(original)
plt.title("Original MRI")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(heatmap, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    "xai_results/gradcam/gradcam_result.png",
    dpi=300
)

plt.show()

print("\nGrad-CAM visualization saved successfully!")
