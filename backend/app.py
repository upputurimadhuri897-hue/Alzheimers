
import os
import io
import json
import base64
import joblib
import shap
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# -----------------------------------
# PROJECT PATHS
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

SVM_PATH = os.path.join(MODEL_DIR, "svm.pkl")
PREPROCESSOR_PATH = os.path.join(
    MODEL_DIR, "clinical_preprocessor.pkl"
)
GRADCAM_MODEL_PATH = os.path.join(
    MODEL_DIR, "gradcam_mobilenetv2.keras"
)
X_TRAIN_PATH = os.path.join(
    BASE_DIR, "dataset", "features", "X_train.csv"
)

CLASS_NAMES = [
    "Alzheimers",
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented"
]


# -----------------------------------
# FLASK APP
# -----------------------------------

app = Flask(__name__)
CORS(app)


# -----------------------------------
# LOAD MODELS
# -----------------------------------

print("Loading clinical preprocessor...")
preprocessor = joblib.load(PREPROCESSOR_PATH)

print("Loading trained SVM model...")
svm_model = joblib.load(SVM_PATH)

print("Loading MRI feature extractor...")
mri_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

print("Loading separate Grad-CAM model...")
gradcam_model = tf.keras.models.load_model(
    GRADCAM_MODEL_PATH
)

print("Loading SHAP background data...")
X_train = pd.read_csv(X_TRAIN_PATH)

shap_background = X_train.sample(
    n=min(10, len(X_train)),
    random_state=42
)

feature_names = list(X_train.columns)

if len(feature_names) != svm_model.n_features_in_:
    raise ValueError(
        "SHAP training features do not match SVM model."
    )

clinical_columns = list(preprocessor.feature_names_in_)
numeric_columns = list(preprocessor.transformers_[0][2])

print("All models and explanation components loaded!")


# -----------------------------------
# MRI FEATURE EXTRACTION
# -----------------------------------

def extract_mri_features(image_file):

    image_bytes = image_file.read()

    original_image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    original_image = original_image.resize((224, 224))

    image_array = np.array(
        original_image,
        dtype=np.float32
    )

    input_array = np.expand_dims(image_array, axis=0)

    processed_array = preprocess_input(
        input_array.copy()
    )

    features = mri_model.predict(
        processed_array,
        verbose=0
    )

    return features, image_array, processed_array


# -----------------------------------
# CLINICAL FEATURE PREPROCESSING
# -----------------------------------

def extract_clinical_features(clinical_data):

    clinical_df = pd.DataFrame([
        {
            column: clinical_data.get(column)
            for column in clinical_columns
        }
    ])

    clinical_df = clinical_df.replace("", np.nan)

    for column in numeric_columns:
        clinical_df[column] = pd.to_numeric(
            clinical_df[column],
            errors="coerce"
        )

    clinical_features = preprocessor.transform(
        clinical_df
    )

    return clinical_features


# -----------------------------------
# SHAP EXPLANATION FOR FUSED SVM
# -----------------------------------

def generate_shap_explanation(
    fused_features,
    prediction,
    clinical_data
):

    input_df = pd.DataFrame(
        fused_features,
        columns=feature_names
    )

    classes = [str(c) for c in svm_model.classes_]

    target_index = classes.index(str(prediction))

    def prediction_score(data):

        data_df = pd.DataFrame(
            data,
            columns=feature_names
        )

        scores = svm_model.decision_function(data_df)

        if np.ndim(scores) == 1:
            return scores

        return scores[:, target_index]

    print("Creating SHAP explainer...")

    explainer = shap.KernelExplainer(
        prediction_score,
        shap_background
    )

    shap_values = explainer.shap_values(
        input_df,
        nsamples=50
    )

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    values = np.asarray(shap_values)

    if values.ndim == 3:
        values = values[0, :, 0]

    elif values.ndim == 2:
        values = values[0]

    if values.ndim != 1 or len(values) != len(feature_names):
        raise ValueError(
            "Unexpected SHAP explanation shape."
        )

    # -----------------------------------
    # SEPARATE MRI AND CLINICAL FEATURES
    # -----------------------------------

    mri_feature_count = int(
        mri_model.output_shape[-1]
    )

    clinical_transformed_names = list(
        preprocessor.get_feature_names_out()
    )

    expected_clinical_count = (
        len(feature_names) - mri_feature_count
    )

    if len(clinical_transformed_names) != expected_clinical_count:
        raise ValueError(
            "Clinical feature names do not match the trained SVM feature layout."
        )

    # -----------------------------------
    # OVERALL SHAP EXPLANATION
    # -----------------------------------

    explanation_df = pd.DataFrame({
        "feature": feature_names,
        "feature_value": input_df.iloc[0].values,
        "shap_value": values
    })

    explanation_df["abs_value"] = np.abs(
        explanation_df["shap_value"]
    )

    def make_result(row, feature_value=None, feature_name=None):

        value = (
            row["feature_value"]
            if feature_value is None
            else feature_value
        )

        if isinstance(value, np.generic):
            value = value.item()

        if isinstance(value, float) and not np.isfinite(value):
            value = None

        return {
            "feature": str(
                row["feature"]
                if feature_name is None
                else feature_name
            ),
            "feature_value": value,
            "shap_value": float(row["shap_value"])
        }

    overall_top = explanation_df.nlargest(
        8,
        "abs_value"
    )

    overall_results = [
        make_result(row)
        for _, row in overall_top.iterrows()
    ]

    # -----------------------------------
    # MRI SHAP CONTRIBUTIONS
    # -----------------------------------

    mri_df = explanation_df.iloc[
        :mri_feature_count
    ].copy()

    mri_top = mri_df.nlargest(
        8,
        "abs_value"
    )

    mri_results = [
        make_result(row)
        for _, row in mri_top.iterrows()
    ]

    # -----------------------------------
    # CLINICAL SHAP CONTRIBUTIONS
    # -----------------------------------

    original_columns = sorted(
        clinical_columns,
        key=len,
        reverse=True
    )

    grouped_clinical = {}

    for index, transformed_name in enumerate(
        clinical_transformed_names
    ):

        clean_name = str(transformed_name).split(
            "__",
            1
        )[-1]

        original_name = None

        for column in original_columns:

            if (
                clean_name == column
                or clean_name.startswith(column + "_")
            ):
                original_name = column
                break

        if original_name is None:
            continue

        shap_value = float(
            values[mri_feature_count + index]
        )

        if original_name not in grouped_clinical:
            grouped_clinical[original_name] = 0.0

        grouped_clinical[original_name] += shap_value

    clinical_results = []

    for original_name, shap_value in grouped_clinical.items():

        patient_value = clinical_data.get(
            original_name
        )

        if isinstance(patient_value, np.generic):
            patient_value = patient_value.item()

        if patient_value is None:
            patient_value = "Not available"

        clinical_results.append({
            "feature": original_name,
            "feature_value": patient_value,
            "shap_value": float(shap_value)
        })

    clinical_results.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    clinical_results = clinical_results[:8]

    return {
        "overall": overall_results,
        "clinical": clinical_results,
        "mri": mri_results
    }


# -----------------------------------
# GRAD-CAM FOR SEPARATE MRI MODEL
# -----------------------------------

def generate_gradcam(image_array, processed_array):

    base_model = next(
        (
            layer for layer in gradcam_model.layers
            if isinstance(layer, tf.keras.Model)
        ),
        None
    )

    if base_model is None:
        raise ValueError(
            "MobileNetV2 base model not found."
        )

    last_conv_layer = base_model.get_layer(
        "out_relu"
    )

    feature_extractor = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    base_index = gradcam_model.layers.index(
        base_model
    )

    head_input = tf.keras.Input(
        shape=base_model.output_shape[1:]
    )

    x = head_input

    for layer in gradcam_model.layers[base_index + 1:]:
        x = layer(x)

    classifier_head = tf.keras.Model(
        inputs=head_input,
        outputs=x
    )

    input_tensor = tf.convert_to_tensor(
        processed_array,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        conv_outputs, base_features = feature_extractor(
            input_tensor,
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
        raise ValueError(
            "Could not calculate Grad-CAM gradients."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (224, 224)
    ).numpy().squeeze()

    predicted_index = int(
        predicted_class.numpy()
    )

    if predicted_index >= len(CLASS_NAMES):
        raise ValueError(
            "Grad-CAM model returned an unexpected class index."
        )

    gradcam_prediction = CLASS_NAMES[
        predicted_index
    ]

    gradcam_confidence = float(
        predictions[0][predicted_index].numpy()
    ) * 100

    original = image_array.astype("uint8")

    colored_heatmap = plt.get_cmap("jet")(
        heatmap
    )[:, :, :3]

    colored_heatmap = (
        colored_heatmap * 255
    ).astype("uint8")

    overlay = (
        0.6 * original + 0.4 * colored_heatmap
    ).clip(0, 255).astype("uint8")

    output_image = Image.fromarray(
        overlay
    )

    image_buffer = io.BytesIO()

    output_image.save(
        image_buffer,
        format="PNG"
    )

    encoded_image = base64.b64encode(
        image_buffer.getvalue()
    ).decode("utf-8")

    return {
        "image": "data:image/png;base64," + encoded_image,
        "prediction": gradcam_prediction,
        "confidence": round(gradcam_confidence, 2)
    }


# -----------------------------------
# HEALTH CHECK
# -----------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Alzheimer's Prediction API is running!"
    })


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "message": "All prediction and explanation components are loaded."
    })


# -----------------------------------
# PREDICTION API
# -----------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        if "mri_image" not in request.files:
            return jsonify({
                "success": False,
                "error": "Please upload an MRI image."
            }), 400

        if "clinical_data" not in request.form:
            return jsonify({
                "success": False,
                "error": "Please provide clinical information."
            }), 400

        mri_image = request.files["mri_image"]

        clinical_data = json.loads(
            request.form["clinical_data"]
        )

        if not isinstance(clinical_data, dict):
            return jsonify({
                "success": False,
                "error": "Clinical information must be a valid object."
            }), 400

        # -----------------------------------
        # EXTRACT MRI FEATURES
        # -----------------------------------

        (
            mri_features,
            image_array,
            processed_array
        ) = extract_mri_features(
            mri_image
        )

        # -----------------------------------
        # EXTRACT CLINICAL FEATURES
        # -----------------------------------

        clinical_features = extract_clinical_features(
            clinical_data
        )

        # -----------------------------------
        # COMBINE FEATURES
        # -----------------------------------

        fused_features = np.hstack([
            mri_features,
            clinical_features
        ])

        expected_features = svm_model.n_features_in_

        if fused_features.shape[1] != expected_features:
            return jsonify({
                "success": False,
                "error": "Feature count mismatch.",
                "expected": int(expected_features),
                "received": int(fused_features.shape[1])
            }), 500

        # -----------------------------------
        # COMBINED PREDICTION
        # -----------------------------------

        fused_df = pd.DataFrame(
            fused_features,
            columns=feature_names
        )

        prediction = svm_model.predict(
            fused_df
        )[0]

        # -----------------------------------
        # SHAP EXPLANATION
        # -----------------------------------

        print("Generating SHAP explanation...")

        shap_results = generate_shap_explanation(
            fused_features,
            prediction,
            clinical_data
        )

        shap_explanation = shap_results["overall"]

        clinical_shap_explanation = shap_results["clinical"]

        mri_shap_explanation = shap_results["mri"]

        # -----------------------------------
        # GRAD-CAM EXPLANATION
        # -----------------------------------

        print("Generating MRI Grad-CAM visualization...")

        gradcam_result = generate_gradcam(
            image_array,
            processed_array
        )

        print("Prediction and explanations completed!")

        # -----------------------------------
        # API RESPONSE
        # -----------------------------------

        return jsonify({

            "success": True,

            "prediction": str(prediction),

            "message": "Your assessment has been completed.",

            # Patient's submitted clinical information
            "clinical_data": clinical_data,

            # Overall explanation
            "shap_explanation": shap_explanation,

            # Clinical explanation
            "clinical_shap_explanation": clinical_shap_explanation,

            # MRI feature explanation
            "mri_shap_explanation": mri_shap_explanation,

            # Separate MRI visualization
            "gradcam_image": gradcam_result["image"],

            # Separate MRI-only prediction
            "gradcam_prediction": gradcam_result["prediction"],

            "gradcam_confidence": gradcam_result["confidence"]
        })

    except Exception as error:

        print("Prediction error:", str(error))

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# -----------------------------------
# START SERVER
# -----------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
