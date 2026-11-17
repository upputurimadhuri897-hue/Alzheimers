
import React from "react";
import {
  Brain,
  Activity,
  Image,
  Info,
  HeartPulse,
  Stethoscope,
  CheckCircle,
  AlertCircle
} from "lucide-react";

function PredictionResult({ result }) {
  if (!result) return null;

  const prediction = String(
    result.prediction || ""
  ).toLowerCase().replace(/[\s-]+/g, "_");

  const isAlzheimer = prediction.includes("alzheimer");
  const isMild = prediction.includes("mild_demented");
  const isModerate = prediction.includes("moderate_demented");
  const isNonDemented = prediction.includes("non_demented");

  const displayPrediction = isAlzheimer
    ? "Alzheimer's Disease"
    : isMild
    ? "Mild Demented"
    : isModerate
    ? "Moderate Demented"
    : isNonDemented
    ? "Non-Demented"
    : String(result.prediction || "Result unavailable")
        .replace(/_/g, " ");

  const recommendations = {
    alzheimer: {
      title: "Your assessment indicates Alzheimer's-related patterns.",
      message:
        "Please consult a qualified neurologist for a detailed medical evaluation and appropriate treatment guidance. Early professional attention can help you understand available care options.",
      type: "warning"
    },
    mild: {
      title: "Your assessment indicates patterns associated with the mild dementia category.",
      message:
        "We recommend consulting a neurologist for further evaluation and guidance. Discuss these findings with a healthcare professional to understand the next steps in care.",
      type: "warning"
    },
    moderate: {
      title: "Your assessment indicates patterns associated with the moderate dementia category.",
      message:
        "Please seek a medical evaluation from a qualified neurologist. Professional guidance can help determine suitable care, support and treatment options.",
      type: "warning"
    },
    normal: {
      title: "Your assessment indicates a non-demented classification.",
      message:
        "That's encouraging! Continue taking care of your brain health, maintain healthy daily habits and consult a doctor if you experience memory or cognitive concerns. Thank you for using our assessment system!",
      type: "success"
    }
  };

  const recommendation = isAlzheimer
    ? recommendations.alzheimer
    : isMild
    ? recommendations.mild
    : isModerate
    ? recommendations.moderate
    : isNonDemented
    ? recommendations.normal
    : {
        title: "Your assessment result is available.",
        message:
          "Please discuss this result with a qualified healthcare professional for further interpretation.",
        type: "warning"
      };

  // Read submitted clinical values where available.
  const clinicalData =
    result.clinical_data ||
    result.clinical_inputs ||
    result.clinical_features ||
    {};

  // Also support the existing SHAP response structure.
  const shapFeatures =
    result.clinical_shap_explanation || [];

  const values = { ...clinicalData };

  shapFeatures.forEach((item) => {
    const feature = String(item.feature || "")
      .replace(/^(num__|cat__)/, "");

    const knownFields = [
      "mmse_score",
      "cdr_score",
      "bmi",
      "systolic_bp",
      "diastolic_bp",
      "heart_rate",
      "memory_complaints",
      "confusion",
      "sleep_quality",
      "depression",
      "hypertension",
      "diabetes",
      "hyperlipidemia"
    ];

    const key = knownFields.find(
      (field) =>
        feature === field ||
        feature.startsWith(field + "_")
    );

    if (key && values[key] === undefined) {
      values[key] =
        item.feature_value !== undefined
          ? item.feature_value
          : feature === key
          ? undefined
          : feature.slice(key.length + 1);
    }
  });

  const numeric = (value) => {
    if (value === undefined || value === null || value === "") {
      return null;
    }

    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  };

  const isYes = (value) =>
    ["yes", "true", "1"].includes(
      String(value ?? "").toLowerCase()
    );

  const clinicalInsights = [];

  const mmse = numeric(values.mmse_score);
  if (mmse !== null && mmse < 24) {
    clinicalInsights.push({
      title: "Memory and Thinking Assessment",
      message:
        "The submitted cognitive screening score is below 24. This may indicate difficulties with some thinking or memory tasks and should be discussed with a healthcare professional."
    });
  }

  const cdr = numeric(values.cdr_score);
  if (cdr !== null && cdr > 0) {
    clinicalInsights.push({
      title: "Cognitive Assessment",
      message:
        "The submitted cognitive assessment rating is above zero. This may indicate reported cognitive or functional difficulties and deserves professional interpretation."
    });
  }

  const bmi = numeric(values.bmi);
  if (bmi !== null && bmi >= 25) {
    clinicalInsights.push({
      title: "Body Mass Index",
      message:
        "The submitted BMI is in the standard adult overweight range. Consider discussing overall health and lifestyle with a healthcare professional."
    });
  }

  const systolic = numeric(values.systolic_bp);
  const diastolic = numeric(values.diastolic_bp);

  if (
    (systolic !== null && systolic >= 130) ||
    (diastolic !== null && diastolic >= 80)
  ) {
    clinicalInsights.push({
      title: "Blood Pressure",
      message:
        "The submitted blood pressure reading is above the usual optimal adult range. Blood pressure should be checked and interpreted by a healthcare professional."
    });
  }

  const heartRate = numeric(values.heart_rate);
  if (heartRate !== null && (heartRate < 60 || heartRate > 100)) {
    clinicalInsights.push({
      title: "Heart Rate",
      message:
        "The submitted heart rate is outside the usual resting adult range. Activity, medication and other factors can affect this reading, so professional interpretation is important."
    });
  }

  if (isYes(values.memory_complaints)) {
    clinicalInsights.push({
      title: "Memory-related Concerns",
      message:
        "Memory difficulties have been reported. These concerns should be discussed with a healthcare professional, especially if they affect daily activities."
    });
  }

  if (isYes(values.confusion)) {
    clinicalInsights.push({
      title: "Confusion",
      message:
        "Confusion has been reported. A healthcare professional can help assess its possible causes and significance."
    });
  }

  if (isYes(values.diabetes)) {
    clinicalInsights.push({
      title: "Diabetes History",
      message:
        "A history of diabetes was reported. Keeping blood sugar levels under appropriate medical care is important for overall health."
    });
  }

  if (isYes(values.hypertension)) {
    clinicalInsights.push({
      title: "High Blood Pressure History",
      message:
        "A history of high blood pressure was reported. Regular monitoring and appropriate medical care are important."
    });
  }

  const uniqueInsights = clinicalInsights.filter(
    (item, index, array) =>
      array.findIndex(
        (other) => other.title === item.title
      ) === index
  );

  return (
    <div className="result-panel">

      {/* FINAL PREDICTION */}
      <div className="panel-title">
        <Brain size={25} />
        <div>
          <h3>Prediction Results</h3>
          <p>Overall assessment based on submitted information</p>
        </div>
      </div>

      <div className="result-content">
        <Activity size={35} />
        <h2>{displayPrediction}</h2>
        <p>
          {result.message ||
            "Your assessment has been completed."}
        </p>
      </div>

      {/* CLINICAL ASSESSMENT */}
      <div className="explanation-section">
        <div className="panel-title">
          <HeartPulse size={24} />
          <div>
            <h3>Clinical Assessment Insights</h3>
            <p>Important observations from your health information</p>
          </div>
        </div>

        {uniqueInsights.length > 0 ? (
          <div className="shap-list">
            {uniqueInsights.map((item, index) => (
              <div className="shap-item" key={index}>
                <AlertCircle size={20} />
                <div>
                  <strong>{item.title}</strong>
                  <p>{item.message}</p>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="explanation-note">
            <Info size={19} />
            <p>
              No notable out-of-range findings were identified
              among the supported measurements available to
              this section. This does not mean that all health
              measures are normal.
            </p>
          </div>
        )}
      </div>

      {/* MRI IMAGE HIGHLIGHTS */}
      <div className="explanation-section">
        <div className="panel-title">
          <Image size={24} />
          <div>
            <h3>MRI Image Highlights</h3>
            <p>Visual explanation of your uploaded brain scan</p>
          </div>
        </div>

        {result.gradcam_image ? (
          <div className="gradcam-container">
            <img
              src={result.gradcam_image}
              alt="Highlighted MRI image"
              className="gradcam-image"
            />

            <p>
              The highlighted areas show which parts of
              the MRI image received greater attention
              during image assessment.
            </p>

            <h4>Understanding the Colours</h4>

            <div className="shap-list">
              <div className="shap-item">
                <span className="heatmap-dot red" />
                <div>
                  <strong>Red / Orange</strong>
                  <p>Areas of greater attention.</p>
                </div>
              </div>

              <div className="shap-item">
                <span className="heatmap-dot yellow" />
                <div>
                  <strong>Yellow</strong>
                  <p>Areas of relatively strong attention.</p>
                </div>
              </div>

              <div className="shap-item">
                <span className="heatmap-dot green" />
                <div>
                  <strong>Green</strong>
                  <p>Areas of moderate attention.</p>
                </div>
              </div>

              <div className="shap-item">
                <span className="heatmap-dot blue" />
                <div>
                  <strong>Blue</strong>
                  <p>Areas of lower attention.</p>
                </div>
              </div>
            </div>

                        <p className="small-note">
              Colour meanings apply when the displayed heatmap
              uses the blue-to-red colour scale. These areas
              represent relative image attention, not confirmed
              brain damage or disease severity.
            </p>
          </div>
        ) : (
          <p>
            MRI visual explanation is not available for this
            assessment.
          </p>
        )}
      </div>

      {/* SIMPLE RESULT EXPLANATION */}
      <div className="explanation-section">
        <h3>How to Understand Your Result</h3>
        <p>
          Your result is based on both the uploaded MRI image
          and the clinical information you provided. The
          assessment considers patterns in the brain image
          together with relevant health information to
          generate your Health Condition.
        </p>
      </div>

      {/* PERSONALIZED RECOMMENDATION */}
      <div className={`disclaimer ${recommendation.type}`}>
        <div className="panel-title">
          {recommendation.type === "success" ? (
            <CheckCircle size={24} />
          ) : (
            <Stethoscope size={24} />
          )}
          <div>
            <h3>{recommendation.title}</h3>
          </div>
        </div>

        <p>{recommendation.message}</p>
      </div>

      {/* COMMON MEDICAL NOTE */}
      <div className="explanation-note">
        <Info size={19} />
        <p>
          We recommend consulting a qualified neurologist for a comprehensive evaluation and appropriate treatment guidance. Please follow your healthcare professional's advice, take the necessary steps to support your brain health, and take good care of yourself.
        </p>
      </div>

    </div>
  );
}

export default PredictionResult;
