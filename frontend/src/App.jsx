import React, { useEffect, useRef, useState } from "react";
import Navbar from "./components/navbar.jsx";
import PredictionResult from "./components/predictionresult";

import {
  User,
  Brain,
  Upload,
  ShieldCheck,
  Image as ImageIcon
} from "lucide-react";

import "./App.css";
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:5000";
// Initial clinical information
const initialClinical = {
  patient_id: "",
  age: "",
  education_years: "",
  bmi: "",
  systolic_bp: "",
  diastolic_bp: "",
  heart_rate: "",
  mmse_score: "",
  cdr_score: "",
  functional_assessment: "",
  sex: "",
  marital_status: "",
  ethnicity: "",
  handedness: "",
  family_history: "",
  hypertension: "",
  diabetes: "",
  hyperlipidemia: "",
  smoking_status: "",
  alcohol_use: "",
  memory_complaints: "",
  confusion: "",
  depression: "",
  sleep_quality: ""
};

// Numeric fields
const numericFields = [
  "age",
  "education_years",
  "bmi",
  "systolic_bp",
  "diastolic_bp",
  "heart_rate",
  "mmse_score",
  "cdr_score",
  "functional_assessment"
];

// Clinical form fields
const fieldGroups = [
  {
    title: "Personal Information",
    fields: [
      {
        name: "age",
        label: "Age",
        step: "1",
        placeholder: "Enter age",
        description: "Patient's age in years."
      },
      {
        name: "sex",
        label: "Gender",
        options: ["Female", "Male", "Others"]
      },
      {
        name: "education_years",
        label: "Years of Education",
        step: "1",
        placeholder: "Enter years"
      },
      {
        name: "marital_status",
        label: "Marital Status",
        options: ["Divorced", "Married", "Single", "Widowed"]
      },
      {
        name: "ethnicity",
        label: "Ethnicity",
        options: ["Asian", "Black", "Other", "White"]
      },
      {
        name: "handedness",
        label: "Hand Preference",
        options: ["Ambidextrous", "Left", "Right"]
      }
    ]
  },
  {
    title: "Medical History",
    fields: [
      {
        name: "bmi",
        label: "Body Mass Index (BMI)",
        step: "any",
        placeholder: "e.g. 24.5",
        description: "A measure calculated using height and weight."
      },
      {
        name: "systolic_bp",
        label: "Systolic Blood Pressure",
        step: "1",
        placeholder: "e.g. 120"
      },
      {
        name: "diastolic_bp",
        label: "Diastolic Blood Pressure",
        step: "1",
        placeholder: "e.g. 80"
      },
      {
        name: "heart_rate",
        label: "Heart Rate (BPM)",
        step: "1",
        placeholder: "e.g. 72"
      },
      {
        name: "family_history",
        label: "Family History of Alzheimer's",
        options: ["No", "Yes"]
      },
      {
        name: "hypertension",
        label: "High Blood Pressure",
        options: ["No", "Yes"]
      },
      {
        name: "diabetes",
        label: "Diabetes History",
        options: ["No", "Yes"]
      },
      {
        name: "hyperlipidemia",
        label: "High Cholesterol",
        options: ["No", "Yes"]
      },
      {
        name: "smoking_status",
        label: "Smoking History",
        options: [ "Regular", "Never","Occasional"]
      },
      {
        name: "alcohol_use",
        label: "Alcohol Consumption",
        options: ["Occasional", "Regular","Never"]
      }
    ]
  },
  {
    title: "Memory and Cognitive Assessment",
    fields: [
      {
        name: "mmse_score",
        label: "Memory and Thinking Test Score (MMSE)",
        step: "any",
        placeholder: "Enter score from 0 to 30",
        description: "A cognitive screening score ranging from 0 to 30."
      },
      {
        name: "cdr_score",
        label: "Clinical Dementia Rating (CDR)",
        step: "any",
        placeholder: "e.g. 0, 0.5, 1, 2 or 3"
      },
      {
        name: "functional_assessment",
        label: "Daily Functioning Assessment",
        step: "any",
        placeholder: "Enter assessment score"
      },
      {
        name: "memory_complaints",
        label: "Memory Problems Reported",
        options: ["No", "Yes"]
      },
      {
        name: "confusion",
        label: "Confusion Reported",
        options: ["No", "Yes"]
      },
      {
        name: "depression",
        label: "Depression History",
        options: ["No", "Yes"]
      },
      {
        name: "sleep_quality",
        label: "Sleep Quality",
        options: ["Fair", "Good", "Poor"]
      }
    ]
  }
];

function App() {
  const [clinical, setClinical] = useState(initialClinical);
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const fileInputRef = useRef(null);

  // Release preview URL when it changes or component unmounts
  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  // Handle clinical form changes
  const handleClinicalChange = (event) => {
    const { name, value } = event.target;

    setClinical((previous) => ({
      ...previous,
      [name]: value
    }));

    setError("");
  };

  // Handle MRI image upload
  const handleImageChange = (event) => {
    const selectedImage = event.target.files?.[0];

    if (!selectedImage) return;

    if (!selectedImage.type.startsWith("image/")) {
      setError("Please upload a valid MRI image.");
      event.target.value = "";
      return;
    }

    if (selectedImage.size > 10 * 1024 * 1024) {
      setError("Image size must be less than 10 MB.");
      event.target.value = "";
      return;
    }

    setImage(selectedImage);
    setPreview(URL.createObjectURL(selectedImage));
    setResult(null);
    setError("");
  };

  // Remove uploaded MRI image
  const removeImage = () => {
    setImage(null);
    setPreview("");
    setResult(null);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  // Render individual clinical field
  const renderField = (field) => (
    <div className="form-group" key={field.name}>
      <label htmlFor={field.name}>{field.label}</label>

      {field.options ? (
        <select
          id={field.name}
          name={field.name}
          value={clinical[field.name]}
          onChange={handleClinicalChange}
          required
        >
          <option value="">Select {field.label}</option>

          {field.options.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      ) : (
        <input
          id={field.name}
          name={field.name}
          type="number"
          min="0"
          step={field.step}
          placeholder={field.placeholder}
          value={clinical[field.name]}
          onChange={handleClinicalChange}
          required
        />
      )}

      {field.description && (
        <small className="field-description">
          {field.description}
        </small>
      )}
    </div>
  );

  // Validate clinical information
  const validateClinical = () => {
    for (const field of fieldGroups.flatMap((group) => group.fields)) {
      const value = clinical[field.name];

      if (value === "" || value === null || value === undefined) {
        return `Please enter ${field.label}.`;
      }

      if (
        numericFields.includes(field.name) &&
        (!Number.isFinite(Number(value)) || Number(value) < 0)
      ) {
        return `Please enter a valid ${field.label}.`;
      }
    }

    if (Number(clinical.age) < 1 || Number(clinical.age) > 120) {
      return "Age must be between 1 and 120.";
    }

    if (Number(clinical.mmse_score) > 30) {
      return "MMSE score must be between 0 and 30.";
    }

    if (Number(clinical.cdr_score) > 3) {
      return "CDR score must not be greater than 3.";
    }

    return "";
  };

  // Send MRI and clinical data to backend
  const handlePredict = async (event) => {
    event.preventDefault();

    setError("");
    setResult(null);

    if (!image) {
      setError("Please upload an MRI image before prediction.");
      return;
    }

    const validationError = validateClinical();

    if (validationError) {
      setError(validationError);
      return;
    }

    setLoading(true);

    try {
      const formData = new FormData();

      // Keep this field name consistent with Flask backend
      formData.append("mri_image", image);

      const clinicalData = { ...clinical };

      // Convert numeric values into numbers
      numericFields.forEach((field) => {
        clinicalData[field] = Number(clinicalData[field]);
      });

      // Keep this field name consistent with Flask backend
      formData.append(
        "clinical_data",
        JSON.stringify(clinicalData)
      );

      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData
      });

      // Handle non-JSON backend responses safely
      const responseText = await response.text();
      let data;

      try {
        data = JSON.parse(responseText);
      } catch {
        throw new Error(
          "The backend returned an invalid response. Check the Flask terminal."
        );
      }

      if (!response.ok || data.success === false) {
        throw new Error(
          data.error || data.message || "Prediction failed."
        );
      }

      setResult(data);

    } catch (err) {
      console.error("Prediction error:", err);

      setError(
        err.message ||
        "Cannot connect to the backend. Check whether your server is running."
      );
    } finally {
      setLoading(false);
    }
  };

  // Reset complete form
  const handleReset = () => {
    setClinical({ ...initialClinical });
    setImage(null);
    setPreview("");
    setResult(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  return (
    <div className="app">
      <Navbar />

      <main className="container">

        {/* HERO SECTION */}
        <section className="hero">
          <div className="hero-content">
            <span className="tag">
              AI-POWERED HEALTH RESEARCH
            </span>

            <h1>
              Alzheimer’s Disease
              <br />
              Detection System
            </h1>

            <p>
              An AI-based research system combining brain MRI images
              and clinical information to study Alzheimer's disease
              classification.
            </p>

            <div className="hero-tags">
              <span>MRI Image Analysis</span>
              <span>Clinical Assessment</span>
              <span>AI Prediction</span>
            </div>
          </div>

          <div className="hero-art">
            <div className="orbit"></div>
            <div className="orbit orbit-two"></div>
            <div className="hero-brain">🧠</div>
          </div>
        </section>

        {/* FORM HEADING */}
        <section className="section-heading">
          <div>
            <span className="eyebrow">
              PATIENT ASSESSMENT
            </span>

            <h2>Enter Assessment Details</h2>

            <p>
              Provide clinical information and upload a brain MRI
              image to generate a research prediction.
            </p>
          </div>

          <span className="step-label">
            MRI + CLINICAL DATA
          </span>
        </section>

        <form onSubmit={handlePredict}>

          <div className="assessment-layout">

            {/* CLINICAL INFORMATION */}
            <section className="clinical-card">
              <div className="card-heading">
                <div className="heading-icon">
                  <User size={25} />
                </div>

                <div>
                  <h3>Clinical Information</h3>
                  <p>Enter patient assessment details</p>
                </div>
              </div>

              {/* OPTIONAL PATIENT ID */}
              <div className="patient-id-field form-group">
                <label htmlFor="patient_id">
                  Patient ID (Optional)
                </label>

                <input
                  id="patient_id"
                  name="patient_id"
                  type="text"
                  value={clinical.patient_id}
                  onChange={handleClinicalChange}
                  placeholder="Enter patient ID"
                />
              </div>

              {/* CLINICAL FIELD GROUPS */}
              {fieldGroups.map((group) => (
                <div className="field-section" key={group.title}>
                  <h4>{group.title}</h4>

                  <div className="clinical-grid">
                    {group.fields.map(renderField)}
                  </div>
                </div>
              ))}
            </section>

            {/* MRI IMAGE UPLOAD */}
            <section className="mri-card">
              <div className="card-heading">
                <div className="heading-icon">
                  <Brain size={25} />
                </div>

                <div>
                  <h3>MRI Image Upload</h3>
                  <p>Upload a brain MRI image</p>
                </div>
              </div>

              <label className="upload-area" htmlFor="mri-upload">

                {preview ? (
                  <div className="image-preview">
                    <img
                      src={preview}
                      alt="Uploaded MRI preview"
                    />

                    <span className="preview-label">
                      MRI image selected successfully
                    </span>
                  </div>
                ) : (
                  <>
                    <div className="upload-symbol">
                      <Upload size={35} />
                    </div>

                    <h4>Upload Brain MRI</h4>

                    <p>
                      Select an MRI image from your device
                    </p>

                    <span className="browse-button">
                      Browse Image
                    </span>

                    <small>Image files · Maximum 10 MB</small>
                  </>
                )}

                <input
                  ref={fileInputRef}
                  id="mri-upload"
                  type="file"
                  accept="image/*"
                  onChange={handleImageChange}
                  hidden
                />
              </label>

              {image && (
                <div className="selected-file">
                  <div>
                    <strong>{image.name}</strong>
                    <small>
                      {(image.size / (1024 * 1024)).toFixed(2)} MB
                    </small>
                  </div>

                  <button
                    type="button"
                    onClick={removeImage}
                  >
                    Remove
                  </button>
                </div>
              )}

              

             
            </section>

          </div>

          {/* ACTION BUTTONS */}
          <div className="actions">
            <button
              type="button"
              className="reset-btn"
              onClick={handleReset}
              disabled={loading}
            >
              Reset Form
            </button>

            <button
              type="submit"
              className="predict-btn"
              disabled={loading}
            >
              {loading ? "Analyzing..." : "Generate Prediction"}
            </button>
          </div>

          {error && (
            <div className="error-message" role="alert">
              {error}
            </div>
          )}

        </form>

        {/* PREDICTION RESULTS */}
        {result && (
          <PredictionResult result={result} />
        )}

        {/* FOOTER */}
        <footer>
          <h3>Alzheimer's Disease Detection System</h3>

          <p>
            AI-based Assesment using MRI images and clinical
            information.
          </p>

          
        </footer>

      </main>
    </div>
  );
}

export default App;
