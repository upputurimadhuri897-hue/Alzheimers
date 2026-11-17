
import React from "react";
import { User, Activity } from "lucide-react";

function ClinicalForm({ clinical, onChange }) {
  return (
    <div className="panel">
      <div className="panel-title">
        <User size={23} />
        <div>
          <h3>Clinical Information</h3>
          <p>Enter patient assessment details</p>
        </div>
      </div>

      <label>Patient ID</label>
      <input
        name="patient_id"
        value={clinical.patient_id}
        onChange={onChange}
        placeholder="Enter patient ID"
      />

      <label>Age</label>
      <input
        type="number"
        name="age"
        min="1"
        max="120"
        value={clinical.age}
        onChange={onChange}
        placeholder="Enter age"
      />

      <label>Gender</label>
      <select
        name="gender"
        value={clinical.gender}
        onChange={onChange}
      >
        <option value="">Select gender</option>
        <option value="Male">Male</option>
        <option value="Female">Female</option>
      </select>

      <label>Years of Education</label>
      <input
        type="number"
        name="education"
        value={clinical.education}
        onChange={onChange}
        placeholder="Enter education years"
      />

      <label>MMSE Score (0–30)</label>
      <input
        type="number"
        name="mmse"
        min="0"
        max="30"
        step="0.1"
        value={clinical.mmse}
        onChange={onChange}
        placeholder="Enter MMSE score"
      />

      <label>CDR Score</label>
      <select
        name="cdr"
        value={clinical.cdr}
        onChange={onChange}
      >
        <option value="">Select CDR score</option>
        <option value="0">0</option>
        <option value="0.5">0.5</option>
        <option value="1">1</option>
        <option value="2">2</option>
        <option value="3">3</option>
      </select>
    </div>
  );
}

export default ClinicalForm;
