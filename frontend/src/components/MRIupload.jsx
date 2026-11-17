
import React from "react";
import { Upload, Image, FileImage } from "lucide-react";

function MRIUpload({ image, preview, onImageChange }) {
  return (
    <div className="panel">
      <div className="panel-title">
        <Image size={23} />
        <div>
          <h3>Brain MRI Upload</h3>
          <p>Upload the patient's MRI scan</p>
        </div>
      </div>

      <label className="upload-box">
        <input
          type="file"
          accept="image/jpeg,image/png,image/jpg"
          hidden
          onChange={onImageChange}
        />

        {preview ? (
          <img
            src={preview}
            alt="MRI Preview"
            className="preview"
          />
        ) : (
          <>
            <Upload size={45} />
            <h3>Upload MRI Image</h3>
            <p>Click here to select an image</p>
            <span>JPG, JPEG, PNG</span>
          </>
        )}
      </label>

      {image && (
        <div className="file-info">
          <FileImage size={18} />
          {image.name}
        </div>
      )}
    </div>
  );
}

export default MRIUpload;
