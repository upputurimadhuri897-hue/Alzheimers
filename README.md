# 🧠 AI-Based Alzheimer's Disease Prediction System

## 📌 About the Project

The **AI-Based Alzheimer's Disease Prediction System** is a web-based application developed using Artificial Intelligence and Machine Learning to assist in the preliminary prediction of Alzheimer's disease.

The system analyzes brain MRI images along with clinical information to predict the possible stage of Alzheimer's disease. It aims to make AI-powered preliminary screening more accessible through a simple and user-friendly web application.

## 🎯 Problem Statement

Alzheimer's disease is a progressive neurological disorder that affects memory, thinking, and cognitive abilities. Early identification can help individuals seek timely medical evaluation and support.

Traditional diagnostic methods may require specialized medical expertise and advanced imaging facilities. This project aims to provide an AI-based preliminary screening approach using MRI image analysis and clinical data.

## 💡 Proposed Solution

We are developing an AI-powered web application that combines MRI image analysis and clinical data to predict Alzheimer's disease categories.

The application allows users to upload an MRI image, enter clinical information, and receive an AI-generated prediction through an easy-to-use interface.

## ✨ Key Features

- MRI brain image upload.
- Clinical information input.
- AI-based disease prediction.
- Four-category classification.
- Prediction results through a web interface.
- Explainable AI using Grad-CAM and SHAP.

## 🧪 Prediction Categories

The system supports the following four categories:

1. NonDemented
2. VeryMildDemented
3. MildDemented
4. ModerateDemented

## 🛠️ Technologies Used

### Frontend
- React.js
- HTML
- CSS
- JavaScript
- Vite

### Backend
- Python
- Flask
- REST API

### Machine Learning
- Convolutional Neural Network (CNN)
- MobileNetV2
- Random Forest
- Support Vector Machine (SVM)

### Explainable AI
- Grad-CAM
- SHAP

### Tools and Platforms
- Visual Studio Code
- Google Colab
- Git
- GitHub

## 📂 Project Structure

```text
Alzheimer-Disease-Prediction-System/
│
├── backend/
│   ├── app.py
│   ├── train_models.py
│   └── other Python files
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── package.json
│   └── vite.config.js
│
├── models/
│   ├── clinical_preprocessor.pkl
│   ├── gradcam_mobilenetv2.keras
│   ├── random_forest.pkl
│   └── svm.pkl
│
├── scripts/
├── xai_results/
├── requirements.txt
└── README.md
```

## 🚀 How to Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/upputurimadhuri897-hue/Alzheimer-Disease-Prediction-System.git
```

### 2. Open the Project

```bash
cd Alzheimer-Disease-Prediction-System
```

### 3. Install Backend Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Backend

Run the backend using the appropriate command configured in `backend/app.py`.

For example:

```bash
python backend/app.py
```

### 5. Install Frontend Dependencies

```bash
cd frontend
npm install
```

### 6. Start the Frontend

```bash
npm run dev
```

Open the local URL displayed in your terminal to access the application.

## 🔬 Project Objective

To develop an accessible AI-based web application that combines brain MRI image analysis and clinical information to support the preliminary identification of Alzheimer's disease categories.

## 🔮 Future Enhancements

- Deploy the application as an online web platform.
- Improve model performance using larger and diverse datasets.
- Enhance prediction explanations.
- Improve user experience and accessibility.
- Explore integration with healthcare platforms after appropriate validation.

## ⚠️ Disclaimer

This project is developed for academic and research purposes. It is not a clinically validated diagnostic tool and should not replace professional medical evaluation or advice.

## 📌 Project Status

**Under Development** – AI model implementation, backend integration, and frontend development.

## 👩‍💻 Project Repository

GitHub: https://github.com/upputurimadhuri897-hue/Alzheimer-Disease-Prediction-System
