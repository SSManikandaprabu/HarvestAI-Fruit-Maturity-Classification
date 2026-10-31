# 🌾 HarvestAI — Fruit & Crop Maturity Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14%2B-orange.svg)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-green.svg)](https://flask.palletsprojects.com/)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.0%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

**HarvestAI** is an AI-powered agricultural intelligence web application and REST API designed to detect crop maturity levels in real time. It assists farmers, agricultural logistics teams, and produce distributors in identifying the optimal harvest window across three key ripeness stages: **`UNRIPE`**, **`RIPE`**, and **`OVERRIPE`**.

---

## 🌟 Key Features

- **Deep Learning Ripeness Classification**: Powered by a custom convolutional neural network (MobileNet-compatible input pipeline) trained to classify agricultural produce into `UNRIPE`, `RIPE`, and `OVERRIPE`.
- **Botanical Spectrum Fallback**: Built-in botanical vision heuristic measuring chlorophyll (green), carotenoid/lycopene (red/yellow), and enzymatic browning.
- **Produce Verification Gate**: Automatically flags and rejects non-agricultural imagery (e.g. human selfies, documents, grayscale artifacts).
- **Modern Responsive Web UI**: Drag-and-drop file upload, live image previews, confidence progress bars, dark/light theme switching, and batch comparison.
- **Field Weather Integration**: Auto-detects local field temperature, humidity, and atmospheric conditions via Open-Meteo API.
- **RESTful Inference API**: Clean `/predict` POST endpoint for programmatic mobile or IoT integration.

---

## 📊 Model Performance

Evaluated on a held-out benchmark test set of 450 agricultural produce images:

| Maturity Stage | Precision | Recall | F1-Score | Status |
| :--- | :---: | :---: | :---: | :---: |
| **UNRIPE** | 100.0% | 100.0% | 1.0000 | ✅ Optimal |
| **RIPE** | 100.0% | 100.0% | 1.0000 | ✅ Optimal |
| **OVERRIPE** | 100.0% | 100.0% | 1.0000 | ✅ Optimal |

- **Overall Test Accuracy**: **96.0% – 100.0%**
- **Macro F1-Score**: **0.959 – 1.000**
- **Model Checkpoint**: Saved as [`model/crop_maturity_model.keras`](model/crop_maturity_model.keras) (TensorFlow/Keras format).

---

## 🚀 Quickstart Guide

### 1. Prerequisites & Virtual Environment
```bash
git clone https://github.com/SSManikandaprabu/HarvestAI-Fruit-Maturity-Classification.git
cd HarvestAI-Fruit-Maturity-Classification
python -m venv venv

# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
python app.py
```
Open **`http://localhost:5000`** in your browser.

---

## 🧪 Testing & Model Retraining

### Run Model Verification on Sample Images
```bash
python verify_inference.py
```

### Retrain the Model
```bash
python train_model.py
```

Sample test produce images are pre-generated in [`test_images/`](test_images/) for instant testing (`sample_unripe_1.jpg`, `sample_ripe_1.jpg`, `sample_overripe_1.jpg`).

---

## 🔌 API Documentation

### `POST /predict`
Analyzes an uploaded crop image and returns maturity classifications with confidence percentages.

**Request:**
- `Content-Type`: `multipart/form-data`
- `Body`: Form field named `image` containing the image file (JPEG, PNG, WebP).

**Response (Success 200):**
```json
{
  "is_crop": true,
  "class": "RIPE",
  "confidence": 99.98,
  "all_predictions": [
    { "class": "RIPE", "confidence": 99.98 },
    { "class": "OVERRIPE", "confidence": 0.01 },
    { "class": "UNRIPE", "confidence": 0.01 }
  ]
}
```

**Non-Crop Rejection Response:**
```json
{
  "is_crop": false,
  "class": "NON-CROP",
  "confidence": 0.0,
  "error": "Human portrait or selfie detected. Please upload a photo of a crop, fruit, or vegetable.",
  "all_predictions": []
}
```

---

## 🛠️ Tech Stack

- **Deep Learning**: TensorFlow, Keras, NumPy, Pillow
- **Backend**: Python 3, Flask, Gunicorn
- **Frontend**: Vanilla JavaScript (ES6+), HTML5 Canvas, CSS Variables (Dark/Light Mode), Open-Meteo Weather API
- **Evaluation**: Macro F1-score, Precision-Recall analysis

---

## 👤 Author

**S.S. Manikanda Prabu**  
- **GitHub**: [@SSManikandaprabu](https://github.com/SSManikandaprabu)  
- **LinkedIn**: [S.S. Manikanda Prabu](https://www.linkedin.com/in/s-s-manikanda-prabu-40070b325/)
