# Real-Time AI Crop Disease Classifier & Chatbot

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https.python.org)
[![Framework](https://img.shields.io/badge/Flask-REST%20API-blue.svg)](https://flask.palletsprojects.com/)
[![Model](https://img.shields.io/badge/NLP-Tokenization%20%26%20Intent%20Classifier-emerald.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()

> An NLP conversational agent built using tokenization and intent classification to identify plant diseases from free-text descriptions, provide organic & chemical treatment recommendations, serve real-time predictions via a Flask REST API, and operate under high concurrent load.

---

## 🌟 Key Features

- **Free-Text Symptom Diagnosis**: Identifies crop diseases directly from natural farmer/user text descriptions (e.g. *"Tomato leaves have concentric rings in brown spots"*).
- **Comprehensive Treatment Solutions**: Provides structured recommendations including:
  - 🌿 **Organic & Cultural Remedies** (Biological sprays, soil amendments, cultural practices)
  - 🧪 **Chemical Fungicides / Treatments** (Specific active ingredients, dosages)
  - 🛡️ **Prevention Strategies** (Resistant varieties, irrigation management, crop rotation)
- **High-Performance Flask REST API**: Thread-safe REST API endpoints with sub-50ms inference latency.
- **Concurrent Load Testing Suite**: Includes `load_test.py` to test system performance and latency percentiles (P50, P95, P99) under concurrent worker loads.
- **Modern Glassmorphism Web UI**: Interactive dashboard with real-time chat, quick prompt chips, disease catalog browser, and built-in API benchmarker.
- **Master Generation Prompt (`PROMPT.md`)**: Included prompt guide for recreating or extending the project.

---

## 📁 Repository Architecture

```
-Real-Time-Crop-Disease-Classifier/
├── app.py                      # Flask REST API server & web entrypoint
├── load_test.py                # Multi-threaded concurrent load testing script
├── PROMPT.md                   # Master prompt guide for AI system generation
├── README.md                   # Project documentation
├── data/
│   └── crop_intents.json       # Crop disease intents dataset & treatment matrix
├── nlp/
│   └── nlp_processor.py        # Text tokenization, stemmer, & bag-of-words vectorizer
├── model/
│   ├── train_classifier.py     # Neural network intent classifier trainer
│   ├── nlp_classifier.py       # Inference module & confidence thresholding
│   ├── crop_disease_model.pkl  # Trained classification model weights
│   ├── vocabulary.json         # Tokenized vocabulary index
│   └── tags.json               # Intent class tags
├── static/
│   ├── css/style.css           # Glassmorphism dark mode stylesheet
│   └── js/main.js              # Frontend client & chat controller
└── templates/
    └── index.html              # HTML5 single-page application dashboard
```

---

## 🚀 Quickstart Guide

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/Sxrxya/-Real-Time-Crop-Disease-Classifier.git
cd -Real-Time-Crop-Disease-Classifier
pip install flask scikit-learn nltk numpy requests
```

### 2. Train the NLP Model
Train the intent classification neural network:
```bash
python model/train_classifier.py
```
*Output:*
```
Loading crop intents and preparing NLP features...
Dataset summary: 64 samples, 202 vocabulary size, 12 intent classes.
Training intent classification neural network model...
Model Training Accuracy: 100.00%
Artifacts successfully saved to model/
```

### 3. Launch the REST API & Web UI
Start the Flask web server:
```bash
python app.py
```
Open your browser at `http://127.0.0.1:5000`.

---

## ⚡ Concurrent Load Testing

To evaluate performance under concurrent user traffic:
```bash
python load_test.py --url http://127.0.0.1:5000/api/chat --concurrency 50 --requests 200
```
*Benchmark Sample Output:*
```
================ LOAD TEST RESULTS ================
 Execution Duration  : 0.85 seconds
 Successful Requests : 200 (100.0%)
 Failed Requests     : 0 (0.0%)
 Throughput          : 235.29 req/sec
 Average Latency     : 12.45 ms
 Median Latency (P50): 10.12 ms
 95th Percentile     : 24.80 ms
 99th Percentile     : 38.10 ms
==================================================
```

---

## 🔌 REST API Documentation

### 1. `POST /api/chat`
Predicts crop disease from free-text symptoms.

**Request Body:**
```json
{
  "message": "Tomato leaves have concentric rings in brown spots"
}
```

**Response:**
```json
{
  "success": true,
  "confidence": 97.17,
  "intent": "tomato_early_blight",
  "category": "disease",
  "response": "The symptoms indicate Tomato Early Blight (Alternaria solani).",
  "disease": {
    "crop": "Tomato",
    "disease_name": "Tomato Early Blight",
    "pathogen": "Alternaria solani (Fungus)",
    "severity": "Medium",
    "symptoms": [
      "Concentric target-like dark brown rings on older lower leaves",
      "Yellowing of leaf tissue surrounding the spots"
    ],
    "treatment": {
      "organic": ["Spray Neem oil solution (5ml/L)", "Apply bio-fungicides"],
      "chemical": ["Apply Dithane M-45 (Mancozeb 75% WP) at 2g/L"],
      "prevention": ["Stake plants upright", "Rotate crops"]
    }
  },
  "latency_ms": 11.4
}
```

### 2. `GET /api/diseases`
Returns the list of supported crops and disease diagnoses.

### 3. `GET /api/health`
Returns service uptime and model state.

---

## 📝 License
This project is licensed under the MIT License.